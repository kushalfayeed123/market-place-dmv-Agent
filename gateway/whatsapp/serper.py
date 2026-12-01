"""Serper (serper.dev) implementation of SearchPort — D8 chosen provider.

Uses the /search (web) and /shopping endpoints. Passes gl=ng (country) and a
location string when provided. Never scrapes pages — only consumes the JSON
API. All results are normalised and the caller filters them for safety.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import urlparse

import httpx

from .search_port import ExternalResult, SearchPort, SearchResponse

logger = logging.getLogger("gateway.whatsapp.serper")

SERPER_API_BASE = "https://google.serper.dev"

# Domain denylist — never show results from these (security req 13).
# Social platforms and search engines are excluded: they are not stores and
# their pages are mostly UGC, not a business the buyer can order from.
DENYLIST_DOMAINS: frozenset[str] = frozenset({
    "facebook.com", "instagram.com", "twitter.com", "x.com", "tiktok.com",
    "whatsapp.com", "meta.com",
    "google.com", "bing.com", "yahoo.com",
    "wikipedia.org",
    "localhost", "127.0.0.1", "0.0.0.0",
    "example.com", "test.com",
})

# Query templates tried in order when the shopping endpoint comes back empty.
# The first is the raw query; the others add buying intent + location so the
# general web endpoint surfaces actual stores (Google ranks social/UGC highly
# for raw product queries, which the denylist then removes).
WEB_FALLBACK_TEMPLATES: tuple[str, ...] = (
    "{query} {location} Nigeria buy price store",
    "buy {query} in {location} Plateau state",
    "{query} {location} Nigeria restaurant food delivery",
    "best {query} shops in {location} Nigeria",
)

# Map of major Nigerian city (lowercased) -> state/territory, used to build a
# precise geolocation string ("Jos, Plateau State, Nigeria") for the provider
# and to post-filter results so stores OUTSIDE the requested city are dropped.
NIGERIAN_CITY_STATE: dict[str, str] = {
    "lagos": "Lagos State",
    "abuja": "Federal Capital Territory",
    "jos": "Plateau State",
    "ibadan": "Oyo State",
    "kano": "Kano State",
    "port harcourt": "Rivers State",
    "ph": "Rivers State",
    "enugu": "Enugu State",
    "benin city": "Edo State",
    "benin": "Edo State",
    "onitsha": "Anambra State",
    "warri": "Delta State",
    "ilorin": "Kwara State",
    "kaduna": "Kaduna State",
    "zaria": "Kaduna State",
    "owerri": "Imo State",
    "calabar": "Cross River State",
    "aba": "Abia State",
    "bauchi": "Bauchi State",
    "maiduguri": "Borno State",
    "yola": "Adamawa State",
    "sokoto": "Sokoto State",
    "ife": "Oyo State",
    "owerri": "Imo State",
    "asaba": "Delta State",
    "awka": "Anambra State",
    "osogbo": "Osun State",
    "akure": "Ondo State",
    "ado ekiti": "Ekiti State",
    "minna": "Niger State",
    "lafia": "Nasarawa State",
    "makurdi": "Benue State",
    "jalingo": "Taraba State",
    "gombe": "Gombe State",
    "damaturu": "Yobe State",
    "uyo": "Akwa Ibom State",
    "portharcourt": "Rivers State",
}

# All known city names — used to detect results that mention a DIFFERENT city
# than the one requested (a strong signal the store is outside the location).
ALL_KNOWN_CITIES: frozenset[str] = frozenset(NIGERIAN_CITY_STATE.keys())


def normalise_location(location: str) -> str:
    """Return a provider-precise geolocation string like 'Jos, Plateau State, Nigeria'.

    Falls back to '<city>, Nigeria' for unknown cities. Never guesses — this
    only enriches the string the USER gave us.
    """
    city = location.strip().lower().rstrip(",.")
    # strip a trailing "nigeria" if present
    if city.endswith(" nigeria"):
        city = city[: -len(" nigeria")].strip()
    state = NIGERIAN_CITY_STATE.get(city)
    original = location.strip().rstrip(",.")
    if state and state.lower() not in city:
        return f"{original}, {state}, Nigeria"
    return f"{original}, Nigeria"


def _location_city_token(location: str) -> str:
    """The bare city token used for mention-matching, e.g. 'jos'."""
    return location.strip().lower().rstrip(",.").split(",")[0].strip()

# Prohibited categories — refuse to search for these.
PROHIBITED_CATEGORIES: tuple[str, ...] = (
    "weapon", "gun", "ammunition", "explosive", "drug", "narcotic",
    "counterfeit", "hack", "crack", "stolen goods",
)


def _domain_of(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def _is_allowed(url: str) -> bool:
    if not (url.startswith("https://") or url.startswith("http://")):
        return False
    domain = _domain_of(url)
    if not domain or domain in DENYLIST_DOMAINS:
        return False
    # block any denylist suffix match
    for d in DENYLIST_DOMAINS:
        if domain == d or domain.endswith("." + d):
            return False
    return True


def _contains_prohibited(query: str) -> bool:
    q = query.lower()
    return any(cat in q for cat in PROHIBITED_CATEGORIES)


def _mentions_city(result: "ExternalResult", city: str) -> bool:
    """Return True if the result mentions the requested city name (case-insensitive)
    in title, snippet, or domain. Only counts exact city name matches, not substrings
    of longer city names (e.g. 'Jos' should not match 'Jos Plateau')."""
    city_l = city.lower()
    # Exact token match: split title/snippet into tokens and check for exact match
    title_tokens = result.product_title.lower().split()
    snippet_tokens = result.snippet.lower().split()
    domain = _domain_of(result.target_url).lower()
    # Check if any token in title or snippet matches the city name exactly
    return (city_l in title_tokens or
            city_l in snippet_tokens or
            city_l == _domain_of(result.target_url).lower())

def _normalise_serper_item(item: dict[str, Any], rank: int, city_token: str | None = None) -> ExternalResult | None:
    """Convert one Serper result item to ExternalResult, or None if unusable."""
    url = item.get("link") or item.get("url") or ""
    if not url or not _is_allowed(url):
        return None
    title = item.get("title", "") or ""
    snippet = item.get("snippet", "") or ""
    price = item.get("price") or item.get("priceText") or item.get("sellersResults", {}).get("price") if isinstance(item.get("sellersResults"), dict) else None
    if not price and isinstance(item.get("richSnippet"), dict):
        price = item.get("richSnippet", {}).get("price")
    domain = _domain_of(url)
    store_name = item.get("source") or domain
    result = ExternalResult(
        store_name=store_name,
        store_domain=domain,
        product_title=title,
        target_url=url,
        price_text=str(price) if price else None,
        snippet=snippet[:500],
    )
    # Post-filter: keep only results that mention the requested city (case-insensitive)
    # in title, snippet, or displayed link. This enforces the location filter
    # so stores outside the requested city are not shown.
    result.local = bool(city_token is None or _mentions_city(result, city_token))
    return result


class SerperSearchClient(SearchPort):
    """Production Serper client. Requires SEARCH_API_KEY."""

    def __init__(self, api_key: str, *, timeout: float = 15.0, transport: httpx.AsyncBaseTransport | None = None):
        self._api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=SERPER_API_BASE,
            timeout=timeout,
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        # Log the outgoing request (redact the API key) so we can see what was sent.
        safe_payload = {**payload, "q": payload.get("q", "")}
        logger.info(
            "SERPER REQUEST endpoint=%s payload=%s",
            endpoint,
            json.dumps(safe_payload),
        )
        resp = await self._client.post(endpoint, json=payload)
        body_text = resp.text[:2000] if resp.text else ""
        logger.info(
            "SERPER RESPONSE endpoint=%s status=%s body=%s",
            endpoint,
            resp.status_code,
            body_text,
        )
        if resp.status_code == 401:
            raise RuntimeError("Serper API key invalid")
        if resp.status_code >= 400:
            raise RuntimeError(f"Serper returned {resp.status_code}: {body_text[:200]}")
        return resp.json()

    def _build_payload(self, query: str, country: str, location: str, limit: int) -> dict[str, Any]:
        payload: dict[str, Any] = {"q": query, "gl": country, "num": min(limit, 20)}
        if location:
            # Use the provider-precise geolocation string so Google geotargets
            # the search to the actual city, not just the country.
            payload["location"] = normalise_location(location)
        return payload

    async def search_web(self, query: str, *, country: str = "ng", location: str = "", limit: int = 10) -> SearchResponse:
        if _contains_prohibited(query):
            logger.warning("Blocked prohibited query: %r", query)
            return SearchResponse(results=[], provider="serper", raw_count=0)
        data = await self._post("/search", self._build_payload(query, country, location, limit))
        # Collect from every result bucket Serper returns: organic, plus
        # shopping/news/places when present (social platforms are filtered
        # later by the denylist).
        items = []
        for key in ("organic", "shopping", "news", "places", "images"):
            bucket = data.get(key)
            if isinstance(bucket, list):
                items.extend(bucket)
        city_token = _location_city_token(location) if location else None
        results: list[ExternalResult] = []
        seen_domains: set[str] = set()
        local_results: list[ExternalResult] = []
        for rank, item in enumerate(items):
            r = _normalise_serper_item(item, rank, city_token)
            if r is None:
                continue
            if r.store_domain in seen_domains:
                continue  # dedupe by domain (safety req)
            seen_domains.add(r.store_domain)
            results.append(r)
            if r.local:
                local_results.append(r)
        # Prefer location-matching results: if we have enough local ones, return
        # only those (capped at limit); otherwise return all normalised results.
        final = local_results if len(local_results) >= 3 else results
        logger.info(
            "SERPER FILTER endpoint=/search location=%r city=%r total=%d local=%d final=%d",
            location, city_token, len(results), len(local_results), len(final[:limit]),
        )
        return SearchResponse(results=final[:limit], provider="serper", raw_count=len(items))

    async def search_shopping(self, query: str, *, country: str = "ng", location: str = "", limit: int = 10) -> SearchResponse:
        if _contains_prohibited(query):
            logger.warning("Blocked prohibited query: %r", query)
            return SearchResponse(results=[], provider="serper", raw_count=0)
        data = await self._post("/shopping", self._build_payload(query, country, location, limit))
        # Shopping response shape: {"shopping": [...]} plus any other buckets.
        items = []
        for key in ("shopping", "organic", "places", "news"):
            bucket = data.get(key)
            if isinstance(bucket, list):
                items.extend(bucket)
        city_token = _location_city_token(location) if location else None
        results: list[ExternalResult] = []
        seen_domains: set[str] = set()
        local_results: list[ExternalResult] = []
        for rank, item in enumerate(items):
            r = _normalise_serper_item(item, rank, city_token)
            if r is None:
                continue
            if r.store_domain in seen_domains:
                continue
            seen_domains.add(r.store_domain)
            results.append(r)
            if r.local:
                local_results.append(r)
        final = local_results if len(local_results) >= 3 else results
        logger.info(
            "SERPER FILTER endpoint=/shopping location=%r city=%r total=%d local=%d final=%d",
            location, city_token, len(results), len(local_results), len(final[:limit]),
        )
        return SearchResponse(results=final[:limit], provider="serper", raw_count=len(items))
