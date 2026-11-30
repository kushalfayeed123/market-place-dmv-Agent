"""Serper (serper.dev) implementation of SearchPort — D8 chosen provider.

Uses the /search (web) and /shopping endpoints. Passes gl=ng (country) and a
location string when provided. Never scrapes pages — only consumes the JSON
API. All results are normalised and the caller filters them for safety.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlparse

import httpx

from .search_port import ExternalResult, SearchPort, SearchResponse

logger = logging.getLogger("gateway.whatsapp.serper")

SERPER_API_BASE = "https://google.serper.dev"

# Domain denylist — never show results from these (security req 13).
DENYLIST_DOMAINS: frozenset[str] = frozenset({
    "facebook.com", "instagram.com", "twitter.com", "x.com", "tiktok.com",
    "whatsapp.com", "meta.com",  # social — not stores
    "google.com", "bing.com", "yahoo.com",  # search engines themselves
    "wikipedia.org",
    "localhost", "127.0.0.1", "0.0.0.0",
    "example.com", "test.com",
})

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


def _normalise_serper_item(item: dict[str, Any], rank: int) -> ExternalResult | None:
    """Convert one Serper result item to ExternalResult, or None if unusable."""
    url = item.get("link") or item.get("url") or ""
    if not url or not _is_allowed(url):
        return None
    title = item.get("title", "") or ""
    snippet = item.get("snippet", "") or ""
    # Shopping results carry price in different fields depending on endpoint.
    price = item.get("price") or item.get("priceText") or item.get("sellersResults", {}).get("price") if isinstance(item.get("sellersResults"), dict) else None
    if not price and isinstance(item.get("richSnippet"), dict):
        price = item.get("richSnippet", {}).get("price")
    domain = _domain_of(url)
    store_name = item.get("source") or domain
    return ExternalResult(
        store_name=store_name,
        store_domain=domain,
        product_title=title,
        target_url=url,
        price_text=str(price) if price else None,
        snippet=snippet[:500],
    )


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
        resp = await self._client.post(endpoint, json=payload)
        if resp.status_code == 401:
            raise RuntimeError("Serper API key invalid")
        if resp.status_code >= 400:
            raise RuntimeError(f"Serper returned {resp.status_code}")
        return resp.json()

    def _build_payload(self, query: str, country: str, location: str, limit: int) -> dict[str, Any]:
        payload: dict[str, Any] = {"q": query, "gl": country, "num": min(limit, 20)}
        if location:
            payload["location"] = location
        return payload

    async def search_web(self, query: str, *, country: str = "ng", location: str = "", limit: int = 10) -> SearchResponse:
        if _contains_prohibited(query):
            logger.warning("Blocked prohibited query: %r", query)
            return SearchResponse(results=[], provider="serper", raw_count=0)
        data = await self._post("/search", self._build_payload(query, country, location, limit))
        items = data.get("organic", []) or []
        results: list[ExternalResult] = []
        seen_domains: set[str] = set()
        for rank, item in enumerate(items):
            r = _normalise_serper_item(item, rank)
            if r is None:
                continue
            if r.store_domain in seen_domains:
                continue  # dedupe by domain (safety req)
            seen_domains.add(r.store_domain)
            results.append(r)
            if len(results) >= limit:
                break
        return SearchResponse(results=results, provider="serper", raw_count=len(items))

    async def search_shopping(self, query: str, *, country: str = "ng", location: str = "", limit: int = 10) -> SearchResponse:
        if _contains_prohibited(query):
            logger.warning("Blocked prohibited query: %r", query)
            return SearchResponse(results=[], provider="serper", raw_count=0)
        data = await self._post("/shopping", self._build_payload(query, country, location, limit))
        # Shopping response shape: {"shopping": [...]} or {"organic": [...]}
        items = data.get("shopping", []) or data.get("organic", []) or []
        results: list[ExternalResult] = []
        seen_domains: set[str] = set()
        for rank, item in enumerate(items):
            r = _normalise_serper_item(item, rank)
            if r is None:
                continue
            if r.store_domain in seen_domains:
                continue
            seen_domains.add(r.store_domain)
            results.append(r)
            if len(results) >= limit:
                break
        return SearchResponse(results=results, provider="serper", raw_count=len(items))
