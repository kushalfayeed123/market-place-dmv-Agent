"""SearchPort — provider-neutral external web search for the agent.

Implementations: SerperSearchClient (production, D8) and FakeSearchClient
(tests). All results are normalised to ExternalResult dicts; the caller
(tool) is responsible for safety filtering and referral-row creation.
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("gateway.whatsapp.search")


@dataclass
class ExternalResult:
    """One normalised external search result."""

    store_name: str
    store_domain: str
    product_title: str
    target_url: str  # must be http/https
    price_text: Optional[str] = None
    snippet: str = ""
    # True when the result mentions the requested city (location post-filter).
    local: bool = True


@dataclass
class SearchResponse:
    results: list[ExternalResult] = field(default_factory=list)
    provider: str = "unknown"
    raw_count: int = 0


class SearchPort(abc.ABC):
    """Abstract search port."""

    @abc.abstractmethod
    async def search_web(self, query: str, *, country: str = "ng", location: str = "", limit: int = 10) -> SearchResponse:
        """General web search."""
        ...

    @abc.abstractmethod
    async def search_shopping(self, query: str, *, country: str = "ng", location: str = "", limit: int = 10) -> SearchResponse:
        """Shopping-specific search (product pages, prices)."""
        ...


# ── Fake for tests ─────────────────────────────────────────────────────────

class FakeSearchClient(SearchPort):
    """Deterministic in-memory search client for tests — no live calls."""

    def __init__(self, results: Optional[list[ExternalResult]] = None):
        self._results = results or []
        self.calls: list[dict] = []

    async def search_web(self, query: str, *, country: str = "ng", location: str = "", limit: int = 10) -> SearchResponse:
        self.calls.append({"kind": "web", "query": query, "country": country, "location": location, "limit": limit})
        return SearchResponse(results=self._results[:limit], provider="fake", raw_count=len(self._results))

    async def search_shopping(self, query: str, *, country: str = "ng", location: str = "", limit: int = 10) -> SearchResponse:
        self.calls.append({"kind": "shopping", "query": query, "country": country, "location": location, "limit": limit})
        return SearchResponse(results=self._results[:limit], provider="fake", raw_count=len(self._results))
