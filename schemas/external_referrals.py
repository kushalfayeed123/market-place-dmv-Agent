"""ExternalStoreResults directive DTO (M3b)."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ExternalStoreResultItem(BaseModel):
    store_name: str
    store_domain: str = ""
    product_title: str
    price_text: Optional[str] = None
    target_url: Optional[str] = None  # tracked short-code URL when available
    snippet: str = ""


class ExternalStoreResults(BaseModel):
    """Props for the ExternalStoreResults directive."""

    results: list[ExternalStoreResultItem] = Field(default_factory=list)
    limit: int = 5
    disclosure: str = (
        "These sellers are outside Markto — Markto's payment protection does not "
        "apply. Check price and availability on the seller's site."
    )
