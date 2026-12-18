"""UI directive envelope + allowlisted component names.

The frontend renders `ui_directive` messages from the agent. The `component`
field MUST be one of the allowlisted names; anything else falls back to a
generic error component. Props are validated against the corresponding view DTO.
"""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class ComponentName(str, Enum):
    """Allowlisted component names. The frontend has a registry mapping these to React components."""
    # Catalog
    ProductGrid = "ProductGrid"
    ProductCard = "ProductCard"
    ProductDetail = "ProductDetail"
    CategoryList = "CategoryList"
    VariantSelector = "VariantSelector"
    # Cart & Checkout
    CartSummary = "CartSummary"
    ConfirmationDialog = "ConfirmationDialog"
    PaymentCapturePanel = "PaymentCapturePanel"
    OrderConfirmation = "OrderConfirmation"
    OrderSuccess = "OrderSuccess"
    PaymentSelection = "PaymentSelection"
    # Orders
    OrderList = "OrderList"
    OrderDetail = "OrderDetail"
    # Merchant / Ledger
    MerchantBalanceCard = "MerchantBalanceCard"
    LedgerTable = "LedgerTable"
    MerchantProfile = "MerchantProfile"
    # Fulfillment
    FulfillmentTracker = "FulfillmentTracker"
    # Share links
    ShareLink = "ShareLink"
    # External store search (M3b)
    ExternalStoreResults = "ExternalStoreResults"
    # Merchant product-draft suggestion (vision-assisted creation)
    ProductDraftSuggestion = "ProductDraftSuggestion"
    # Auth / system
    SignInPrompt = "SignInPrompt"
    ErrorMessage = "ErrorMessage"


class UIDirective(BaseModel):
    """The envelope the agent sends to the frontend to render a component."""
    type: str = "ui_directive"
    version: int = 1
    component: ComponentName
    props: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str = Field(..., min_length=1, max_length=128, description="Correlation id tracing this directive back to a tool call")
