"""Tool catalog — metadata for every MCP tool.

Maps each tool name to its backend endpoint, risk tier, whether confirmation
is required, and which roles may see it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class RiskTier(str, Enum):
    READ_ONLY = "read_only"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


ROLES = frozenset({"buyer", "merchant_owner", "merchant_staff", "platform_admin"})


@dataclass(frozen=True)
class ToolMeta:
    """Static metadata for one tool."""
    name: str
    method: str
    path: str
    risk_tier: RiskTier
    requires_confirmation: bool
    visible_to: frozenset[str]
    description: str


# ── Read-only tools ─────────────────────────────────────────────────────
SEARCH_PRODUCTS = ToolMeta(
    name="search_products",
    method="GET",
    path="/catalog/products",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="Search the product catalog. Read-only, safe, no confirmation needed.",
)

GET_PRODUCT_DETAIL = ToolMeta(
    name="get_product_detail",
    method="GET",
    path="/catalog/products/{product_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="Get full product detail including variants. Read-only.",
)

GET_CATEGORIES = ToolMeta(
    name="get_categories",
    method="GET",
    path="/catalog/categories",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="List product categories. Read-only.",
)

# ── RAG / knowledge tools ─────────────────────────────────────────────
SEMANTIC_SEARCH = ToolMeta(
    name="semantic_search",
    method="VECTOR",
    path="",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="Semantic search over marketplace knowledge (products, policies, FAQs). Read-only.",
)

GET_USER_PROFILE = ToolMeta(
    name="get_user_profile",
    method="GET",
    path="/auth/me",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES,
    description="Get the current authenticated user's profile. Read-only.",
)
# ── Cart tools (session-scoped) ─────────────────────────────────────────
ADD_TO_CART = ToolMeta(
    name="add_to_cart",
    method="SESSION",
    path="",
    risk_tier=RiskTier.LOW,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="Add a product variant to the session cart. Low risk, no money moved.",
)

VIEW_CART = ToolMeta(
    name="view_cart",
    method="SESSION",
    path="",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="View current session cart contents. Read-only.",
)

REMOVE_FROM_CART = ToolMeta(
    name="remove_from_cart",
    method="SESSION",
    path="",
    risk_tier=RiskTier.LOW,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="Remove an item from the session cart.",
)

CLEAR_CART = ToolMeta(
    name="clear_cart",
    method="SESSION",
    path="",
    risk_tier=RiskTier.LOW,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="Clear all items from the session cart.",
)

# ── Order tools ─────────────────────────────────────────────────────────
INITIATE_CHECKOUT = ToolMeta(
    name="initiate_checkout",
    method="POST",
    path="/orders/checkout",
    risk_tier=RiskTier.HIGH,
    requires_confirmation=True,
    visible_to=frozenset({"buyer", "platform_admin"}),
    description="Initiate checkout. HIGH risk — financial, mutating. Requires user confirmation.",
)

GET_ORDER_STATUS = ToolMeta(
    name="get_order_status",
    method="GET",
    path="/orders/{order_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES,
    description="Get full details of an order (status, items, totals, payment/fulfillment) — renders the OrderDetail view for the buyer. Read-only.",
)

# ── Payment tools ───────────────────────────────────────────────────────
PROCESS_PAYMENT = ToolMeta(
    name="process_payment",
    method="POST",
    path="/payments/process",
    risk_tier=RiskTier.HIGH,
    requires_confirmation=True,
    visible_to=frozenset({"buyer", "platform_admin"}),
    description="Process payment for an order with the provider the buyer chose (see get_payment_methods). HIGH risk — financial. Requires user confirmation. 'paystack' = online redirect; 'pay_on_delivery' = merchant confirms after delivery (physical orders only). Never pick a provider the buyer did not select.",
)

GET_PAYMENT_METHODS = ToolMeta(
    name="get_payment_methods",
    method="GET",
    path="/payments/methods",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description="List the payment methods available for an order. Read-only. Pass the order's fulfillment so physical-only methods (Pay on Delivery) are included/excluded correctly. Render the result as a PaymentSelection so the buyer chooses.",
)

GET_PAYMENT_STATUS = ToolMeta(
    name="get_payment_status",
    method="GET",
    path="/payments/{payment_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES,
    description="Get payment status. Read-only.",
)

LIST_PAYMENTS = ToolMeta(
    name="list_payments",
    method="GET",
    path="/payments/",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES,
    description="List payments with optional filtering. Read-only.",
)

REQUEST_REFUND = ToolMeta(
    name="request_refund",
    method="POST",
    path="/payments/{payment_id}/refund",
    risk_tier=RiskTier.HIGH,
    requires_confirmation=True,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="Request a refund. HIGH risk — financial. Requires user confirmation.",
)

# ── Ledger tools ────────────────────────────────────────────────────────
GET_MERCHANT_BALANCE = ToolMeta(
    name="get_merchant_balance",
    method="GET",
    path="/ledger/balance/{merchant_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="Get merchant balance. Read-only, merchant-scoped.",
)

GET_MERCHANT_LEDGER = ToolMeta(
    name="get_merchant_ledger",
    method="GET",
    path="/ledger/entries",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="Get merchant ledger entries. Read-only, merchant-scoped.",
)

# ── Fulfillment tools ───────────────────────────────────────────────────
GET_FULFILLMENT_STATUS = ToolMeta(
    name="get_fulfillment_status",
    method="GET",
    path="/fulfillment/order/{order_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES,
    description="Get the fulfillment records (status, carrier, tracking) for an order — renders the FulfillmentTracker. The order reference may be the UUID or the order number (ORD-…). Read-only.",
)

LIST_FULFILLMENTS = ToolMeta(
    name="list_fulfillments",
    method="GET",
    path="/fulfillment/",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="List fulfillments for a merchant. Read-only.",
)

CREATE_FULFILLMENT = ToolMeta(
    name="create_fulfillment",
    method="POST",
    path="/fulfillment/",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="Create a fulfillment record. Medium risk — mutating, non-financial.",
)

UPDATE_FULFILLMENT_STATUS = ToolMeta(
    name="update_fulfillment_status",
    method="PUT",
    path="/fulfillment/{fulfillment_id}/status",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="Update fulfillment status. Medium risk — mutating, non-financial.",
)

# ── Merchant tools ──────────────────────────────────────────────────────
LIST_ORDERS = ToolMeta(
    name="list_orders",
    method="GET",
    path="/orders/",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES,
    description="List orders for the current user (role-scoped). Read-only.",
)


# ── Merchant tools ────────────────────────────────────────────────────
GET_MERCHANT_ORDERS = ToolMeta(
    name="get_merchant_orders",
    method="GET",
    path="/merchants/{merchant_id}/orders",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="List orders for a merchant. Read-only, merchant-scoped.",
)

GET_MERCHANT_PROFILE = ToolMeta(
    name="get_merchant_profile",
    method="GET",
    path="/merchants/{merchant_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "platform_admin"}),
    description="Get merchant profile. Read-only.",
)

LIST_MERCHANTS = ToolMeta(
    name="list_merchants",
    method="GET",
    path="/merchants/",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"platform_admin"}),
    description="List all merchants. Admin only. Read-only.",
)

# ── Merchant onboarding ───────────────────────────────────────────────
ONBOARD_MERCHANT = ToolMeta(
    name="onboard_merchant",
    method="POST",
    path="/merchants/onboard",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner"}),
    description=(
        "Create your merchant profile and primary store. Required ONCE before "
        "creating products if you don't have a store yet (merchant accounts are "
        "created without a store). Ask the user for their business name — never "
        "invent one."
    ),
)

# ── Product management (merchant) ─────────────────────────────────────
CREATE_PRODUCT = ToolMeta(
    name="create_product",
    method="POST",
    path="/catalog/products",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description=(
        "Create a new product. Medium risk — mutating, non-financial. "
        "Omit merchant_id/store_id — resolved from the signed-in merchant. "
        "Pass status='active' to publish it in the catalog immediately; omitting "
        "status leaves it as a draft that buyers cannot find. "
        "For digital products set fulfillment_type='digital'; the file itself is "
        "uploaded separately via upload_product_file."
    ),
)

UPDATE_PRODUCT = ToolMeta(
    name="update_product",
    method="PATCH",
    path="/catalog/products/{product_id}",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description=(
        "Update an existing product — e.g. publish a draft with status='active', "
        "or change title, description, price, category or image URLs. Pass only "
        "the product_id and the fields to change."
    ),
)

# Media upload tools — the gateway fetches the WhatsApp media bytes itself and
# POSTs them as multipart to the backend, so the model never handles bytes.
UPLOAD_PRODUCT_IMAGE = ToolMeta(
    name="upload_product_image",
    method="UPLOAD",  # special: multipart file upload handled by the gateway
    path="/catalog/products/{product_id}/images",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description=(
        "Attach the product image the user just sent on WhatsApp to a product. "
        "Read-only on the model side: the gateway fetches the inbound media and "
        "uploads it; the model only supplies product_id."
    ),
)

UPLOAD_PRODUCT_FILE = ToolMeta(
    name="upload_product_file",
    method="UPLOAD",  # special: multipart file upload handled by the gateway
    path="/catalog/product-file-upload",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "platform_admin"}),
    description=(
        "Attach the digital file the user just sent on WhatsApp to a digital "
        "product (fulfillment_type='digital'). The gateway uploads the inbound "
        "document; the model only supplies product_id and fulfillment."
    ),
)

# ── Vision-assisted flows ───────────────────────────────────────────────────
SUGGEST_PRODUCT_FROM_IMAGE = ToolMeta(
    name="suggest_product_from_image",
    method="VECTOR",  # handled in-agent: vision model + category mapping
    path="",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description=(
        "Analyze the image the user just attached and produce a product draft "
        "suggestion (title, description, category, fulfillment type, suggested "
        "price, confidence). The merchant must approve or edit before anything "
        "is created. Uses the vision model; never guesses a category id."
    ),
)

SEARCH_BY_IMAGE = ToolMeta(
    name="search_by_image",
    method="VECTOR",  # handled in-agent: vision -> text query -> existing search
    path="",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description=(
        "Search the catalogue by the image the user just attached: the vision "
        "model turns the photo into a text query, which is then embedded and "
        "searched like a normal query."
    ),
)

UPDATE_INVENTORY = ToolMeta(
    name="update_inventory",
    method="PUT",
    path="/catalog/inventory/{variant_id}",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="Update inventory for a variant. Medium risk — mutating, non-financial.",
)

# ── Share-link tools ──
CREATE_SHARE_LINK = ToolMeta(
    name="create_share_link",
    method="POST",
    path="/links/",
    risk_tier=RiskTier.LOW,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description=(
        "Create a shareable link for a store or a chosen set of products. "
        "Omit product_ids for a store link (visitors see all active products); "
        "pass product_ids for a product-set link. Returns the public URL."
    ),
)

RESOLVE_SHARE_LINK = ToolMeta(
    name="resolve_share_link",
    method="GET",
    path="/links/public/{code}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description=(
        "Resolve a public share-link code (the part after /s/) to the store and "
        "the products it exposes. Use when a visitor opens a shared link."
    ),
)

# ── Store tools ──
GET_STORE_BY_MERCHANT = ToolMeta(
    name="get_store_by_merchant",
    method="GET",
    path="/stores/merchant/{merchant_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"} ),
    description=(
        "Get the store(s) for a merchant. Read-only, merchant-scoped. "
        "merchant_id is OPTIONAL — when omitted the gateway resolves it from the "
        "signed-in user's merchant (Merchant.owner_user_id == user id). Never pass "
        "a user id as the merchant id."
    ),
)

GET_MERCHANT_BY_OWNER = ToolMeta(
    name="get_merchant_by_owner",
    method="GET",
    path="/merchants/by-owner/{user_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description=(
        "Resolve the merchant owned by a user: Merchant row where "
        "owner_user_id == user_id; the returned `id` is the merchant_id used by "
        "all merchant-scoped tools. user_id is OPTIONAL — when omitted the gateway "
        "uses the signed-in user's id. Use this to get the correct merchant id "
        "before calling get_store_by_merchant or any /merchants/{merchant_id} tool."
    ),
)

# ── Payout account tools ──
GET_PAYOUT_ACCOUNTS = ToolMeta(
    name="get_payout_accounts",
    method="GET",
    path="/merchants/{merchant_id}/payout-accounts",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"} ),
    description="List payout accounts for a merchant. Read-only, merchant-scoped.",
)

CREATE_PAYOUT_ACCOUNT = ToolMeta(
    name="create_payout_account",
    method="POST",
    path="/merchants/{merchant_id}/payout-accounts",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"} ),
    description="Create a payout account for a merchant. Medium risk - mutating, non-financial.",
)


# ── Payout account CRUD tools ──
GET_PAYOUT_ACCOUNT = ToolMeta(
    name="get_payout_account",
    method="GET",
    path="/merchants/{merchant_id}/payout-accounts/{payout_id}",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"} ),
    description="Get a single payout account by id. Read-only, merchant-scoped.",
)

UPDATE_PAYOUT_ACCOUNT = ToolMeta(
    name="update_payout_account",
    method="PUT",
    path="/merchants/{merchant_id}/payout-accounts/{payout_id}",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"} ),
    description="Update a payout account for a merchant. Medium risk - mutating, non-financial.",
)

DELETE_PAYOUT_ACCOUNT = ToolMeta(
    name="delete_payout_account",
    method="DELETE",
    path="/merchants/{merchant_id}/payout-accounts/{payout_id}",
    risk_tier=RiskTier.MEDIUM,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"} ),
    description="Delete (soft-delete) a payout account for a merchant. Medium risk - mutating, non-financial.",
)


# ── KYC status tools ──
GET_MERCHANT_KYC_STATUS = ToolMeta(
    name="get_merchant_kyc_status",
    method="GET",
    path="/merchants/{merchant_id}/kyc",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=frozenset({"merchant_owner", "merchant_staff", "platform_admin"}),
    description="Get KYC status for a merchant. Read-only, merchant-scoped.",
)


# ── Admin tools ─────────────────────────────────────────────────────────
REVIEW_KYC = ToolMeta(
    name="review_kyc",
    method="PATCH",
    path="/admin/merchants/{merchant_id}/kyc",
    risk_tier=RiskTier.HIGH,
    requires_confirmation=True,
    visible_to=frozenset({"platform_admin"}),
    description="Review/approve/reject merchant KYC. HIGH risk — admin-only. Requires confirmation.",
)

REQUEST_PAYOUT = ToolMeta(
    name="request_payout",
    method="POST",
    path="/merchants/{merchant_id}/payouts",
    risk_tier=RiskTier.HIGH,
    requires_confirmation=True,
    visible_to=frozenset({"merchant_owner", "platform_admin"}),
    description="Request a payout. HIGH risk — financial. Requires confirmation + MFA step-up.",
)

# ── External store search (M3b) ────────────────────────────────────────────
SEARCH_EXTERNAL_STORES = ToolMeta(
    name="search_external_stores",
    method="VECTOR",  # not a backend call — goes through SearchPort
    path="",
    risk_tier=RiskTier.READ_ONLY,
    requires_confirmation=False,
    visible_to=ROLES | frozenset({"anonymous"}),
    description=(
        "Search the web for stores selling a product when the Markto catalogue has no match. "
        "Read-only. `location` is REQUIRED and must come from the user's own words or an agreed "
        "saved value — never guess it. Returns up to `limit` external results with tracked links."
    ),
)



# ── Registry ─────────────────────────────────────────────────────────────
ALL_TOOLS: tuple[ToolMeta, ...] = (
    SEARCH_PRODUCTS,
    GET_PRODUCT_DETAIL,
    GET_CATEGORIES,
    SEMANTIC_SEARCH,
    GET_USER_PROFILE,
    ADD_TO_CART,
    VIEW_CART,
    REMOVE_FROM_CART,
    CLEAR_CART,
    INITIATE_CHECKOUT,
    GET_ORDER_STATUS,
    LIST_ORDERS,
    PROCESS_PAYMENT,
    GET_PAYMENT_METHODS,
    GET_PAYMENT_STATUS,
    LIST_PAYMENTS,
    REQUEST_REFUND,
    GET_MERCHANT_BALANCE,
    GET_MERCHANT_LEDGER,
    GET_FULFILLMENT_STATUS,
    LIST_FULFILLMENTS,
    CREATE_FULFILLMENT,
    UPDATE_FULFILLMENT_STATUS,
    GET_MERCHANT_ORDERS,
    GET_MERCHANT_PROFILE,
    LIST_MERCHANTS,
    GET_STORE_BY_MERCHANT,
    GET_MERCHANT_BY_OWNER,
    CREATE_SHARE_LINK,
    RESOLVE_SHARE_LINK,
    GET_PAYOUT_ACCOUNTS,
    CREATE_PAYOUT_ACCOUNT,
    GET_PAYOUT_ACCOUNT,
    UPDATE_PAYOUT_ACCOUNT,
    DELETE_PAYOUT_ACCOUNT,
    GET_MERCHANT_KYC_STATUS,
    ONBOARD_MERCHANT,
    CREATE_PRODUCT,
    UPDATE_PRODUCT,
    UPLOAD_PRODUCT_IMAGE,
    UPLOAD_PRODUCT_FILE,
    SUGGEST_PRODUCT_FROM_IMAGE,
    SEARCH_BY_IMAGE,
    UPDATE_INVENTORY,
    REVIEW_KYC,
    REQUEST_PAYOUT,
    SEARCH_EXTERNAL_STORES,
)

BY_NAME: dict[str, ToolMeta] = {t.name: t for t in ALL_TOOLS}


def tools_for_role(role: str | None) -> list[ToolMeta]:
    """Return the tools visible to the given role (cosmetic filter, not security)."""
    if role is None:
        role = "anonymous"
    return [t for t in ALL_TOOLS if role in t.visible_to]


def is_mutating_financial(tool_name: str) -> bool:
    """Whether the tool requires the confirmation gate."""
    meta = BY_NAME.get(tool_name)
    return meta.requires_confirmation if meta else False


# ── Parameter schemas (mirror the MCP server's tool signatures) ─────────────
# The gateway agent exposes these as the model's function-calling schemas so the
# model can fill arguments accurately instead of guessing. Sensitive/reserved
# keys (token, user_confirmed_token) are intentionally absent — they are injected
# server-side by the agent and never sent to the model.
TOOL_PARAMETERS: dict[str, dict[str, Any]] = {
    "search_products": {
        "type": "object",
        "properties": {
            "q": {"type": "string", "description": "Search keywords matched against product name, title, description, SKU, category, and merchant store name."},
            "category_id": {"type": "string", "description": "Restrict results to a single category id."},
            "merchant_id": {"type": "string", "description": "Restrict results to a single merchant/store."},
            "price_min": {"type": "number", "description": "Lower price bound (inclusive) in MAJOR units (naira), e.g. 5000 for ₦5,000. The system converts to minor units — never pass kobo here."},
            "price_max": {"type": "number", "description": "Upper price bound (inclusive) in MAJOR units (naira), e.g. 50000 for ₦50,000. The system converts to minor units — never pass kobo here."},
            "currency": {"type": "string", "description": "ISO currency code, e.g. 'NGN' or 'USD'.", "default": "NGN"},
            "skip": {"type": "integer", "description": "Pagination offset.", "default": 0},
            "limit": {"type": "integer", "description": "Page size.", "default": 20},
        },
        "required": ["q"],
    },
    "get_product_detail": {
        "type": "object",
        "properties": {"product_id": {"type": "string", "description": "The product id to look up."}},
        "required": ["product_id"],
    },
    "get_categories": {"type": "object", "properties": {}, "required": []},
    "semantic_search": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natural-language description of what the user is looking for (e.g. 'red leather wallet', 'laptop charger under $50')."},
            "top_k": {"type": "integer", "description": "Maximum number of matches to return.", "default": 5},
        },
        "required": ["query"],
    },
    "get_user_profile": {"type": "object", "properties": {}, "required": []},
    "view_cart": {"type": "object", "properties": {}, "required": []},
    "add_to_cart": {
        "type": "object",
        "properties": {
            "variant_id": {"type": "string", "description": "The product variant to add."},
            "product_id": {"type": "string", "description": "The product id."},
            "product_name": {"type": "string", "description": "Display name of the product."},
            "variant_name": {"type": "string", "description": "Display name of the variant."},
            "sku": {"type": "string", "description": "Stock-keeping unit of the variant."},
            "quantity": {"type": "integer", "description": "Units to add. Digital products and services are single-unit: use 1.", "default": 1},
            "unit_price_amount": {"type": "number", "description": "Unit price amount in minor units are not needed; pass the major-unit amount."},
            "unit_price_currency": {"type": "string", "description": "ISO currency code.", "default": "NGN"},
            "quantity_available": {"type": "integer", "description": "Units available for the variant; omit when stock is not tracked (digital/service/unlimited).", "default": 0},
        },
        "required": ["variant_id"],
    },
    "remove_from_cart": {
        "type": "object",
        "properties": {"variant_id": {"type": "string", "description": "The variant id to remove from the cart."}},
        "required": ["variant_id"],
    },
    "clear_cart": {"type": "object", "properties": {}, "required": []},
    "initiate_checkout": {
        "type": "object",
        "properties": {
            "items": {"type": "array", "description": "Cart items to checkout (auto-filled from the current cart when omitted).", "items": {"type": "object"}},
            "delivery_address": {"type": "object", "description": "Delivery address {line1, city, state, ...} — REQUIRED for delivery orders; ask the user for it when missing."},
            "shipping_address": {"type": "object", "description": "Alias for delivery_address."},
            "buyer_phone": {"type": "string", "description": "Buyer contact phone (auto-filled from the WhatsApp number when omitted)."},
            "fulfillment_option": {"type": "string", "enum": ["delivery", "pickup"], "description": "How the order is fulfilled."},
        },
        "required": [],
    },
    "get_order_status": {
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "The order id to look up."}},
        "required": ["order_id"],
    },
    "list_orders": {"type": "object", "properties": {}, "required": []},
    "process_payment": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "The order to pay for."},
            "provider": {
                "type": "string",
                "description": "The payment provider the buyer selected from get_payment_methods — e.g. 'paystack' for card/mobile money online (redirects to checkout), or 'pay_on_delivery' for merchant-confirmed payment after delivery (physical orders only). Required: never default to a provider the buyer did not choose.",
            },
        },
        "required": ["order_id", "provider"],
    },
    "get_payment_methods": {
        "type": "object",
        "properties": {
            "fulfillment": {
                "type": "string",
                "enum": ["delivery", "pickup", "digital", "service"],
                "description": "Fulfillment of the order being paid for. 'delivery'/'pickup' = physical goods (enables Pay on Delivery); 'digital'/'service' = no Pay on Delivery.",
            },
            "currency": {"type": "string", "description": "ISO 4217 currency to filter providers by supported currency."},
        },
        "required": [],
    },
    "get_payment_status": {
        "type": "object",
        "properties": {"payment_id": {"type": "string", "description": "The payment id."}},
        "required": ["payment_id"],
    },
    "list_payments": {"type": "object", "properties": {}, "required": []},
    "request_refund": {
        "type": "object",
        "properties": {
            "payment_id": {"type": "string", "description": "The payment to refund."},
            "amount": {"type": "integer", "description": "Refund amount in minor units."},
        },
        "required": ["payment_id"],
    },
    "get_merchant_balance": {
        "type": "object",
        "properties": {"merchant_id": {"type": "string", "description": "The merchant id."}},
        "required": ["merchant_id"],
    },
    "get_merchant_ledger": {
        "type": "object",
        "properties": {
            "merchant_id": {"type": "string", "description": "The merchant id."},
            "skip": {"type": "integer", "description": "Pagination offset.", "default": 0},
            "limit": {"type": "integer", "description": "Page size.", "default": 100},
        },
        "required": ["merchant_id"],
    },
    "get_fulfillment_status": {
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "The order id."}},
        "required": ["order_id"],
    },
    "list_fulfillments": {"type": "object", "properties": {}, "required": []},
    "create_fulfillment": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "The order to fulfill."},
            "tracking_code": {"type": "string", "description": "Tracking code for the shipment."},
            "courier": {"type": "string", "description": "Courier name."},
        },
        "required": ["order_id"],
    },
    "update_fulfillment_status": {
        "type": "object",
        "properties": {
            "fulfillment_id": {"type": "string", "description": "The fulfillment id."},
            "status": {"type": "string", "description": "New fulfillment status."},
        },
        "required": ["fulfillment_id", "status"],
    },
    "get_merchant_orders": {
        "type": "object",
        "properties": {"merchant_id": {"type": "string", "description": "The merchant id."}},
        "required": ["merchant_id"],
    },
    "get_merchant_profile": {
        "type": "object",
        "properties": {"merchant_id": {"type": "string", "description": "The merchant id to look up."}},
        "required": ["merchant_id"],
    },
    "list_merchants": {"type": "object", "properties": {}, "required": []},
    "get_store_by_merchant": {
        "type": "object",
        "properties": {"merchant_id": {"type": "string", "description": "The merchant id. Optional — resolved from the signed-in user's merchant when omitted. NEVER pass a user id here."}},
        "required": [],
    },
    "get_merchant_by_owner": {
        "type": "object",
        "properties": {"user_id": {"type": "string", "description": "The owner user id. Optional — defaults to the signed-in user's id."}},
        "required": [],
    },
    "create_share_link": {
        "type": "object",
        "properties": {
            "store_id": {"type": "string", "description": "The store to link to (looked up via get_store_by_merchant if needed)."},
            "product_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Product ids to embed. Omit (or pass []) for a whole-store link; pass one or more ids for a product-set link.",
            },
            "title": {"type": "string", "description": "Optional label for the link, e.g. 'Summer picks'."},
        },
        "required": ["store_id"],
    },
    "resolve_share_link": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "The share-link code — the part of the URL after /s/."},
        },
        "required": ["code"],
    },
    "get_payout_accounts": {
        "type": "object",
        "properties": {"merchant_id": {"type": "string", "description": "The merchant id."}},
        "required": ["merchant_id"],
    },
    "create_payout_account": {
        "type": "object",
        "properties": {
            "merchant_id": {"type": "string", "description": "The merchant id."},
            "provider": {"type": "string", "description": "Payout provider name."},
            "currency": {"type": "string", "description": "ISO currency code."},
            "external_ref": {"type": "string", "description": "Provider-side reference."},
            "account_last4": {"type": "string", "description": "Last 4 digits of bank account."},
            "bank_name": {"type": "string", "description": "Bank name."},
            "account_holder_name": {"type": "string", "description": "Account holder name."},
            "bank_code": {"type": "string", "description": "Bank code."},
            "routing_number": {"type": "string", "description": "Routing number."},
            "account_type": {"type": "string", "description": "Account type."},
            "country": {"type": "string", "description": "ISO 3166-1 alpha-2 country code."},
            "is_active": {"type": "boolean", "description": "Whether the account is active."},
        },
        "required": ["merchant_id", "provider", "currency", "external_ref"],
    },
    "onboard_merchant": {
        "type": "object",
        "properties": {
            "business_name": {"type": "string", "description": "The user's business/store name — ask the user, never invent one."},
            "slug": {"type": "string", "description": "URL-safe slug; auto-derived from business_name when omitted."},
            "city": {"type": "string", "description": "Business city (optional)."},
            "country": {"type": "string", "description": "ISO 3166-1 alpha-2 country code, e.g. 'NG' (optional)."},
        },
        "required": ["business_name"],
    },
    "create_product": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Product title."},
            "slug": {"type": "string", "description": "URL-safe slug."},
            "description": {"type": "string", "description": "Product description."},
            "fulfillment_type": {"type": "string", "description": "physical, digital, or service."},
            "base_price_amount": {"type": "integer", "description": "Price in MINOR units (kobo): ₦1,000 = 100000."},
            "base_price_currency": {"type": "string", "description": "ISO currency code.", "default": "NGN"},
            "category_id": {"type": "string", "description": "Category id (from get_categories — never invent one)."},
            "merchant_id": {"type": "string", "description": "Merchant id (looked up if omitted)."},
            "store_id": {"type": "string", "description": "Store id (looked up if omitted)."},
            "urls": {"type": "array", "description": "Product image URLs.", "items": {"type": "string"}},
            "status": {
                "type": "string",
                "description": (
                    "'active' publishes the product in the catalog immediately; 'draft' saves it "
                    "unpublished (the backend default). Use 'active' unless the merchant explicitly "
                    "wants to keep it as a draft."
                ),
            },
        },
        "required": ["title"],
    },
    "update_product": {
        "type": "object",
        "properties": {
            "product_id": {"type": "string", "description": "The product to update."},
            "title": {"type": "string", "description": "New title."},
            "description": {"type": "string", "description": "New description."},
            "status": {"type": "string", "description": "'active' publishes, 'draft' unpublishes, 'suspended' suspends."},
            "base_price_amount": {"type": "integer", "description": "New price in minor units (kobo)."},
            "base_price_currency": {"type": "string", "description": "ISO currency code."},
            "category_id": {"type": "string", "description": "New category id."},
            "urls": {"type": "array", "description": "Product image URLs.", "items": {"type": "string"}},
        },
        "required": ["product_id"],
    },
    "upload_product_image": {
        "type": "object",
        "properties": {"product_id": {"type": "string", "description": "The product to attach the image to. Uses the image the user just sent on WhatsApp."}},
        "required": ["product_id"],
    },
    "upload_product_file": {
        "type": "object",
        "properties": {
            "product_id": {"type": "string", "description": "The digital product to attach the file to."},
            "fulfillment": {"type": "string", "description": "Must be 'digital'.", "default": "digital"},
        },
        "required": ["product_id"],
    },
    "suggest_product_from_image": {"type": "object", "properties": {}, "required": []},
    "search_by_image": {"type": "object", "properties": {}, "required": []},
    "update_inventory": {
        "type": "object",
        "properties": {
            "variant_id": {"type": "string", "description": "The product variant id."},
            "quantity_available": {"type": "integer", "description": "New available quantity."},
        },
        "required": ["variant_id", "quantity_available"],
    },
    "review_kyc": {
        "type": "object",
        "properties": {
            "merchant_id": {"type": "string", "description": "The merchant id."},
            "kyc_status": {"type": "string", "description": "New KYC status: pending, test_mode, verified, or rejected."},
            "reason": {"type": "string", "description": "Reason for the review."},
        },
        "required": ["merchant_id", "kyc_status"],
    },
    "request_payout": {
        "type": "object",
        "properties": {
            "merchant_id": {"type": "string", "description": "The merchant id."},
            "amount": {"type": "integer", "description": "Payout amount in minor units."},
            "currency": {"type": "string", "description": "ISO currency code.", "default": "NGN"},
        },
        "required": ["merchant_id", "amount"],
    },
    "get_payout_account": {
        "type": "object",
        "properties": {
            "merchant_id": {"type": "string", "description": "The merchant id."},
            "payout_id": {"type": "string", "description": "The payout account id."},
        },
        "required": ["merchant_id", "payout_id"],
    },
    "update_payout_account": {
        "type": "object",
        "properties": {
            "merchant_id": {"type": "string", "description": "The merchant id."},
            "payout_id": {"type": "string", "description": "The payout account id."},
            "provider": {"type": "string", "description": "Payout provider name."},
            "currency": {"type": "string", "description": "ISO currency code."},
            "external_ref": {"type": "string", "description": "Provider-side reference."},
            "account_last4": {"type": "string", "description": "Last 4 digits of bank account."},
            "bank_name": {"type": "string", "description": "Bank name."},
            "account_holder_name": {"type": "string", "description": "Account holder name."},
            "bank_code": {"type": "string", "description": "Bank code."},
            "routing_number": {"type": "string", "description": "Routing number."},
            "account_type": {"type": "string", "description": "Account type."},
            "country": {"type": "string", "description": "ISO 3166-1 alpha-2 country code."},
            "is_active": {"type": "boolean", "description": "Whether active."},
        },
        "required": ["merchant_id", "payout_id"],
    },
    "delete_payout_account": {
        "type": "object",
        "properties": {
            "merchant_id": {"type": "string", "description": "The merchant id."},
            "payout_id": {"type": "string", "description": "The payout account id."},
        },
        "required": ["merchant_id", "payout_id"],
    },
    "get_merchant_kyc_status": {
        "type": "object",
        "properties": {"merchant_id": {"type": "string", "description": "The merchant id."}},
        "required": ["merchant_id"],
    },
    "search_external_stores": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The product name or description the user is looking for (e.g. 'iPhone 15 Pro Max 256GB')."},
            "location": {"type": "string", "description": "REQUIRED — the city or area to search in. Must come from the user's own words or an agreed saved value; never guess it. If unknown, ask the user first."},
            "limit": {"type": "integer", "description": "Maximum number of external results to return (max 5).", "default": 5},
        },
        "required": ["query", "location"],
    },
}




def parameters_for(tool_name: str) -> dict[str, Any]:
    """Return the OpenAI parameter schema for a tool (empty object schema if unknown)."""
    return TOOL_PARAMETERS.get(tool_name, {"type": "object", "properties": {}, "required": []})

