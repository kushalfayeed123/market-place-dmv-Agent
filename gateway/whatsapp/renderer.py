"""Renderer: maps ui_directive events → WhatsApp messages (SentMessage records).

Follows plan §7 renderer table. All monetary values use the `display` field
from tool results; raw minor-unit integers are never echoed.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("gateway.whatsapp.renderer")

from .port import (
    MAX_BUTTON_TITLE,
    Button,
    ListRow,
    ListSection,
    SentMessage,
    truncate_text,
)
from .meta import MetaWhatsAppClient

MAX_LIST_ROWS = 10
MAX_ROW_TITLE = 24
MAX_ROW_DESCRIPTION = 72

# ── Helpers ────────────────────────────────────────────────────────────────

def _format_price(minor_units: int, currency: str) -> str:
    """Return a display string like '₦1,008' from minor units."""
    if minor_units <= 0:
        return "₦0"
    # Simple formatting: divide by 100, add currency symbol.
    # The actual currency symbol depends on the locale; we use the ISO code
    # as a proxy since the WhatsApp UI only supports plain text numbers.
    amount = minor_units / 100
    # Format with commas, no trailing zeros beyond 2dp if applicable.
    if amount == int(amount):
        formatted = f"{int(amount):,}"
    else:
        formatted = f"{amount:,.2f}"
    return f"{currency} {formatted}"


def _truncate(s: str, limit: int = 4096) -> str:
    return truncate_text(s, limit)


def _order_total_display(total: Any) -> str:
    """Render an order total: PriceView dicts become their display string so
    the raw {'amount': …, 'currency': …} repr never leaks into a message."""
    if isinstance(total, dict):
        display = total.get("display")
        if display:
            return str(display)
        try:
            return format_price(int(total.get("amount") or 0), total.get("currency") or "NGN")
        except (TypeError, ValueError):
            return ""
    return str(total) if total else ""


# ── Renderer ───────────────────────────────────────────────────────────────

def _render_product_card(p: dict) -> SentMessage:
    """Render a ProductCard: image with caption + reply buttons."""
    name = p.get("name", "")
    price = p.get("price", {})
    price_display = price.get("display", format_price(price.get("amount", 0), price.get("currency", "NGN")))
    image_url = p.get("image_url")
    # If there's no image, fall back to a text-only message so the product
    # is still visible to the user (instead of disappearing).
    if not image_url:
        caption = f"{name}\n{price_display}" if price_display else name
        return SentMessage(
            to="",
            kind="text",
            body=caption,
        )
    caption = f"{name}\n{price_display}" if price_display else name
    return SentMessage(
        to="",
        kind="image",
        body="",
        image_url=image_url,
        caption=caption,
    )


def _render_product_detail(p: dict) -> SentMessage:
    """Render a ProductDetail: same as ProductCard but with more detail."""
    return _render_product_card(p)


def _render_product_grid(products: list[dict], show_more: bool = False) -> SentMessage:
    """Render a ProductGrid list message (max 10 rows = 9 + "Show more").

    Tolerates KB-doc items (which carry ``title``/``text`` but no ``name``) and
    missing prices so a list is never rejected by Meta for an empty row title.
    """
    rows: list[ListRow] = []
    # Use 9 rows + "Show more" so the total never exceeds Meta's 10-row limit.
    limit = MAX_LIST_ROWS - 1  # 9
    for i, p in enumerate(products[:limit]):
        name = p.get("name") or p.get("title") or f"Product {i + 1}"
        price = p.get("price") if isinstance(p.get("price"), dict) else {}
        meta = p.get("metadata") if isinstance(p.get("metadata"), dict) else {}
        price_display = price.get("display") or format_price(
            price.get("amount") or meta.get("price_amount") or 0,
            price.get("currency") or meta.get("currency") or "NGN",
        )
        row_id = str(p.get("id") or p.get("doc_id") or meta.get("product_id") or f"item-{i}")
        # Omit description key when it would be empty (Meta can reject it).
        desc = f"{price_display}"[:MAX_ROW_DESCRIPTION] if price_display else None
        rows.append(
            ListRow(
                id=row_id,
                title=str(name)[:MAX_ROW_TITLE] or f"Product {i + 1}",
                description=desc,
            )
        )
    if len(products) > limit:
        show_text = "Show more" if show_more else "See more"
        rows.append(ListRow(id="show_more", title=show_text, description=""))
    total = len(products)
    if total == 0:
        # No products — don't send an empty list; return text so the caller
        # (adapter) can skip sending entirely.
        return SentMessage(to="", kind="text", body="")
    body = f"{total} product{'s' if total != 1 else ''} available:"
    # If every row had no renderable data, fall back to plain-text listing.
    if not any(r.title for r in rows):
        lines = []
        for i, p in enumerate(products[:limit]):
            nm = p.get("name") or p.get("title") or p.get("text", "")[:40] or f"Product {i + 1}"
            pr = p.get("price") if isinstance(p.get("price"), dict) else {}
            pd = pr.get("display") or ""
            lines.append(f"{i + 1}. {nm}" + (f" — {pd}" if pd else ""))
        return SentMessage(to="", kind="text", body=truncate_text("\n".join(lines)))
    return SentMessage(
        to="",
        kind="list",
        body=body,
        sections=[ListSection(title="Products", rows=rows)],
    )


def _render_cart_summary(cart_items: list[dict]) -> SentMessage:
    """Render CartSummary: short text summary + buttons."""
    if not cart_items:
        return SentMessage(to="", kind="text", body="Your cart is empty.")
    lines: list[str] = []
    total_minor = 0
    currency = "NGN"
    for item in cart_items:
        name = item.get("product_name", "")
        price_minor = item.get("unit_price", {}).get("amount", 0) or 0
        qty = item.get("quantity", 1)
        total_minor += price_minor * qty
        currency = item.get("unit_price", {}).get("currency", currency)
        lines.append(f"{name} x {qty} – {format_price(price_minor, currency)}")
    total_display = format_price(total_minor, currency)
    body = "\n".join(lines) + f"\nTotal: {total_display}"
    # Buttons: Checkout / Keep shopping / Remove item (simplified)
    buttons = [
        Button(id="checkout", title="Checkout"),
        Button(id="keep", title="Keep shopping"),
    ]
    return SentMessage(
        to="",
        kind="buttons",
        body=body,
        buttons=buttons,
    )


def _render_payment_selection(providers: list[dict]) -> SentMessage:
    """Render PaymentSelection: buttons for available methods.

    Meta rejects interactive messages with zero buttons, so when nothing is
    selectable we fall back to plain text instead of sending an empty list.
    """
    buttons: list[Button] = []
    for p in providers:
        if not isinstance(p, dict):
            continue
        key = p.get("key", "")
        if not key:
            continue
        name = p.get("label", key)
        if key == "pay_on_delivery":
            btn_title = "Pay on Delivery"
        else:
            btn_title = f"Pay with {name}"
        # Meta caps button titles at 20 chars; truncate to avoid ValueError.
        btn_title = btn_title[:MAX_BUTTON_TITLE]
        buttons.append(Button(id=key, title=btn_title))
    if not buttons:
        return SentMessage(
            to="",
            kind="text",
            body="No payment methods are available right now — please try again in a moment.",
        )
    body = "Choose a payment method:"
    return SentMessage(to="", kind="buttons", body=body, buttons=buttons)


def _render_confirmation_dialog(title: str, message: str) -> SentMessage:
    """Render ConfirmationDialog: plain summary + Yes/No."""
    buttons = [
        Button(id="yes", title="Yes"),
        Button(id="no", title="No"),
    ]
    return SentMessage(to="", kind="buttons", body=f"{title}: {message}", buttons=buttons)


def _render_product_draft_suggestion(props: dict) -> SentMessage:
    """Render ProductDraftSuggestion on WhatsApp: a summary of the model's
    guess + Approve / Edit buttons.  The merchant then replies 'approve' or
    'edit <field> <value>' to refine before the product is created."""
    draft = props.get("draft") or props
    s = draft.get("suggestion") or {}
    # Don't render a blank card — if there's no real suggestion, skip it.
    if not s.get("title") and not s.get("description"):
        return SentMessage(to="", kind="text", body="")
    conf = s.get("confidence", 0)
    try:
        conf_pct = f"{float(conf) * 100:.0f}%"
    except (TypeError, ValueError):
        conf_pct = "?"
    price = s.get("suggested_price_minor", 0)
    currency = s.get("currency", "NGN")
    try:
        price_display = format_price(int(price), currency)
    except (TypeError, ValueError):
        price_display = f"{currency} {price}"
    lines = [
        "📦 *Suggested product* (confidence " + conf_pct + ")",
        f"Title: {s.get('title', '')}",
        f"Category: {s.get('category_name', '')}",
        f"Type: {s.get('fulfillment_type', '')}",
        f"Price: {price_display}",
        f"Description: {s.get('description', '')}",
    ]
    if s.get("reasoning"):
        lines.append(f"Why: {s['reasoning']}")
    lines.append("Reply 'approve' to create, or 'edit <field> <value>' to change.")
    buttons = [
        Button(id="approve_draft", title="Approve"),
        Button(id="edit_draft", title="Edit"),
    ]
    return SentMessage(to="", kind="buttons", body="\n".join(lines), buttons=buttons)


def _render_external_store_results(results: list[dict]) -> SentMessage:
    """Render ExternalStoreResults: up to 3 results + outside-Markto disclosure.

    Each result may carry a ``tracked_url`` (or ``target_url``) — if present,
    the URL is included in the message body so the user can click it (WhatsApp
    auto-detects URLs in text messages).  When no tracked_url is available the
    store name and title are shown instead.
    """
    lines: list[str] = []
    for r in results[:3]:
        store = r.get("store_name", "")
        title = r.get("product_title", "")
        price = r.get("price_text")
        # Use price_str only when price is not None and not the literal string "None".
        price_str = f" – {price}" if price and price != "None" else ""
        tracked = r.get("tracked_url") or r.get("target_url")
        # Show the store + title; if a tracked URL exists, append it.
        if tracked:
            lines.append(f"{store}: {title}{price_str} (link: {tracked})")
        else:
            lines.append(f"{store}: {title}" + price_str)
    disclaimer = "These sellers are outside Markto. Markto's payment protection does not apply. Check prices and availability on the seller's site."
    body = "External results:"
    if not lines:
        body = "No external results found."
    else:
        body = "\n".join(lines) + f"\n{disclaimer}"
    buttons = [
        Button(id="show_more", title="Show more"),
        Button(id="search_again", title="Search again"),
    ]
    return SentMessage(to="", kind="text", body=body)


# ── Main render function ──────────────────────────────────────────────────

def render_directive(component: str, props: dict[str, Any]) -> SentMessage:
    """Entry point: convert a directive component + props into a SentMessage.

    Unknown components fall back to the accompanying text if present, or a
    generic calm sentence.
    """
    # Extract common props
    text = props.get("text", "")
    items = props.get("items", [])
    # The agent may use "products" instead of "items" for ProductGrid.
    products_list = props.get("products", [])
    grid_items = items if items else (products_list if isinstance(products_list, list) else [])
    results = props.get("results", [])  # ExternalStoreResults uses `results`, not `items`
    product = props.get("product")
    product_id = props.get("product_id")
    provider = props.get("providers")
    methods = props.get("methods")
    title = props.get("title", "")
    message = props.get("message", "")
    url = props.get("url")
    show_more = props.get("show_more", False)

    if component == "ProductGrid":
        return _render_product_grid(grid_items or [], show_more=show_more)
    if component in ("ProductCard", "ProductDetail"):
        if product:
            return _render_product_card(product)
        if product_id:
            # Fallback: show nothing; the model should not render bare IDs.
            return SentMessage(to="", kind="text", body="Product detail unavailable.")
        return SentMessage(to="", kind="text", body="Product unavailable.")
    if component == "CartSummary":
        return _render_cart_summary(items or [])
    if component == "PaymentSelection":
        # The agent emits props as {"methods": [...]}; older callers used
        # {"providers": [...]}. Accept both or payment buttons never render.
        return _render_payment_selection(provider or methods or [])
    if component == "ConfirmationDialog":
        return _render_confirmation_dialog(title or "Confirm", message or "")
    if component == "ProductDraftSuggestion":
        return _render_product_draft_suggestion(props)
    if component == "PaymentCapturePanel":
        url = url or ""
        return SentMessage(to="", kind="text", body=f"Pay now: {url}" if url else "Payment pending.")
    if component == "CategoryList":
        cats = props.get("items") or props.get("categories") or []
        lines = [
            f"• {c.get('name', '')}".rstrip()
            for c in cats[:15]
            if isinstance(c, dict) and c.get("name")
        ]
        if not lines:
            return SentMessage(to="", kind="text", body="No categories found.")
        return SentMessage(to="", kind="text", body="Categories:\n" + "\n".join(lines))
    if component == "OrderList":
        # Enumerate the orders instead of a bare "Order update." stub.
        orders = props.get("orders") or props.get("items") or []
        lines = []
        for o in orders[:5]:
            if not isinstance(o, dict):
                continue
            num = o.get("order_number") or o.get("id", "")
            st = o.get("status", "")
            tot = _order_total_display(o.get("total"))
            lines.append(f"• {num}" + (f" — {st}" if st else "") + (f" ({tot})" if tot else ""))
        body = "Your orders:\n" + "\n".join(lines) if lines else "You don't have any orders yet."
        return SentMessage(to="", kind="text", body=body)
    if component in ("OrderDetail", "OrderSuccess", "OrderConfirmation", "FulfillmentTracker"):
        # Short plain text summary
        order_number = props.get("order_number", "")
        status = props.get("status", "")
        total = _order_total_display(props.get("total"))
        body_parts: list[str] = []
        if order_number:
            body_parts.append(f"Order {order_number}")
        if status:
            body_parts.append(f"Status: {status}")
        if total:
            body_parts.append(f"Total: {total}")
        body = " ".join(body_parts) or "Order update."
        return SentMessage(to="", kind="text", body=body)
    if component == "MerchantBalanceCard":
        return SentMessage(to="", kind="text", body="Balance summary available on the web.")
    if component == "LedgerTable":
        return SentMessage(to="", kind="text", body="Ledger entries available on the web.")
    if component == "ShareLink":
        return SentMessage(to="", kind="text", body=url or "Share link unavailable.")
    if component == "ExternalStoreResults":
        return _render_external_store_results(results or items or [])
    if component == "SignInPrompt":
        return SentMessage(to="", kind="text", body="Sign in to continue.")
    if component == "ErrorMessage":
        return SentMessage(to="", kind="text", body=text or "Something went wrong.")
    # Unknown directive: fallback to accompanying text
    return SentMessage(to="", kind="text", body=text or "I didn't understand that directive.")


def format_price(minor_units: int, currency: str = "NGN") -> str:
    """Public helper — same logic as _format_price but standalone."""
    if minor_units <= 0:
        return f"{currency} 0"
    amount = minor_units / 100
    if amount == int(amount):
        return f"{currency} {int(amount):,}"
    return f"{currency} {amount:,.2f}"


# ── WhatsApp send helpers ─────────────────────────────────────────────────

async def send_via_port(port: MetaWhatsAppClient, to: str, msg: SentMessage) -> None:
    """Dispatch a SentMessage through the Meta port, filling the `to` field."""
    m = SentMessage(to=to, kind=msg.kind, body=msg.body, buttons=msg.buttons, sections=msg.sections, url=msg.url, image_url=msg.image_url, caption=msg.caption)
    if m.kind == "text":
        await port.send_text(to=to, body=m.body)
    elif m.kind == "buttons":
        await port.send_buttons(to=to, body=m.body, buttons=m.buttons)
    elif m.kind == "list":
        await port.send_list(to=to, body=m.body, button_text="Menu", sections=m.sections)
    elif m.kind == "image":
        await port.send_image(to=to, image_url=m.image_url, caption=m.caption)
    elif m.kind == "link":
        await port.send_link_button(to=to, body=m.body, url=m.url or "", title=m.caption or "")


# ── Renderer class ────────────────────────────────────────────────────────

class WhatsAppRenderer:
    """Keeps state (port, config) and renders directives through the port."""

    def __init__(self, port: Any, config: dict) -> None:
        self.port = port
        self.config = config

    async def render_and_send(self, component: str, props: dict[str, Any], to: str) -> None:
        msg = render_directive(component, props)
        # Skip empty text bodies (e.g. empty ProductGrid) — nothing to show.
        if msg.kind == "text" and not (msg.body or "").strip():
            return
        await send_via_port(self.port, to, msg)
        # ProductGrid: also send each product's image (up to a small cap) so the
        # user sees the actual product photos on WhatsApp, not just a text list.
        if component == "ProductGrid":
            items = props.get("items") or props.get("products") or []
            if isinstance(items, list):
                sent_images = 0
                for p in items:
                    if not isinstance(p, dict):
                        continue
                    image_url = p.get("image_url") or (p.get("urls") or [None])[0]
                    if not image_url:
                        continue
                    name = p.get("name") or p.get("title") or ""
                    price = p.get("price") if isinstance(p.get("price"), dict) else {}
                    price_display = price.get("display", "")
                    caption = name + (f"\n{price_display}" if price_display else "")
                    try:
                        await self.port.send_image(to=to, image_url=image_url, caption=caption[:1024] or None)
                        sent_images += 1
                    except Exception as exc:
                        logger.warning("WA product image send failed: %r", exc)
                    if sent_images >= 5:  # keep the chat readable
                        break