"""WhatsApp adapter â€” handles verification, dedupe, per-user locking, echo mode,
and running the agent turn in-process.  Shares the gateway's Redis, sessions,
agent, and port so behaviour is identical to the /sse endpoint."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import re
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import PlainTextResponse, Response

from .meta import MetaWhatsAppClient
from .port import (
    MAX_TEXT_LENGTH,
    INTERACTIVE_BODY_LIMIT,
    SentMessage,
    WhatsAppPort,
    truncate_text,
)
from .renderer import WhatsAppRenderer

logger = logging.getLogger("gateway.whatsapp.adapter")

# How long an onboarding state may stay pending before it auto-expires.15 minutes
# matches the backend session-token TTL and prevents users from being trapped
# indefinitely if they abandon mid-flow.
ONBOARDING_TIMEOUT_SECONDS = 15 * 60

# Fields a user may change during onboarding via "change <field> <value>".
# Anything else (step, resume_message, role via change, wa_id, ...) is rejected
# so the state machine cannot be short-circuited.
ONBOARDING_EDITABLE_FIELDS = {"name", "email", "role"}

# Phrases that trigger a full wipe of the user's channel state ("forget me").
FORGET_COMMANDS = {
    "forget me", "wipe my data", "delete my data", "erase my data",
    "forget my account", "delete my account", "wipe my account",
}
# Phrases that opt the number out of notifications (kept but flagged).
OPT_OUT_COMMANDS = {"opt out", "unsubscribe", "stop notifications", "stop all"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_MD_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_MD_STRIKETHROUGH = re.compile(r"~~([^~]+)~~")
_MD_HEADER = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MD_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
_MD_TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", re.MULTILINE)


def markdown_to_whatsapp(text: str) -> str:
    """Convert common markdown to WhatsApp's mini-markup.

    WhatsApp supports *bold*, _italic_, ~strikethrough~ and ```monospace```.
    Headers, tables and inline links are flattened to plain text because
    WhatsApp renders them raw or not at all.
    """
    if not text:
        return text
    text = _MD_LINK.sub(lambda m: f"{m.group(1)} ({m.group(2)})", text)
    text = _MD_BOLD.sub(r"*\1*", text)
    text = _MD_ITALIC.sub(r"_\1_", text)
    text = _MD_STRIKETHROUGH.sub(r"~\1~", text)
    text = _MD_HEADER.sub("", text)
    # Drop table separator rows entirely, then strip leading/trailing pipes
    # from remaining table rows and join cells with " | ".
    text = _MD_TABLE_SEP.sub("", text)
    text = _MD_TABLE_ROW.sub(lambda m: m.group(0).strip().strip("|").replace("|", " | "), text)
    return text


def split_long_text(body: str, limit: int = MAX_TEXT_LENGTH) -> list[str]:
    """Split a long body into multiple messages so no word is ever cut in half.

    Prefers paragraph boundaries, then line boundaries, then whitespace between
    words. A single token longer than ``limit`` (e.g. an unbroken URL) is the
    only case that gets hard-split, since there is no word boundary to honour.
    """
    if len(body) <= limit:
        return [body]

    chunks: list[str] = []

    def _flush() -> None:
        nonlocal _current
        if _current.strip():
            chunks.append(_current.strip())
        _current = ""

    def _add_word(word: str) -> None:
        """Append a word, breaking on the boundary — never mid-word."""
        nonlocal _current
        if len(word) > limit:
            # Single unbroken token (URL, hash): no boundary exists. Break it
            # at the limit but keep the remainder for the next chunk instead of
            # truncating it away entirely.
            _flush()
            while len(word) > limit:
                chunks.append(word[:limit])
                word = word[limit:]
            _current = word
            return
        candidate = f"{_current} {word}" if _current else word
        if len(candidate) <= limit:
            _current = candidate
        else:
            _flush()
            _current = word

    _current = ""
    # Split on paragraphs first; within a paragraph, split on hard lines, then
    # accumulate word by word.
    for para in body.split("\n\n"):
        if not para.strip():
            _flush()
            continue
        lines = para.split("\n")
        for li, line in enumerate(lines):
            is_last_line = li == len(lines) - 1
            if _current and len(_current) + len(line) + 1 > limit:
                _flush()
            for word in line.split(" "):
                if word:
                    _add_word(word)
                else:
                    _current = (_current + " ") if _current else _current
            if not is_last_line and _current:
                _flush()
    _flush()
    return chunks or [truncate_text(body, limit)]


def _wa_id_hash(wa_id: str) -> str:
    return hashlib.sha256(wa_id.encode()).hexdigest()


def _session_id(wa_id: str) -> str:
    return "wa-" + hashlib.sha256(("session:" + wa_id).encode()).hexdigest()[:32]


def _dedupe_key(msg_id: str) -> str:
    return f"wa:dedupe:{msg_id}"


def _lock_key(wa_id: str) -> str:
    return f"wa:lock:{hashlib.sha256(wa_id.encode()).hexdigest()[:16]}"


def _extract_user_message(msg: dict[str, Any]) -> str:
    """Extract the user's text from any inbound Meta message type.

    Handles text, interactive button replies, and interactive list replies so
    tapping a product in a list or a "Checkout" button is understood as a real
    message instead of "I didn't catch that.".

    Also handles location messages — extracts the place name if present, or
    falls back to a generic "my current location" marker so the agent can use
    the shared location without asking again.
    """
    mtype = msg.get("type", "")
    if mtype == "text":
        return (msg.get("text", {}).get("body", "") or "").strip()
    if mtype == "interactive":
        interactive = msg.get("interactive", {}) or {}
        itype = interactive.get("type", "")
        if itype == "button_reply":
            br = interactive.get("button_reply", {}) or {}
            title = (br.get("title", "") or "").strip()
            rid = (br.get("id", "") or "").strip()
            # Pass the ID so the agent can resolve what was actually tapped
            # instead of guessing from a truncated title.
            return f"{title} [id:{rid}]" if rid and title else (title or rid)
        if itype == "list_reply":
            lr = interactive.get("list_reply", {}) or {}
            title = (lr.get("title", "") or "").strip()
            rid = (lr.get("id", "") or "").strip()
            return f"{title} [id:{rid}]" if rid and title else (title or rid)
        return ""
    if mtype == "location":
        loc = msg.get("location", {}) or {}
        name = (loc.get("name") or "").strip()
        address = (loc.get("address") or "").strip()
        if name:
            return name
        if address:
            return address
        # No textual label — return a marker so the session slot gets set.
        return "my current location"
    # image / audio / document / etc. with a caption
    caption = msg.get("caption") or msg.get(mtype, {}).get("caption") if isinstance(msg.get(mtype), dict) else msg.get("caption")
    return (caption or "").strip()


def _extract_media(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Return media info for inbound media messages (image / audio / document /
    video), or None for plain text / interactive / location.

    The returned dict carries: media_id, mime_type, kind ("image"|"audio"|
    "document"|"video"), filename (documents), caption.  The actual bytes are
    fetched later via ``port.fetch_media`` only when the agent/flow needs them
    (e.g. product image upload) — we never download media for plain chat.
    """
    mtype = msg.get("type", "")
    if mtype not in ("image", "audio", "document", "video"):
        return None
    body = msg.get(mtype) or {}
    if not isinstance(body, dict):
        return None
    media_id = body.get("id")
    if not media_id:
        return None
    return {
        "media_id": str(media_id),
        "mime_type": body.get("mime_type", ""),
        "kind": mtype,
        "filename": body.get("filename"),
        "caption": (body.get("caption") or "").strip(),
    }


_REPLY_ID_RE = re.compile(r"\s*\[id:.+\]\s*$")


def _strip_reply_id(text: str) -> str:
    """Strip the ' [id:...]' suffix ``_extract_user_message`` appends to
    interactive replies so literal handlers ('yes', 'approve', 'buyer', …)
    can match the tapped button the same way they match typed text."""
    return _REPLY_ID_RE.sub("", text or "").strip()


def _normalize_wa_id(wa_id: str | None) -> str | None:
    """Strip a leading '+' and whitespace from a WhatsApp ID.

    Meta's outbound Send Message API requires phone numbers in international
    format *without* a leading '+' (e.g. '2348162517211'). Inbound webhook
    payloads may carry the '+' prefix, so we normalize before using the ID as
    a 'to' recipient.
    """
    if wa_id is None:
        return None
    return wa_id.strip().lstrip("+")


# ---------------------------------------------------------------------------
# Renderer â€” turn agent events into WhatsApp messages
# ---------------------------------------------------------------------------


def _render_text(body: str) -> SentMessage:
    return SentMessage(to="", kind="text", body=truncate_text(body))


def _render_echo(body: str) -> SentMessage:
    return SentMessage(to="", kind="text", body=f"Echo: {truncate_text(body)}")


async def _safe_send_text(port: Any, to: str, body: str) -> None:
    """Send a WhatsApp text message, swallowing provider errors.

    Meta API failures (bad token, invalid phone number, rate limits, etc.)
    must never crash the webhook. We log the error and always return 200 to
    Meta so it stops redelivering the webhook.
    """
    try:
        await port.send_text(to=to, body=body)
    except Exception as exc:  # provider errors, network issues, etc.
        logger.warning("WhatsApp send_text failed to %s: %r", to, exc)


def _directive_to_text(component: str, props: dict) -> str:
    """Fallback: render a directive's props as plain text when the interactive
    renderer fails (e.g. Meta rejects a list).  Ensures the user always sees
    the actual data — especially external store links."""
    if component == "ExternalStoreResults":
        results = props.get("results") or props.get("items") or []
        if isinstance(results, list) and results:
            lines = []
            for i, r in enumerate(results[:5]):
                if not isinstance(r, dict):
                    continue
                store = r.get("store_name", "")
                title = r.get("product_title", "")
                price = r.get("price_text", "")
                url = r.get("tracked_url") or r.get("target_url", "")
                line = f"{i + 1}. {store}: {title}"
                if price:
                    line += f" – {price}"
                if url:
                    line += f"\n   {url}"
                lines.append(line)
            disclaimer = props.get("disclosure", "")
            if disclaimer:
                lines.append(disclaimer)
            return "\n".join(lines)
        return ""
    if component == "ProductGrid":
        items = props.get("items") or props.get("products") or []
        if isinstance(items, list) and items:
            lines = []
            for i, p in enumerate(items[:10]):
                if not isinstance(p, dict):
                    continue
                nm = p.get("name") or p.get("title") or f"Product {i + 1}"
                pr = p.get("price") if isinstance(p.get("price"), dict) else {}
                pd = pr.get("display", "")
                lines.append(f"{i + 1}. {nm}" + (f" — {pd}" if pd else ""))
            return "\n".join(lines)
        return ""
    if component == "CartSummary":
        items = props.get("items") or []
        if isinstance(items, list) and items:
            lines = []
            for it in items:
                if isinstance(it, dict):
                    nm = it.get("product_name", "")
                    qty = it.get("quantity", 1)
                    lines.append(f"{nm} × {qty}")
            return "\n".join(lines)
        return "Your cart is empty."
    return ""


# ---------------------------------------------------------------------------
# Public adapter
# ---------------------------------------------------------------------------


class WhatsAppAdapter:
    """Adapter that wires the gateway pieces together for the WhatsApp channel.

    All shared state (Redis, sessions, agent, port) is injected from the
    gateway so there is no duplication.
    """

    def __init__(
        self,
        *,
        config: dict,
        redis_client: Any,
        sessions: Any,
        agent: Any,
        port: WhatsAppPort,
        backend_client: Any,
        gate: Any = None,
    ) -> None:
        self.config = config
        self.redis = redis_client
        self.sessions = sessions
        self.agent = agent
        self.port = port
        self.backend_client = backend_client
        # Confirmation gate for mutating_financial tools (optional; when None
        # the 6b confirmation path degrades gracefully instead of crashing).
        self.gate = gate
        # Optional lazy factories (set by the gateway lifespan) so agent /
        # backend_client resolve to the live singletons after startup.
        self._agent_factory = None
        self._backend_factory = None
        self._gate_factory = None
        # Set by the thin route handlers so handle_*_raw can reach the request.
        self._last_request: Any = None

    def _resolve_agent(self) -> Any:
        if self.agent is not None:
            return self.agent
        if self._agent_factory is not None:
            self.agent = self._agent_factory()
        return self.agent

    def _resolve_backend(self) -> Any:
        if self.backend_client is not None:
            return self.backend_client
        if self._backend_factory is not None:
            self.backend_client = self._backend_factory()
        return self.backend_client

    def _resolve_gate(self) -> Any:
        if self.gate is not None:
            return self.gate
        if self._gate_factory is not None:
            self.gate = self._gate_factory()
        return self.gate

    # ------------------------------------------------------------------
    # GET /webhooks/whatsapp  â€” handshake
    # ------------------------------------------------------------------

    async def handle_get_verify(self, request: Any) -> Any:
        """Return the hub.challenge if the verify_token matches."""
        mode = request.query_params.get("hub.mode")
        challenge = request.query_params.get("hub.challenge")
        verify_token = request.query_params.get("hub.verify_token")

        if mode == "subscribe" and verify_token == self.config.get("wa_verify_token"):
            return PlainTextResponse(content=challenge)
        raise HTTPException(status_code=403, detail="Invalid handshake")

    async def handle_get_verify_raw(self) -> Any:
        """Handshake using the stored request (set by the thin route handler)."""
        return await self.handle_get_verify(self._last_request)

    async def handle_post_raw(self) -> Any:
        """POST using the stored raw request."""
        request = self._last_request
        raw_body = await request.body()
        payload = await request.json()
        sig = request.headers.get("X-Hub-Signature-256")
        return await self.handle_post_payload(payload, raw_body, sig)

    # ------------------------------------------------------------------
    # POST /webhooks/whatsapp â€” signature, dedupe, lock, echo, agent turn
    # ------------------------------------------------------------------

    async def handle_post_payload(
        self,
        payload: dict[str, Any],
        raw_body: bytes,
        signature_header: str | None,
    ) -> Any:
        """Process an incoming Meta webhook payload.

        Steps (in order):
        1. Verify the X-Hub-Signature-256 signature.
        2. Dedupe by message id (Redis SET NX, 24â€‘h TTL).
        3. Acquire a perâ€‘user lock.
        4. Echo mode: if WHATSAPP_ECHO_MODE, reply and return 200.
        5. Run one agent turn and send the resulting messages.
        6. Release the lock.
        7. Return 200 OK to Meta.
        """

        # â”€â”€ 1. Signature â”€â”€
        if not self._verify_signature(raw_body, signature_header):
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

        # â”€â”€ 2. Collect all messages from the payload â”€â”€
        # Meta can batch multiple messages in one webhook; process each.
        entry = payload.get("entry", [])
        if not entry:
            return Response(status_code=200)
        change = entry[0].get("changes", [])
        if not change:
            return Response(status_code=200)
        value = change[0].get("value", {})
        messages = value.get("messages", [])
        if not messages:
            return Response(status_code=200)

        import uuid as _uuid

        last_response: Any = None
        for msg in messages:
            msg_id = msg.get("id")
            wa_id = _normalize_wa_id(msg.get("from"))
            if not msg_id or not wa_id:
                continue

            # â”€â”€ 3. Per-user lock FIRST â”€â”€
            # Acquire the lock before dedupe so a message is never permanently
            # lost when the lock is held by another request.
            lock_key = _lock_key(wa_id)
            lock_token = _uuid.uuid4().hex
            # Lock TTL covers the full agent turn (turn_timeout is ~100s) so a
            # slow turn cannot be overtaken by a concurrent second message.
            acquired = await self.redis.set(lock_key, lock_token, nx=True, ex=120)
            if not acquired:
                # Another request is processing for this wa_id; ack 200.
                continue

            try:
                # â”€â”€ 4. Dedupe (only after lock acquired) â”€â”€
                dedupe = await self.redis.set(_dedupe_key(msg_id), "1", nx=True, ex=86400)
                if not dedupe:
                    # Already handled this message id; skip.
                    continue

                try:
                    # Process EVERY message in a batched webhook (Meta can
                    # deliver several at once); previously only the first was
                    # handled and the rest were silently dropped with a 200.
                    last_response = await self._process_message(
                        msg, msg_id, wa_id, lock_key, lock_token
                    )
                except Exception:
                    logger.exception(
                        "WhatsApp webhook processing failed for wa_id hash=%s",
                        _wa_id_hash(wa_id)[:12],
                    )
                    await _safe_send_text(
                        self.port,
                        wa_id,
                        "Something went wrong on my end — please try again in a moment.",
                    )
                    last_response = Response(status_code=200)
            finally:
                # Release the lock only if we still hold it.
                try:
                    held = await self.redis.get(lock_key)
                    if isinstance(held, bytes):
                        held = held.decode()
                    if held == lock_token:
                        await self.redis.delete(lock_key)
                except Exception:
                    pass

        return last_response or Response(status_code=200)

    async def _process_message(
        self,
        msg: dict[str, Any],
        msg_id: str,
        wa_id: str,
        lock_key: str,
        lock_token: str,
    ) -> Any:
        """Process a single inbound message (called inside the try/finally)."""
        # â”€â”€ 4. Session â”€â”€
        session_id = _session_id(wa_id)
        session = await self.sessions.get_session(session_id)
        if session is None:
            session = await self.sessions.create_session(
                user_token=None, user_id=None, role=None
            )
            session.session_id = session_id
        # Remember the WhatsApp number so checkout can prefill buyer_phone.
        session.wa_id = wa_id

        # â”€â”€ 4b. Identity resolve (M2): look up wa_id via backend internal
        # endpoint. If found and verified, bind a fresh short-lived token
        # (D3). If unknown, the user may browse the catalog anonymously;
        # authentication (passwordless account creation) only happens
        # when they try to place an order.
        user_message = _extract_user_message(msg)
        # Media messages (image/audio/document): stash the media descriptor on
        # the session so the agent's product-creation flow can fetch + upload
        # it.  The user-facing text is the caption (or a kind marker).
        media = _extract_media(msg)
        if media is not None:
            session.inbound_media = media
            if not user_message:
                user_message = {
                    "image": "I sent a photo",
                    "audio": "I sent a voice note",
                    "document": f"I sent a file ({media.get('filename') or 'document'})",
                    "video": "I sent a video",
                }.get(media["kind"], "I sent an attachment")
        low_msg = (user_message or "").strip().lower()

        # â”€â”€ 4a. Forget-me / opt-out commands: handled BEFORE anything else so
        # they work even mid-onboarding or while opted out.
        if low_msg in FORGET_COMMANDS:
            await self._wipe_user_state(wa_id, session_id)
            return Response(status_code=200)
        if low_msg in OPT_OUT_COMMANDS:
            await self._backend_internal("/internal/whatsapp/opt-out", {"wa_id": wa_id})
            await self.sessions.delete_session(session_id)
            await _safe_send_text(
                self.port, wa_id,
                "You have been opted out and your chat history here was cleared. "
                "Reply START anytime to re-enable notifications.",
            )
            return Response(status_code=200)

        identity = None
        # If we already have a token, check it is still valid (handles expiry:
        # the backend issues ~15 min tokens; once expired /auth/me 401s and we
        # silently re-mint before considering onboarding).
        if session.user_token and not self.config.get("whatsapp_echo_mode"):
            if not await self._validate_token(session.user_token):
                # Stale/expired token: clear and try to re-mint silently.
                # merchant_id must be cleared too — a stale id would leak
                # into merchant-scoped tools of the (now anonymous) session.
                session.user_token = None
                session.user_id = None
                session.role = None
                session.merchant_id = None
                try:
                    token_info = await asyncio.wait_for(self._mint_session_token(wa_id), timeout=4.0)
                except Exception:
                    token_info = None
                if token_info and await self._validate_token(token_info.get("access_token", "")):
                    session.user_token = token_info["access_token"]
                    session.user_id = token_info["user_id"]
                    session.role = token_info["role"]
                    if token_info.get("merchant_id"):
                        session.merchant_id = token_info["merchant_id"]
        if not session.user_token and not self.config.get("whatsapp_echo_mode"):
            try:
                # Bound the lookup so a slow backend never blocks the turn.
                identity = await asyncio.wait_for(self._lookup_identity(wa_id), timeout=4.0)
            except Exception:
                identity = None
            if identity and identity.get("found"):
                if identity.get("opted_out"):
                    if low_msg == "start":
                        # Re-enable notifications and continue normally.
                        await self._backend_internal("/internal/whatsapp/opt-in", {"wa_id": wa_id})
                        await _safe_send_text(self.port, wa_id, "Notifications re-enabled — welcome back!")
                    else:
                        await _safe_send_text(
                            self.port, wa_id,
                            "You have opted out. Reply START to re-enable notifications.",
                        )
                        return Response(status_code=200)
                try:
                    token_info = await asyncio.wait_for(self._mint_session_token(wa_id), timeout=4.0)
                except Exception:
                    token_info = None
                # Validate the minted token before trusting it: a token the backend
                # rejects would make _decide_intent treat the session as signed-in,
                # so the sign-in gate would never fire and every authed tool would
                # 401. Only store the token if /auth/me accepts it.
                if token_info and await self._validate_token(token_info.get("access_token", "")):
                    session.user_token = token_info["access_token"]
                    session.user_id = token_info["user_id"]
                    session.role = token_info["role"]
                    # Cache the merchant id (Merchant.owner_user_id == user id) so
                    # merchant-scoped tools always get the right id.
                    if token_info.get("merchant_id"):
                        session.merchant_id = token_info["merchant_id"]
                    elif identity and identity.get("merchant_id"):
                        session.merchant_id = identity["merchant_id"]
        # Unknown / unreachable backend: continue anonymously. Browsing
        # the catalogue does not require auth; checkout will trigger
        # the SignInPrompt directive and onboarding starts then.

        # â”€â”€ 5. Echo mode â”€â”€
        if self.config.get("whatsapp_echo_mode"):
            body = msg.get("text", {}).get("body", "")
            if body:
                await _safe_send_text(self.port, wa_id, f"Echo: {body}")
            return Response(status_code=200)

        # 6. Onboarding state machine: if we're mid-onboarding, handle the
        # reply deterministically BEFORE running the agent, so "buyer"/"yes"
        # advance the flow instead of being treated as a chat message.
        if session.pending_confirmation and isinstance(session.pending_confirmation, dict) \
                and session.pending_confirmation.get("step"):
            handled = await self._handle_onboarding_reply(session, wa_id, user_message)
            if handled:
                await self.sessions.save_session(session)
                return Response(status_code=200)

        # 6-draft. Product-draft approval flow (merchant vision-assisted creation):
        # if a draft is awaiting approval, "approve" / "edit <field> <value>"
        # are consumed here deterministically before the agent runs.
        if getattr(session, "pending_product_draft", None):
            handled = await self._handle_draft_reply(session, wa_id, user_message)
            if handled:
                await self.sessions.save_session(session)
                return Response(status_code=200)

        # 6a. Auth/account intent: the agent's model classifier detects auth
        # phrases (sign in, log in, create account, open store, sell, etc.)
        # and emits SignInPrompt, which the block below (after the agent turn)
        # catches and routes to the onboarding state machine.  No hardcoded
        # phrase list needed here — the model handles it, and any phrase the
        # model recognises as auth will trigger the same flow.

        # 6b. Confirmation reply handling: if the user replies "yes"/"confirm"
        # to a pending tool confirmation (e.g. checkout), mint a one‑use
        # confirmed token so the agent can execute the pending tool without
        # re-showing the prompt (mirrors the web's Confirm button click).
        confirmed_token = None
        pending = session.pending_confirmation
        if pending and isinstance(pending, dict) and not pending.get("step"):
            # Interactive button replies arrive as "Yes [id:yes]" — strip the
            # id suffix (and fall back to the raw button id) so tapping the
            # Confirm button matches exactly like typing "yes".
            low = _strip_reply_id(user_message).lower()
            if not low:
                m = re.search(r"\[id:([^\]]+)\]\s*$", user_message or "")
                low = (m.group(1) if m else "").strip().lower()
            if low in ("yes", "confirm", "proceed", "checkout", "sure", "ok"):
                token = f"confirm-{session.turn_counter}-{wa_id}"
                tool_name = pending.get("tool_name", "initiate_checkout")
                gate = self._resolve_gate()
                if gate is not None:
                    try:
                        await gate.store_token(
                            session.session_id, session.turn_counter, tool_name, token
                        )
                    except Exception as exc:
                        logger.warning("store confirmed_token failed: %r", exc)
                else:
                    logger.debug("No gate configured; skipping store_token")
                confirmed_token = token

        # 6. Agent turn
        if not user_message.strip():
            await _safe_send_text(self.port, wa_id, "I didn't catch that.")
            return Response(status_code=200)

        # Collect events from the agent turn.
        agent = self._resolve_agent()
        if agent is None:
            await _safe_send_text(
                self.port,
                wa_id,
                "The assistant isn't available right now — please try again in a moment.",
            )
            return Response(status_code=200)
        events: list[dict[str, Any]] = []
        async for ev in agent.run_turn(
            session=session,
            user_message=user_message,
            confirmed_token=confirmed_token,
        ):
            events.append(ev)
        # Persist the session (cart, history, token) after EVERY turn so the
        # next message sees the accumulated state — same as the web /sse path
        # which calls save_session at the end of each streamed turn.
        await self.sessions.save_session(session)

        # Coalesce all text events into ONE message so the reply reads as a
        # single natural sentence instead of many fragments. Directives are
        # still sent as their own interactive messages after the text.
        # Dedupe repeated text parts (same content already sent this turn or
        # in recent history) so the user never sees the same sentence twice.
        renderer = WhatsAppRenderer(self.port, self.config)
        text_parts: list[str] = []
        sign_in_requested = False
        seen_text: set[str] = set()
        # Track which search tools produced hits this turn so we can suppress
        # any "no results" / "couldn't find" text that contradicts them.
        hit_tools: set[str] = set()
        for ev in events:
            if ev.get("type") == "ui_directive":
                d = ev.get("directive", {})
                comp = d.get("component", "")
                props = d.get("props", {}) or {}
                if comp == "SignInPrompt":
                    sign_in_requested = True
                if comp == "ProductGrid":
                    items = props.get("items") or props.get("products") or []
                    if isinstance(items, list) and items:
                        hit_tools.add("search")
                if comp == "ExternalStoreResults":
                    rs = props.get("results") or props.get("items") or []
                    if isinstance(rs, list) and rs:
                        hit_tools.add("external")

        def _is_miss(t: str) -> bool:
            low = t.lower()
            return any(p in low for p in (
                "couldn't find", "no results", "no external results",
                "nothing on markto", "no products found", "could not find",
                "couldn't find any",
            ))

        for ev in events:
            etype = ev.get("type")
            if etype == "text":
                content = (ev.get("content", "") or "").strip()
                # Skip empty; keep miss-text suppression but do NOT dedupe
                # streamed fragments — they should combine into one message.
                if not content:
                    continue
                if _is_miss(content) and hit_tools:
                    continue
                text_parts.append(content)
            elif etype == "ui_directive":
                directive = ev.get("directive", {})
                comp = directive.get("component", "")
                props = directive.get("props", {}) or {}
                if comp == "SignInPrompt":
                    sign_in_requested = True
                try:
                    await renderer.render_and_send(
                        component=comp, props=props, to=wa_id
                    )
                except Exception as exc:
                    logger.warning(
                        "WhatsApp renderer failed for component %s: %r", comp, exc,
                    )
                    # Fall back: render props as plain text so the user still sees data.
                    fallback = _directive_to_text(comp, props)
                    if fallback:
                        text_parts.append(fallback)
            elif etype == "error":
                # When a sign-in prompt fired this turn, the SignInPrompt renderer
                # and the onboarding question already tell the user what to do —
                # don't glue an error line onto that message.
                if sign_in_requested:
                    continue
                text_parts.append(truncate_text(ev.get("error", "Something went wrong.")))

        # Send the coalesced text as WhatsApp message(s). Convert markdown and
        # split on paragraph boundaries so we never cut mid-sentence. Text is
        # sent before directives so the intro arrives first.
        if text_parts:
            combined = markdown_to_whatsapp(" ".join(text_parts))
            chunks = split_long_text(combined, MAX_TEXT_LENGTH)
            for chunk in chunks:
                final = chunk.strip()
                if final:
                    await _safe_send_text(self.port, wa_id, final)

        if sign_in_requested and not (session.pending_confirmation or {}).get("step"):
            # Unauthenticated user tried an action (e.g. checkout): start the
            # onboarding state machine now (unless already mid-onboarding).
            # Remember what they were trying to do so we can resume it after
            # the account is created (like the web's resume_message).
            resume = None
            for ev in events:
                if ev.get("type") == "ui_directive":
                    d = ev.get("directive", {})
                    if d.get("component") == "SignInPrompt":
                        resume = (d.get("props", {}) or {}).get("resume_message")
            session.pending_confirmation = {
                "step": "ask_role",
                "wa_id": wa_id,
                "started_at": time.time(),
                "resume_message": resume or "Please continue my checkout.",
            }
            await _safe_send_text(self.port, wa_id, self._ask_question("ask_role", wa_id))
            await self.sessions.save_session(session)

        return Response(status_code=200)

    # ------------------------------------------------------------------
    # Backend internal calls (M2 identity + session token)
    # ------------------------------------------------------------------

    async def _backend_internal(self, path: str, payload: dict) -> dict | None:
        """Call a backend /internal/* endpoint. Returns the JSON body on 200,
        None otherwise."""
        data, _status = await self._backend_internal_status(path, payload)
        return data

    async def _backend_internal_status(self, path: str, payload: dict) -> tuple[dict | None, int]:
        """Call a backend /internal/* endpoint and return (body, status_code).

        Uses the injected ``backend_client`` when it supports service-key
        internal calls (production: BackendClient with X-Service-Key header);
        otherwise falls back to a direct httpx POST with the service key.
        """
        import httpx

        # Preferred: route through the shared BackendClient so correlation,
        # timeouts and retries are uniform.
        client = self._resolve_backend()
        if client is not None and hasattr(client, "call"):
            try:
                data = await client.call(
                    "POST",
                    path,
                    json_body=payload,
                    headers={"X-Service-Key": self.config.get("internal_service_key", "")},
                )
                return data, 200
            except Exception as exc:
                status = getattr(exc, "status_code", 0) or 0
                logger.warning("internal call %s via client failed: %r", path, exc)
                if status:
                    return None, status

        base = self.config.get("backend_api_url", "http://localhost:8000")
        prefix = self.config.get("backend_api_prefix", "/api/v1")
        key = self.config.get("internal_service_key", "")
        try:
            async with httpx.AsyncClient(timeout=10) as http:
                resp = await http.post(
                    f"{base}{prefix}{path}",
                    json=payload,
                    headers={"X-Service-Key": key},
                )
                if resp.status_code == 200:
                    return resp.json(), 200
                logger.warning(
                    "internal call %s -> %s %s", path, resp.status_code, resp.text[:120]
                )
                return None, resp.status_code
        except Exception as exc:
            logger.warning("internal call %s failed: %r", path, exc)
            return None, 0

    async def _lookup_identity(self, wa_id: str) -> dict | None:
        """Resolve wa_id -> user. Uses the backend internal lookup endpoint;
        in tests the injected backend_client's ``call`` is used instead."""
        client = self._resolve_backend()
        if client is not None and hasattr(client, "call"):
            try:
                return await client.call(
                    "POST",
                    "/internal/whatsapp/identity/lookup",
                    json_body={"wa_id": wa_id},
                    headers={
                        "X-Service-Key": self.config.get("internal_service_key", "")
                    },
                )
            except Exception as exc:
                logger.warning("identity lookup via client failed: %r", exc)
        return await self._backend_internal(
            "/internal/whatsapp/identity/lookup", {"wa_id": wa_id}
        )

    async def _validate_token(self, access_token: str) -> bool:
        """Return True if the backend accepts this token (GET /auth/me).

        Mirrors resolve_identity() in gateway/main.py for the web path. Only
        auth-kind failures invalidate the token; a transient backend error
        keeps it so users are not locked out by a blip. Any other exception
        (including TypeError from a misconfigured client) must NOT be treated
        as "valid" — fail closed.
        """
        if not access_token:
            return False
        client = self._resolve_backend()
        if client is None or not hasattr(client, "call"):
            # Without a client we cannot validate — do not trust the token.
            return False
        try:
            await client.call("GET", "/auth/me", token=access_token)
            return True
        except Exception as exc:
            kind = getattr(exc, "error_kind", "")
            if kind in ("unauthenticated", "permission_denied"):
                logger.info("dropping a rejected whatsapp session token")
                return False
            # Only treat known transient errors as "keep the token".
            status = getattr(exc, "status_code", None)
            if status in (502, 503, 504) or kind == "backend_unreachable":
                return True  # backend unreachable — don't lock the user out
            if status is None and not isinstance(exc, TypeError):
                # Timeouts / connection resets are transient — keeping the
                # token prevents a backend blip from forcing the user through
                # the sign-in/onboarding flow again mid-conversation.
                logger.warning("token validation network error (keeping token): %r", exc)
                return True
            # Any other error (TypeError from a misconfigured client, etc.) —
            # fail closed.
            logger.warning("token validation error (failing closed): %r", exc)
            return False

    async def _mint_session_token(self, wa_id: str) -> dict | None:
        client = self._resolve_backend()
        if client is not None and hasattr(client, "call"):
            try:
                return await client.call(
                    "POST",
                    "/internal/whatsapp/session-token",
                    json_body={"wa_id": wa_id},
                    headers={
                        "X-Service-Key": self.config.get("internal_service_key", "")
                    },
                )
            except Exception as exc:
                logger.warning("session-token via client failed: %r", exc)
        return await self._backend_internal(
            "/internal/whatsapp/session-token", {"wa_id": wa_id}
        )

    # ------------------------------------------------------------------
    # Onboarding state machine (M2)
    # ------------------------------------------------------------------

    def _ask_question(self, step: str, wa_id: str, state: dict | None = None) -> str:
        """Return the question text for each onboarding step. Deterministic —
        never free-form model output. The confirm step is formatted from the
        actual state so role/name/email render instead of showing literals."""
        state = state or {}
        if step == "confirm":
            return (
                "Please confirm your details:\n"
                f"- Role: {state.get('role', 'buyer')}\n"
                f"- Name: {state.get('name', '')}\n"
                f"- Email: {state.get('email', '')}\n"
                "Reply 'yes' to create your account, 'no' to go back, or "
                "'change <field> <value>'."
            )
        questions = {
            "ask_role": "Welcome! Are you a buyer or a merchant? (Please reply 'buyer' or 'merchant')",
            "ask_name": "Great! What is your name? (You can also say 'use my WhatsApp name')",
            "ask_email": "Thanks! What email address should we use for your account?",
            "verify_email": "We sent a verification code to your email. Please reply with the code.",
            "create": "Creating your account...",
        }
        return questions.get(step, "Let's get started. Are you a buyer or a merchant?")

    def _onboarding_expired(self, state: dict) -> bool:
        """True when the onboarding state has been pending longer than the timeout."""
        started = state.get("started_at")
        if not started:
            return False
        try:
            return (time.time() - float(started)) > ONBOARDING_TIMEOUT_SECONDS
        except (TypeError, ValueError):
            return False

    async def _start_onboarding(
        self, session, wa_id: str, port: WhatsAppPort, config: dict
    ) -> Response:
        """Entry point: begin onboarding for an unknown wa_id."""
        session.pending_confirmation = {
            "step": "ask_role",
            "wa_id": wa_id,
            "started_at": time.time(),
        }
        await _safe_send_text(port, wa_id, self._ask_question("ask_role", wa_id))
        return Response(status_code=200)

    async def _handle_onboarding_reply(
        self, session, wa_id: str, user_message: str
    ) -> bool:
        """Advance the onboarding state machine by one step.

        Returns True if the message was consumed by onboarding (caller should
        not run the agent). Returns False to let the agent handle it.
        """
        state = session.pending_confirmation or {}
        step = state.get("step", "")
        # Strip any interactive-reply id suffix so stale button taps during
        # onboarding ("buyer [id:buyer]") still match the literal answers.
        text = _strip_reply_id(user_message)
        low = text.lower()

        # Expire stale onboarding state so users are never trapped indefinitely.
        if self._onboarding_expired(state):
            session.pending_confirmation = None
            return False  # fall through to the agent

        # Global commands: cancel / menu / restart all escape or reset onboarding.
        if low in ("cancel", "menu", "stop", "exit", "quit"):
            session.pending_confirmation = None
            await _safe_send_text(
                self.port, wa_id,
                "Okay, I've cancelled the sign-up. Just send me a message whenever you're ready.",
            )
            return True
        if low in ("start over", "restart"):
            session.pending_confirmation = {
                "step": "ask_role",
                "wa_id": wa_id,
                "started_at": time.time(),
            }
            await _safe_send_text(self.port, wa_id, self._ask_question("ask_role", wa_id))
            return True
        if low == "skip" and step in ("ask_name",):
            state["step"] = "ask_email"
            session.pending_confirmation = state
            await _safe_send_text(self.port, wa_id, self._ask_question("ask_email", wa_id))
            return True
        if low.startswith("change "):
            parts = text.split(" ", 2)
            if len(parts) == 3:
                field, value = parts[1].lower(), parts[2].strip()
                if field not in ONBOARDING_EDITABLE_FIELDS:
                    await _safe_send_text(
                        self.port, wa_id,
                        f"You can only change: {', '.join(sorted(ONBOARDING_EDITABLE_FIELDS))}.",
                    )
                    return True
                # Normalise the role value so 'change role merchant' maps correctly.
                if field == "role":
                    if value.lower() in ("merchant", "sell", "seller"):
                        value = "merchant_owner"
                    elif value.lower() in ("buyer", "buy"):
                        value = "buyer"
                    else:
                        await _safe_send_text(self.port, wa_id, "Role must be 'buyer' or 'merchant'.")
                        return True
                state[field] = value
                session.pending_confirmation = state
                await _safe_send_text(
                    self.port, wa_id,
                    f"Got it — {field} = {value}. {self._ask_question(step, wa_id, state)}",
                )
            else:
                await _safe_send_text(self.port, wa_id, "Please say 'change <field> <value>'.")
            return True

        if step == "ask_role":
            if low in ("buyer", "buy"):
                state["role"] = "buyer"
            elif low in ("merchant", "sell", "seller"):
                state["role"] = "merchant_owner"
            else:
                await _safe_send_text(
                    self.port, wa_id, "Please reply 'buyer' or 'merchant'."
                )
                return True
            state["step"] = "ask_name"
            session.pending_confirmation = state
            await _safe_send_text(self.port, wa_id, self._ask_question("ask_name", wa_id))
            return True

        if step == "ask_name":
            if not text:
                await _safe_send_text(self.port, wa_id, "Please tell me your name.")
                return True
            # "use my WhatsApp name" -> use the display_name_hint stored at
            # registration time (or the wa_id profile name if available).
            if low in ("use my whatsapp name", "whatsapp name", "my name"):
                hint = state.get("display_name_hint") or state.get("wa_profile_name")
                state["name"] = hint or "WhatsApp user"
            else:
                state["name"] = text
            state["step"] = "ask_email"
            session.pending_confirmation = state
            await _safe_send_text(self.port, wa_id, self._ask_question("ask_email", wa_id))
            return True

        if step == "ask_email":
            email = text
            if "@" not in email or "." not in email.split("@")[-1]:
                await _safe_send_text(
                    self.port, wa_id, "That email doesn't look right — please enter a valid email."
                )
                return True
            state["email"] = email
            # Probe whether the email already belongs to a web account: try a
            # register.  200 = new user (proceed to confirm); 409 = existing
            # account (switch to OTP-linking flow); other = transient error.
            probe_payload = {
                "wa_id": wa_id,
                "email": email,
                "first_name": state.get("name", ""),
                "last_name": state.get("last_name", ""),
                "role": state.get("role", "buyer"),
                "display_name_hint": state.get("display_name_hint"),
                # dry_run: probe the email conflict WITHOUT creating the
                # account, so users who later say 'no' / 'change email …'
                # never leave a stale account bound to the old email.
                "dry_run": True,
            }
            _probe, probe_status = await self._backend_internal_status(
                "/internal/whatsapp/register", probe_payload
            )
            if probe_status == 409:
                # Email already registered — send an OTP and ask for it.
                state["step"] = "verify_email"
                session.pending_confirmation = state
                await self._send_email_code(wa_id, email)
                await _safe_send_text(
                    self.port, wa_id,
                    "That email already has an account. I've sent a 6-digit verification "
                    "code to it — please reply with the code.",
                )
                return True
            # New user (200) or transient error: proceed to confirm as before.
            state["step"] = "confirm"
            session.pending_confirmation = state
            await _safe_send_text(self.port, wa_id, self._ask_question("confirm", wa_id, state))
            return True

        if step == "verify_email":
            # Verify the OTP code via the backend; the backend links the wa_id
            # to the existing account as part of verify.
            code = text.strip()
            ok = await self._verify_email_code(wa_id, state.get("email", ""), code)
            if ok:
                await self._complete_after_link(session, wa_id, state)
                return True
            await _safe_send_text(
                self.port, wa_id, "That code didn't match — please try again, or say 'cancel'."
            )
            return True

        if step == "confirm":
            if low in ("yes", "y", "ok", "confirm"):
                await self._finish_onboarding(session, wa_id, self.port, self.config)
                return True
            if low in ("no", "n"):
                state["step"] = "ask_email"
                session.pending_confirmation = state
                await _safe_send_text(self.port, wa_id, self._ask_question("ask_email", wa_id))
                return True
            # anything else: let the change handler deal with it, else re-ask
            await _safe_send_text(self.port, wa_id, self._ask_question("confirm", wa_id, state))
            return True

        # Unknown step: clear and let the agent take over
        session.pending_confirmation = None
        return False

    async def _handle_draft_reply(self, session, wa_id: str, user_message: str) -> bool:
        """Deterministic handling of a pending product draft on WhatsApp.

        "approve" -> create the product via the agent (one replayed turn with
        the approved draft as the user message).  "edit <field> <value>" ->
        update the draft suggestion in place and re-ask.  "cancel" -> drop it.
        Returns True if the message was consumed (caller must not run the agent).
        """
        draft = session.pending_product_draft or {}
        if draft.get("status") != "awaiting_approval":
            return False
        # Strip any interactive-reply id suffix so the Approve/Edit buttons
        # ("Approve [id:approve_draft]") match the literal commands.
        text = _strip_reply_id(user_message)
        low = text.lower()
        if not low:
            m = re.search(r"\[id:([^\]]+)\]\s*$", user_message or "")
            if m and m.group(1).strip().lower() in ("approve_draft", "edit_draft", "approve", "yes"):
                text = "approve" if m.group(1).strip().lower() != "edit_draft" else "edit"
                low = text

        if low in ("cancel", "discard", "no"):
            session.pending_product_draft = None
            await _safe_send_text(self.port, wa_id, "Okay, I've discarded the draft.")
            return True

        if low.startswith("edit "):
            parts = text.split(" ", 2)
            if len(parts) == 3:
                field, value = parts[1].lower(), parts[2].strip()
                allowed = {"title", "description", "category", "fulfillment_type", "price"}
                if field not in allowed:
                    await _safe_send_text(
                        self.port, wa_id,
                        f"You can edit: {', '.join(sorted(allowed))}.",
                    )
                    return True
                sugg = draft.setdefault("suggestion", {})
                if field == "category":
                    sugg["category_name"] = value
                elif field == "price":
                    # Accept "5000" or "₦5,000" — store minor units.
                    digits = re.sub(r"[^0-9]", "", value)
                    try:
                        # Assume the user typed major units (naira) -> minor = *100
                        sugg["suggested_price_minor"] = int(digits) * 100 if digits else 0
                    except ValueError:
                        sugg["suggested_price_minor"] = 0
                elif field == "fulfillment_type":
                    v = value.lower()
                    sugg["fulfillment_type"] = v if v in ("physical", "digital", "service") else "physical"
                else:
                    sugg[field] = value
                await _safe_send_text(
                    self.port, wa_id,
                    f"Updated {field}. Reply 'approve' to create the product, or 'edit ...' again.",
                )
                return True
            await _safe_send_text(self.port, wa_id, "Say 'edit <field> <value>', e.g. edit price 5000.")
            return True

        if low in ("approve", "yes", "create", "ok", "confirm"):
            # Replay through the agent with a structured instruction so the model
            # calls create_product with the approved draft fields.
            sugg = draft.get("suggestion", {})
            instruction = (
                "Create this product from my approved draft: "
                f"title={sugg.get('title','')}; "
                f"description={sugg.get('description','')}; "
                f"category_name={sugg.get('category_name','')}; "
                f"fulfillment_type={sugg.get('fulfillment_type','physical')}; "
                f"price_minor={sugg.get('suggested_price_minor',0)}; "
                f"currency={sugg.get('currency','NGN')}. "
                "Resolve category_name to a real category_id via get_categories. "
                "Pass status='active' so the product is published in the catalog. "
                "If the system says I don't have a merchant/store yet, ask me for "
                "my business name and call onboard_merchant first, then create it. "
                "Then attach the photo I sent earlier as the product image."
            )
            session.pending_product_draft = None
            agent = self._resolve_agent()
            if agent is not None:
                events: list[dict[str, Any]] = []
                async for ev in agent.run_turn(session=session, user_message=instruction, confirmed_token=None):
                    events.append(ev)
                renderer = WhatsAppRenderer(self.port, self.config)
                text_parts: list[str] = []
                for ev in events:
                    et = ev.get("type")
                    if et == "text":
                        c = (ev.get("content", "") or "").strip()
                        if c:
                            text_parts.append(c)
                    elif et == "ui_directive":
                        d = ev.get("directive", {})
                        try:
                            await renderer.render_and_send(component=d.get("component", ""), props=d.get("props", {}) or {}, to=wa_id)
                        except Exception:
                            pass
                if text_parts:
                    await _safe_send_text(self.port, wa_id, truncate_text(" ".join(text_parts)))
            else:
                await _safe_send_text(self.port, wa_id, "The assistant isn't available right now.")
            return True

        return False  # let the agent handle anything else

    async def _send_email_code(self, wa_id: str, email: str) -> bool:
        """Ask the backend to generate + store an OTP and dispatch the email."""
        payload = {"wa_id": wa_id, "email": email}
        result = await self._backend_internal("/internal/whatsapp/email-code/send", payload)
        return result is not None and result.get("ok", False)

    async def _wipe_user_state(self, wa_id: str, session_id: str) -> None:
        """Erase all channel state for this wa_id: backend WhatsApp link +
        pending OTPs, the Redis session (history, cart, onboarding state,
        token), the per-user lock, and any confirmation-gate tokens."""
        # 1. Backend: delete the WhatsAppIdentity row + OTP codes (best-effort).
        try:
            await self._backend_internal("/internal/whatsapp/forget", {"wa_id": wa_id})
        except Exception as exc:
            logger.warning("forget backend call failed: %r", exc)
        # 2. Agent-side Redis: session, lock, OTP keys, gate tokens.
        try:
            await self.sessions.delete_session(session_id)
        except Exception:
            pass
        try:
            await self.redis.delete(_lock_key(wa_id))
        except Exception:
            pass
        ns = getattr(self.sessions, "_ns", "agent")
        wa_hash = hashlib.sha256(wa_id.encode()).hexdigest()
        patterns = [
            f"wa:email:otp:{wa_hash}:*",
            f"{ns}:confirmed_token:{session_id}:*",
        ]
        for pat in patterns:
            try:
                async for key in self.redis.scan_iter(match=pat):
                    await self.redis.delete(key)
            except Exception:
                pass
        await _safe_send_text(
            self.port, wa_id,
            "Done — I've erased your chat history here and unlinked this number from "
            "your account. Send any message to start fresh.",
        )

    async def _verify_email_code(self, wa_id: str, email: str, code: str) -> bool:
        """Verify the email OTP via the backend /internal/whatsapp/email-code/verify
        endpoint. The backend consumes the code and links the wa_id to the
        existing user account on success."""
        try:
            payload = {"wa_id": wa_id, "email": email, "code": code}
            result = await self._backend_internal("/internal/whatsapp/email-code/verify", payload)
            return result is not None and result.get("ok", False)
        except Exception as exc:
            logger.warning("email code verify failed: %r", exc)
            return False

    async def _complete_after_link(self, session, wa_id: str, state: dict) -> None:
        """After the OTP verified and the wa_id was linked to an existing
        account: mint a session token, clear onboarding state, and resume the
        interrupted action (same as _finish_onboarding's tail)."""
        tok = await self._mint_session_token(wa_id)
        if tok and await self._validate_token(tok.get("access_token", "")):
            session.user_token = tok["access_token"]
            session.user_id = tok["user_id"]
            session.role = tok["role"]
            if tok.get("merchant_id"):
                session.merchant_id = tok["merchant_id"]
        else:
            session.user_token = None
            session.user_id = None
            session.role = None
            session.merchant_id = None
        resume = state.get("resume_message")
        session.pending_confirmation = None
        await self.sessions.save_session(session)
        await _safe_send_text(
            self.port, wa_id, "Your account is linked! Let me continue where we left off."
        )
        if resume:
            await _safe_send_text(self.port, wa_id, f"Continuing: {resume}")
            agent = self._resolve_agent()
            if agent is not None:
                events: list[dict[str, Any]] = []
                async for ev in agent.run_turn(
                    session=session, user_message=resume, confirmed_token=None,
                ):
                    events.append(ev)
                renderer = WhatsAppRenderer(self.port, self.config)
                text_parts: list[str] = []
                for ev in events:
                    etype = ev.get("type")
                    if etype == "text":
                        c = (ev.get("content", "") or "").strip()
                        if c:
                            text_parts.append(c)
                    elif etype == "ui_directive":
                        d = ev.get("directive", {})
                        try:
                            await renderer.render_and_send(
                                component=d.get("component", ""),
                                props=d.get("props", {}) or {},
                                to=wa_id,
                            )
                        except Exception:
                            pass
                if text_parts:
                    await _safe_send_text(self.port, wa_id, truncate_text(" ".join(text_parts)))
                # Persist state mutated during the resumed turn (cart, history,
                # pending confirmation) — without this the resumed checkout
                # loses everything the agent did after linking.
                await self.sessions.save_session(session)

    async def _finish_onboarding(
        self, session, wa_id: str, port: WhatsAppPort, config: dict
    ) -> None:
        """Create the account via the backend internal register endpoint, then
        bind a short-lived session token (D3). Idempotent per wa_id."""
        draft = session.pending_confirmation or {}
        payload = {
            "wa_id": wa_id,
            "email": draft.get("email", ""),
            "first_name": draft.get("name", draft.get("first_name", "")),
            "last_name": draft.get("last_name", ""),
            "role": draft.get("role", "buyer"),
            "display_name_hint": draft.get("display_name_hint"),
        }
        # Prefer the injected backend client (tests stub this) so register
        # goes through the same service-key path as production.
        # Register via the backend; distinguish 409 (email already has an
        # account → switch to OTP-linking flow) from other failures.
        reg, reg_status = await self._backend_internal_status("/internal/whatsapp/register", payload)
        if reg_status == 409:
            # Email already belongs to a web account — ask for the OTP.
            draft["step"] = "verify_email"
            session.pending_confirmation = draft
            await self.sessions.save_session(session)
            await self._send_email_code(wa_id, draft.get("email", ""))
            await _safe_send_text(
                port, wa_id,
                "That email already has an account. I've sent a 6-digit verification "
                "code to it — please reply with the code.",
            )
            return
        if reg is None:
            # Clear the onboarding state so the user is not trapped on failure.
            session.pending_confirmation = None
            await self.sessions.save_session(session)
            await _safe_send_text(
                port,
                wa_id,
                "Sorry, I couldn't create your account right now. You can type 'restart' to try again.",
            )
            return
        tok = await self._mint_session_token(wa_id)
        if tok and await self._validate_token(tok.get("access_token", "")):
            session.user_token = tok["access_token"]
            session.user_id = tok["user_id"]
            session.role = tok["role"]
            if tok.get("merchant_id"):
                session.merchant_id = tok["merchant_id"]
        else:
            # Account was created/linked but the token is missing or rejected:
            # stay anonymous so the sign-in gate can re-run cleanly instead of
            # looping on "could not validate credentials".
            session.user_token = None
            session.role = None
            session.user_id = reg.get("user_id") if reg else None
            session.merchant_id = None
        resume = draft.get("resume_message")
        session.pending_confirmation = None
        await self.sessions.save_session(session)
        await _safe_send_text(
            port, wa_id, "Your account is ready! Let me continue where we left off."
        )
        # Resume the interrupted action (e.g. checkout) by replaying the
        # original message through the agent now that we're authenticated.
        if resume:
            await _safe_send_text(port, wa_id, f"Continuing: {resume}")
            agent = self._resolve_agent()
            if agent is not None:
                events: list[dict[str, Any]] = []
                async for ev in agent.run_turn(
                    session=session,
                    user_message=resume,
                    confirmed_token=None,
                ):
                    events.append(ev)
                renderer = WhatsAppRenderer(self.port, self.config)
                text_parts: list[str] = []
                for ev in events:
                    etype = ev.get("type")
                    if etype == "text":
                        c = (ev.get("content", "") or "").strip()
                        if c:
                            text_parts.append(c)
                    elif etype == "ui_directive":
                        d = ev.get("directive", {})
                        try:
                            await renderer.render_and_send(
                                component=d.get("component", ""),
                                props=d.get("props", {}) or {},
                                to=wa_id,
                            )
                        except Exception:
                            pass
                if text_parts:
                    await _safe_send_text(self.port, wa_id, truncate_text(" ".join(text_parts)))
                # Persist state mutated during the resumed turn (cart, history,
                # pending confirmation) — the resumed checkout must survive.
                await self.sessions.save_session(session)

    # ------------------------------------------------------------------
    # Signature verification
    # ------------------------------------------------------------------

    def _verify_signature(self, raw_body: bytes, signature_header: str | None) -> bool:
        """X-Hub-Signature-256 = "sha256=" + hex HMAC-SHA256(raw body, app secret).

        Constant-time compare. Fails CLOSED when no app secret is configured
        outside local dev — otherwise anyone could forge a webhook and get a
        minted session token for any wa_id (including merchants).
        """
        secret = self.config.get("wa_app_secret") or os.getenv("WA_APP_SECRET", "")
        if not secret:
            # Only accept unsigned payloads in explicit local dev (echo mode).
            if self.config.get("whatsapp_echo_mode") and not self._is_production():
                return True
            return False
        if not signature_header:
            return False
        expected = (
            "sha256=" + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
        )
        return hmac.compare_digest(expected, signature_header.strip())

    def _is_production(self) -> bool:
        return bool(os.getenv("RENDER")) or os.getenv("ENV", "").lower() == "production"

    # ------------------------------------------------------------------
    # Router creation
    # ------------------------------------------------------------------

    @classmethod
    def build_router(
        cls,
        *,
        config: dict,
        redis_client: Any,
        sessions: Any,
        agent: Any,
        backend_client: Any,
        port: WhatsAppPort | None = None,
        gate: Any = None,
    ) -> Any:
        """Return a FastAPI Router registered under /webhooks/whatsapp."""
        if port is None:
            port = MetaWhatsAppClient(
                phone_number_id=config["wa_phone_number_id"],
                access_token=config["wa_access_token"],
                graph_version=config["wa_graph_version"],
            )
        adapter = cls(
            config=config,
            redis_client=redis_client,
            sessions=sessions,
            agent=agent,
            port=port,
            backend_client=backend_client,
            gate=gate,
        )

        router = APIRouter()

        @router.get("/webhooks/whatsapp", include_in_schema=False)
        async def get_verify(request: Request) -> Any:
            return await adapter.handle_get_verify(request)

        @router.post("/webhooks/whatsapp", include_in_schema=False)
        async def post_payload(request: Request) -> Any:
            raw_body = await request.body()
            payload = await request.json()
            sig = request.headers.get("X-Hub-Signature-256")
            return await adapter.handle_post_payload(payload, raw_body, sig)

        return router
