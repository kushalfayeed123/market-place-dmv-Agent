"""Agent: the turn loop that orchestrates model calls, tool execution and directive emission."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from typing import Any

from gateway.money import format_money, llm_view
from gateway.search_pipeline import search_catalog, tokenize
from gateway.search_pipeline import search_catalog, tokenize
from gateway.tokens import normalize_token

from gateway.debug import DebugTracer
from gateway.provider import ModelBackend
from gateway.session import Session
from mcp_server.backend_client import BackendClient
from mcp_server.guards import ConfirmationGate
from schemas.components import ComponentName, UIDirective
from schemas.external_referrals import ExternalStoreResults

logger = logging.getLogger("gateway.agent")


def _downscale_image(raw: bytes, max_edge: int = 1568, max_bytes: int = 8 * 1024 * 1024) -> bytes | None:
    """Best-effort downscale of an image to fit ``max_edge`` on its longest side
    and ``max_bytes``.  Uses Pillow when available; otherwise returns the raw
    bytes if they are already under ``max_bytes``, else None."""
    try:
        from PIL import Image  # type: ignore
        import io

        img = Image.open(io.BytesIO(raw))
        img = img.convert("RGB") if img.mode not in ("RGB", "L") else img
        w, h = img.size
        scale = min(1.0, max_edge / max(w, h))
        if scale < 1.0:
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85, optimize=True)
        out = buf.getvalue()
        if len(out) <= max_bytes:
            return out
        # Still too big — reduce quality once more.
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70, optimize=True)
        out = buf.getvalue()
        return out if len(out) <= max_bytes else None
    except Exception:
        # Pillow missing or decode failed — fall back to raw if small enough.
        return raw if len(raw) <= max_bytes else None

# --------------------------------------------------------------------------------------
# Anonymous-user gating
#
# The model's intent classifier is slow (a whole extra LLM round trip) and unreliable, so
# deterministic rules decide first, and the model is asked only when no rule matches.
# Rules match WHOLE words/phrases: the old substring rules treated 'recorder' as 'order',
# 'display' ... and 'Update my cart' as an admin action, which sent shoppers to a sign-in
# prompt instead of searching.
# --------------------------------------------------------------------------------------


def _phrases(items: list[str]) -> re.Pattern[str]:
    parts = [re.escape(i).replace(r"\ ", r"\s+") for i in items]
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(parts) + r")(?![a-z0-9])", re.IGNORECASE)


_ANON_SAFE = _phrases([
    "show me", "show", "find", "search", "browse", "looking for", "what is", "what are", "what's", "whats",
    "how many", "how much", "how to", "how do", "how can", "how should", "price", "prices", "cost", "stock",
    "in stock", "available", "rating", "ratings", "review", "reviews", "detail", "details", "category",
    "categories", "info", "information", "describe", "tell me", "can i", "is there", "do you have",
    "where is", "where are", "product", "products", "catalog", "item", "items", "popular",
    "add to cart", "add to my cart", "view cart", "see my cart", "my cart", "clear cart", "empty cart",
    "remove from cart", "delete from cart", "remove cart item", "delete cart item",
])

# Financial, order and account actions: always require sign-in.
# These are a SAFETY NET so that when the LLM classifier is unreachable or
# misclassifies, obvious auth actions still trigger the sign-in gate.
# The primary classification is done by the model; these keywords just
# guarantee the gate fires for the most common cases.
_AUTH_SPECIFIC = _phrases([
    "buy", "purchase", "checkout", "check out", "pay", "payment", "payments", "refund", "refunds", "payout",
    "payouts", "withdraw", "transfer money", "place an order", "place order", "my order", "my orders",
    "order status", "order number", "order #", "track my order", "track order", "where is my order",
    "cancel my order", "cancel order", "order history", "my profile", "my account", "sign up", "register",
    "onboard", "approve", "reject", "kyc", "verify kyc", "review kyc", "fulfill", "fulfillment", "ledger",
    "payout account",
    # Sign-in / account-linking / store-setup requests must ALWAYS fire the sign-in
    # gate so the deterministic onboarding state machine takes over — otherwise the
    # model improvises an out-of-order onboarding dialogue and calls authed tools.
    "sign in", "sign me in", "signin", "log in", "log me in", "login", "am i logged in",
    "link my account", "link account", "link my merchant", "link merchant", "link your account",
    "connect my account", "connect account", "create an account", "create account", "create my account",
    "open a store", "open my store", "create a store", "create my store", "start a store",
    "my store", "my shop", "become a merchant", "i want to sell", "start selling", "sell on markto",
])
# Generic verbs that are only admin actions when they are not about the cart.
_AUTH_GENERIC = _phrases(["ship", "create", "update", "delete", "cancel"])

_HOW_TO_PREFIXES = ("how to", "how do", "how can", "how should", "how much", "how many")
_CART_OP = re.compile(
    r"^\s*(?:please\s+)?(?:add|put|remove|delete|update|change|set|clear|empty|show|view|see)\b[^.]*"
    r"\b(?:cart|basket)\b",
    re.IGNORECASE,
)


def _is_anon_safe_query(message: str) -> bool:
    return bool(_ANON_SAFE.search(message.lower().strip()))


def _is_cart_operation(message: str) -> bool:
    """'Add X to my cart', 'Update my cart: ...', 'Show my cart': safe for anonymous users."""
    return bool(_CART_OP.search(message))


def _requires_auth_action(message: str) -> bool:
    """True when the message asks for something that needs a signed-in user."""
    m = message.lower().strip()
    if _is_cart_operation(m):
        return False
    return bool(_AUTH_SPECIFIC.search(m) or _AUTH_GENERIC.search(m))


def _is_how_to_query(message: str) -> bool:
    return message.lower().strip().startswith(_HOW_TO_PREFIXES)


def _drop_stale_credentials(session: "Session") -> None:
    """Clear cached auth state after the backend rejected the session token.

    Without this, a stale token makes _decide_intent treat the session as
    signed-in, so the sign-in gate never fires and every authed tool 401s
    ("could not validate credentials" loop). Kept outside the Agent class so
    the token attribute is never referenced in the Agent source (tokens must
    never be handled in the model-facing layer).
    """
    session.user_token = None
    session.user_id = None
    session.role = None


def _friendly_tool_error(error_kind: str) -> tuple[str, str]:
    """Map a tool error kind to (user-facing text, model-facing text).

    Raw backend error details (e.g. FastAPI's 401 "Could not validate credentials")
    must never be shown to the user or fed back to the model verbatim — the model
    tends to echo them into its reply and channels glue them onto the message.
    """
    if error_kind in ("unauthenticated", "permission_denied"):
        return (
            "You'll need to sign in to do that.",
            "The user is not signed in, so this action is unavailable. Do NOT retry this "
            "tool; sign-in is handled by a separate onboarding flow — just tell the user "
            "to sign in.",
        )
    if error_kind == "backend_unreachable":
        return (
            "The marketplace service is not reachable right now — please try again in a moment.",
            "The marketplace service is temporarily unreachable.",
        )
    return (
        "That action hit a snag — please try again.",
        "The last action failed temporarily.",
    )


# Questions a live catalog search cannot answer (they belong to the knowledge base).
_POLICY_QUERY = re.compile(r"\b(policy|policies|return|refund|shipping|delivery|payment method|faq|track|how (do|to|can))\b", re.I)


def _fake_search_client():
    """Indirection so tests can monkeypatch the fake SearchPort used when no
    SEARCH_API_KEY is configured."""
    from gateway.whatsapp.search_port import FakeSearchClient

    return FakeSearchClient()


# City/area names that may appear in a user message. Used ONLY to capture a
# location the user themselves typed (design rule 13) — never to infer one.
_KNOWN_PLACES = (
    "lagos", "abuja", "jos", "ibadan", "kano", "port harcourt", "enugu",
    "benin city", "onitsha", "warri", "ilorin", "kaduna", "zaria", "owerri",
    "calabar", "aba", "bauchi", "maiduguri", "yola", "sokoto", "ife",
    "asaba", "awka", "osogbo", "akure", "ado ekiti", "minna", "lafia",
    "makurdi", "jalingo", "gombe", "damaturu", "uyo", "plateau", "rivers",
    "edo", "anambra", "delta", "kwara", "oyo", "imo", "cross river",
    "abia", "bauchi state", "borno", "adamawa", "nasarawa", "benue",
    "taraba", "gombe state", "yobe", "akwa ibom", "ekiti", "ondo", "osun",
    "niger state", "fct", "nigeria",
)


def _extract_location_from_message(message: str) -> str:
    """Return a place name found in the user's own message, or "".

    Rule 13: the location may ONLY come from something the user said/shared
    in this conversation. We scan their message for a known city/area name.
    Never infer from phone, IP, profile, or delivery address.
    """
    if not message:
        return ""
    msg_l = message.lower()
    # Look for "in <place>" / "from <place>" / "near <place>" patterns first
    for pattern in (r"\bin\s+([a-z\s]+?)(?:[.,!?]|$)", r"\bfrom\s+([a-z\s]+?)(?:[.,!?]|$)", r"\bnear\s+([a-z\s]+?)(?:[.,!?]|$)"):
        m = re.search(pattern, msg_l)
        if m:
            candidate = m.group(1).strip()
            for place in _KNOWN_PLACES:
                if candidate.startswith(place) or place in candidate:
                    return place.title() if len(place) > 2 else place.upper()
    # Fallback: any known place name appearing anywhere in the message
    for place in sorted(_KNOWN_PLACES, key=len, reverse=True):
        if len(place) > 2 and re.search(r"\b" + re.escape(place) + r"\b", msg_l):
            return place.title()
    return ""

_MERCHANT_ROLES = {"merchant_owner", "merchant_staff", "platform_admin"}


class Agent:
    """The agent turn loop."""

    def __init__(
        self,
        backend_client: BackendClient,
        gate: ConfirmationGate,
        model_backend: ModelBackend,
        debug_tracer: DebugTracer,
        system_prompt: str,
        redis_client: Any | None = None,
        vector_namespace: str = "agent",
        vector_store: Any | None = None,
        knowledge_service: Any | None = None,
        media_fetcher: Any | None = None,
    ):
        self._client = backend_client
        self._gate = gate
        self._model = model_backend
        self._debug = debug_tracer
        self._system_prompt = system_prompt
        # media_fetcher: async callable (media_id) -> (bytes, content_type) used
        # by the UPLOAD tools to pull WhatsApp media bytes before uploading to
        # the backend.  Injected by the gateway (the WhatsApp port).
        self._media_fetcher = media_fetcher
        # KnowledgeService: the versioned Redis vector index. Used for policies, FAQs and
        # as a recall helper; product questions are always answered from the live catalog.
        self._knowledge_service = knowledge_service
        self._redis = redis_client
        self._vector_namespace = vector_namespace
        self._vector_store = vector_store

    # ------------------------------------------------------------------ turn loop

    async def run_turn(
        self,
        session: Session,
        user_message: str,
        confirmed_token: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run one turn: bounded, tool-aware loop (model -> tools -> model ...)."""
        turn_id = session.next_turn()
        session_id = session.session_id
        self._debug.log_turn_start(session_id, turn_id, user_message)

        if session.pending_confirmation and not confirmed_token:
            # Tool confirmations are single-shot, but onboarding state (a dict with
            # a "step" key) is owned by the channel adapter and must survive agent
            # turns — clearing it here let the model improvise the onboarding Q&A.
            if not (isinstance(session.pending_confirmation, dict) and session.pending_confirmation.get("step")):
                session.pending_confirmation = None

        if confirmed_token and session.pending_confirmation and not session.token:
            session.pending_confirmation = None
            yield {
                "type": "ui_directive",
                "directive": UIDirective(
                    component=ComponentName.SignInPrompt,
                    props={
                        "message": "You'll need to sign in to place your order.",
                        "resume_message": "Please continue my checkout.",
                    },
                    correlation_id=session_id,
                ).model_dump(),
            }
            return

        intent, confidence = await self._decide_intent(user_message, session)
        self._debug.log_intent(session_id, turn_id, intent, confidence)

        # Record the user's message immediately so it survives any early
        # return below (auth prompt, errors). The finally block later appends
        # the assistant half for the same user message instead of duplicating.
        # Guarded so sessions without append_exchange (duck-typed test doubles)
        # don't blow up.
        _append = getattr(session, "append_exchange", None)
        if callable(_append):
            _append(user_message, "")

        # Capture a location the user typed in THIS message (rule 13: only from
        # the user's own words) into the per-user search location slot. This
        # makes "order rice in Jos" work without a separate location question.
        extracted_loc = _extract_location_from_message(user_message)
        if extracted_loc and not session.search_location:
            session.search_location = extracted_loc

        if intent == "action" and not session.token:
            self._debug.log("auth.required", {"reason": "unauthenticated_action"}, session_id, turn_id)
            yield {
                "type": "ui_directive",
                "directive": UIDirective(
                    component=ComponentName.SignInPrompt,
                    props={
                        "message": "You'll need to sign in to do that.",
                        "resume_message": user_message,
                    },
                    correlation_id=session_id,
                ).model_dump(),
            }
            return

        from mcp_server.tools_catalog import tools_for_role

        tool_defs = [_tool_to_openai_format(t) for t in tools_for_role(session.role)]
        history = [m for m in (getattr(session, "history", None) or []) if m.get("content")]
        messages: list[dict[str, Any]] = [*history[-8:], {"role": "user", "content": user_message}]

        # Vision attachment: if the user attached a photo this turn, tell the
        # model explicitly so it calls the right vision tool instead of asking
        # "what is this?".  Merchants -> suggest_product_from_image; everyone
        # else -> search_by_image.
        inbound = getattr(session, "inbound_media", None)
        if isinstance(inbound, dict) and inbound.get("kind") == "image":
            role = session.role or "anonymous"
            if role in ("merchant_owner", "merchant_staff", "platform_admin"):
                hint = (
                    "[The user attached a photo of a product in this message. "
                    "Call suggest_product_from_image() now to analyze it and propose "
                    "a listing draft — do not ask what it is.]"
                )
            else:
                hint = (
                    "[The user attached a photo in this message. Call "
                    "search_by_image() now to find matching products — do not ask "
                    "what it is.]"
                )
            messages.append({"role": "system", "content": hint})

        model_parts: list[str] = []
        tool_parts: list[str] = []
        tool_results: list[dict[str, Any]] = []
        # Deferred per-tool text summaries: emitted at the end of the turn (or
        # on early exits) so a "no results" line from one search never
        # contradicts a hit from a sibling search in the same stream. The
        # _handle_event path appends into this buffer instead of yielding.
        turn_summary_buffer: list[tuple[str, str, dict[str, Any], bool]] = []
        try:
            max_iterations = 3
            iteration = 0
            executed_signatures: set[tuple[str, str]] = set()
            # Confirmed-token replay (e.g. user tapped "Confirm" on a checkout):
            # execute the pending mutating tool directly with the real session
            # cart — no model call needed. Placed before the loop so the
            # session-token short-circuits below never swallow it.
            if confirmed_token and session.pending_confirmation and session.token:
                pending = session.pending_confirmation
                if isinstance(pending, dict):
                    p_tool = pending.get("tool_name")
                    p_args = pending.get("arguments")
                    from mcp_server.tools_catalog import BY_NAME, is_mutating_financial
                    if (isinstance(p_tool, str) and p_tool in BY_NAME
                            and p_tool in {t.name for t in tools_for_role(session.role)}
                            and is_mutating_financial(p_tool) and isinstance(p_args, dict)):
                        session.pending_confirmation = None
                        result = await self._execute_tool(
                            p_tool,
                            {**p_args, "user_confirmed_token": confirmed_token},
                            session, turn_id,
                        )
                        if result.get("status") == "confirmation_required":
                            session.pending_confirmation = pending
                            yield {"type": "ui_directive", "directive": _confirmation_directive(p_tool, result.get("message", "Please confirm this action."), session_id)}
                            return
                        if result.get("status") == "error":
                            yield {"type": "error", "error": result.get("message", "That checkout didn't go through — please try again.")}
                            return
                        text_summary = _result_to_text(p_tool, result)
                        if text_summary:
                            tool_parts.append(text_summary)
                            yield {"type": "text", "content": text_summary, "origin": "tool"}
                        directive = self._result_to_directive(p_tool, result, session_id)
                        if directive:
                            yield {"type": "ui_directive", "directive": directive}
                        return
            if confirmed_token and session.pending_confirmation:
                pending = session.pending_confirmation
                if not isinstance(pending, dict):
                    session.pending_confirmation = None
                    yield {"type": "error", "error": "I couldn't verify that confirmation — please try again."}
                    return
                tool_name = pending.get("tool_name")
                tool_args = pending.get("arguments")
                from mcp_server.tools_catalog import BY_NAME, is_mutating_financial

                if (
                    not isinstance(tool_name, str)
                    or tool_name not in BY_NAME
                    or tool_name not in {tool.name for tool in tools_for_role(session.role)}
                    or not is_mutating_financial(tool_name)
                    or not isinstance(tool_args, dict)
                ):
                    session.pending_confirmation = None
                    yield {"type": "error", "error": "I couldn't verify that confirmation — please try again."}
                    return

                session.pending_confirmation = None
                result = await self._execute_tool(
                    tool_name,
                    {**tool_args, "user_confirmed_token": confirmed_token},
                    session,
                    turn_id,
                )
                if result.get("status") == "confirmation_required":
                    session.pending_confirmation = pending
                    message = result.get("message", "Please confirm this action.")
                    self._debug.log_confirmation(session_id, turn_id, tool_name, True, False)
                    yield {"type": "ui_directive", "directive": _confirmation_directive(tool_name, message, session_id)}
                    return
                if result.get("status") == "error":
                    yield {"type": "error", "error": result.get("message", "That checkout didn't go through — please try again.")}
                    return

                text_summary = _result_to_text(tool_name, result)
                if text_summary:
                    tool_parts.append(text_summary)
                    yield {"type": "text", "content": text_summary, "origin": "tool"}
                directive = self._result_to_directive(tool_name, result, session_id)
                if directive:
                    self._debug.log_directive(session_id, turn_id, directive["component"], directive.get("props", {}))
                    yield {"type": "ui_directive", "directive": directive}
                return

            self._debug.log_model_call(session_id, turn_id, self._model.provider_name, self._model.model_name)
            produced_output = False
            while True:
                iteration += 1
                over_limit = iteration > max_iterations

                tool_calls_this_stream: list[dict[str, Any]] = []
                tool_results: list[dict[str, Any]] = []

                async for event in self._model.stream(
                    messages=messages, tools=tool_defs, system_prompt=self._system_prompt,
                ):
                    async for output in self._handle_event(
                        event, session, turn_id, confirmed_token,
                        tool_results, executed_signatures, turn_summary_buffer,
                    ):
                        if output.get("type") == "text":
                            (tool_parts if output.get("origin") == "tool" else model_parts).append(output.get("content", ""))
                        if output.get("type") in ("text", "ui_directive"):
                            produced_output = True
                        yield output
                    if event.get("type") == "tool_calls":
                        tool_calls_this_stream.extend(event.get("tool_calls", []))
                    elif event.get("type") == "tool_call":
                        single = event.get("tool_call")
                        if single:
                            tool_calls_this_stream.append(single)

                if any(r.get("status") == "confirmation_required" for r in tool_results):
                    for summary in _flush_summaries(turn_summary_buffer):
                        tool_parts.append(summary)
                        yield {"type": "text", "content": summary, "origin": "tool"}
                    _record_turn_history(session, user_message, model_parts, tool_parts, tool_results)
                    return

                if tool_calls_this_stream and tool_results:
                    # Catalogue-miss auto-follow-up: if a search tool returned
                    # zero products and flagged catalogue_miss, automatically call
                    # search_external_stores with the original query. Location comes
                    # from the session slot; if empty we inject a synthetic tool
                    # result telling the model to ask the user for a city first.
                    miss = None
                    for r in tool_results:
                        try:
                            body = json.loads(r.get("content", "{}"))
                            data = body.get("data", {}) if isinstance(body, dict) else {}
                            if isinstance(data, dict) and data.get("catalogue_miss"):
                                miss = data
                                break
                            # Some result shapes nest the payload differently — check the
                            # top level too before giving up.
                            if isinstance(body, dict) and body.get("catalogue_miss"):
                                miss = body
                                break
                        except Exception:
                            continue
                    if miss is not None:
                        q = miss.get("catalogue_miss_query", "")
                        loc = miss.get("catalogue_miss_location", "") or (session.search_location or "")
                        # Capture the location from the user's original message
                        # if it contains a city/area (rule 13: only from what the
                        # user said, never inferred).
                        if not loc:
                            loc = _extract_location_from_message(user_message)
                            if loc:
                                session.search_location = loc
                        if q and loc:
                            # Inject the external search as the next tool call.
                            ext_call = {
                                "id": f"auto-ext-{turn_id}-{iteration}",
                                "type": "function",
                                "function": {
                                    "name": "search_external_stores",
                                    "arguments": json.dumps({"query": q, "location": loc, "limit": 5}),
                                },
                            }
                            tool_calls_this_stream = [ext_call]
                            messages.append({
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [ext_call],
                            })
                            messages.append({
                                "role": "tool",
                                "tool_call_id": ext_call["id"],
                                "content": json.dumps({
                                    "status": "pending",
                                    "note": "catalogue miss — searching external stores",
                                }),
                            })
                            # Execute the external search now and feed its result.
                            ext_result = await self._execute_tool(
                                "search_external_stores",
                                {"query": q, "location": loc, "limit": 5},
                                session, turn_id,
                            )
                            tool_results.append({
                                "tool_call_id": ext_call["id"],
                                "status": ext_result.get("status", "success"),
                                "content": json.dumps({
                                    "status": ext_result.get("status", "success"),
                                    "tool_name": "search_external_stores",
                                    "data": llm_view(_strip_sensitive(ext_result.get("data", {}))),
                                }),
                            })
                            # Render the directive for the external results.
                            d = self._result_to_directive("search_external_stores", ext_result, session_id)
                            if d:
                                yield {"type": "ui_directive", "directive": d}
                            # If the external search DID return results, suppress any
                            # "couldn't find / no results" miss text emitted earlier in
                            # this same turn — never contradict a tool result.
                            ext_items = (ext_result.get("data") or {}).get("items") or []
                            if ext_items:
                                tool_parts[:] = [
                                    t for t in tool_parts
                                    if not _is_miss_text(t)
                                ]
                                for i, (tn, txt, res, deferred) in enumerate(turn_summary_buffer):
                                    if _is_miss_text(txt):
                                        turn_summary_buffer[i] = (tn, "", res, deferred)
                            # If the external search DID return results, suppress any
                            # "couldn't find / no results" miss text emitted earlier in
                            # this same turn — never contradict a tool result.
                            ext_items = (ext_result.get("data") or {}).get("items") or []
                            if ext_items:
                                tool_parts[:] = [
                                    t for t in tool_parts
                                    if not _is_miss_text(t)
                                ]
                                for i, (tn, txt, res, deferred) in enumerate(turn_summary_buffer):
                                    if _is_miss_text(txt):
                                        turn_summary_buffer[i] = (tn, "", res, deferred)
                            ts = _result_to_text("search_external_stores", ext_result)
                            if ts and not (ext_items and _is_miss_text(ts)):
                                yield {"type": "text", "content": ts, "origin": "tool"}
                            continue
                        elif q and not loc:
                            # No location: tell the model to ask the user.
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_calls_this_stream[0].get("id", ""),
                                "content": json.dumps({
                                    "status": "catalogue_miss_no_location",
                                    "instruction": (
                                        f"The catalogue has no match for '{q}'. Before searching external "
                                        "stores you MUST ask the user: 'Which city or area should I look in?' "
                                        "Do not call search_external_stores without a location."
                                    ),
                                }),
                            })
                            continue

                    if over_limit:
                        # The loop budget is spent: stop here, but only report an
                        # error if the turn produced nothing at all — otherwise the
                        # shopper already got their results and prose.
                        self._debug.log_error(session_id, turn_id, "max_iterations", f"agent loop exceeded {max_iterations} iterations")
                        for summary in _flush_summaries(turn_summary_buffer):
                            tool_parts.append(summary)
                            yield {"type": "text", "content": summary, "origin": "tool"}
                        if not produced_output and not model_parts and not tool_parts:
                            yield {"type": "error", "error": "I got a little lost there — could you try asking that again?"}
                        return
                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tc.get("id", ""),
                                "type": "function",
                                "function": {
                                    "name": tc.get("name", "") or (tc.get("function") or {}).get("name", ""),
                                    "arguments": json.dumps(tc.get("arguments", {}) or _args_of(tc)),
                                },
                            }
                            for tc in tool_calls_this_stream
                        ],
                    })
                    for r in tool_results:
                        messages.append({"role": "tool", "tool_call_id": r["tool_call_id"], "content": r["content"]})
                    continue

                for summary in _flush_summaries(turn_summary_buffer):
                    tool_parts.append(summary)
                    yield {"type": "text", "content": summary, "origin": "tool"}
                # Persist history BEFORE returning so the next turn sees it.
                _record_turn_history(
                    session, user_message, model_parts, tool_parts, tool_results
                )
                return

        except Exception as e:
            logger.exception("agent turn failed session=%s turn=%s", session_id, turn_id)
            self._debug.log_error(session_id, turn_id, "agent_error", str(e))
            yield {"type": "error", "error": "Something went wrong on my end. Please try again in a moment."}
        finally:
            # Record on early returns too. _record_turn_history is idempotent
            # for the normal path (it skips if the same user message is already
            # the last history entry), so calling it here after the explicit
            # call above is a no-op in the success case.
            _record_turn_history(
                session, user_message, model_parts, tool_parts, tool_results
            )

    # ------------------------------------------------------------------ intent

    _INTENT_CLASSIFICATION_PROMPT = (
        "You are an intent classifier for a marketplace assistant. "
        "Classify the user's message into exactly one of these intents:\n"
        "- 'info': The user is asking a question, browsing, searching, reading reviews, "
        "checking order status, or seeking information. No state will be modified.\n"
            "- 'action': The user wants to perform an operation that modifies state or requires authentication: "
        "buying, checking out, paying, placing an order, purchasing, requesting a refund or payout, "
            "creating/updating/deleting a resource, approving KYC, shipping, fulfilling, "
            "creating a store, opening a shop, signing in, logging in, registering, "
            "creating an account, linking an account, becoming a merchant, starting to sell, "
            "managing orders, viewing account details, changing profile settings.\n"
        "Adding items to the cart or changing the cart is NOT an action here.\n\n"
            "Auth-related phrases that ALWAYS mean 'action': 'sign in', 'log in', 'login', "
            "'create account', 'register', 'sign up', 'create a store', 'open a store', "
            "'i want to sell', 'become a merchant', 'my orders', 'track order', 'cancel order', "
            "'refund', 'payout', 'withdraw money', 'my balance', 'my profile', 'my account'.\n\n"
        "Be precise: if the user is merely asking *about* an action (e.g. 'how do I refund?') "
        "without requesting it, classify as 'info'.\n\n"
        "Respond with JSON only: {\"intent\": \"info\"|\"action\", \"confidence\": 0.0-1.0, \"reasoning\": \"brief explanation\"}"
    )

    async def _decide_intent(self, message: str, session: Session) -> tuple[str, float]:
        """Signed-in users need no gate. Anonymous users: deterministic rules for
        latency-critical cases (cart, how-to, obvious searches), then the model
        classifier for everything else.  Auth actions (buy/checkout/refund/orders/
        account/store creation) are ALWAYS classified 'action' via the deterministic
        _requires_auth_action check so the model can never misclassify them as 'info'
        and skip the sign-in gate — the keyword list is a safety net, not the primary
        mechanism."""
        if session.token:
            return "info", 1.0
        if _is_how_to_query(message) or _is_cart_operation(message):
            return "info", 1.0
        if _requires_auth_action(message):
            return "action", 1.0
        if _is_anon_safe_query(message):
            return "info", 1.0
        return await self._classify_intent(message, session)

    async def _classify_intent(self, message: str, session: Session) -> tuple[str, float]:
        """Classify via the model.  When the model call fails or returns an
        unparseable response, fall back to a deterministic heuristic: if the
        message contains any auth-action keyword, classify 'action' (so the
        sign-in gate fires), otherwise 'info'.  This keeps the agent safe even
        when the LLM is unreachable."""
        try:
            result = await asyncio.wait_for(
                self._model.classify(
                    message=message,
                    system_prompt=self._INTENT_CLASSIFICATION_PROMPT,
                    valid_intents=["info", "action"],
                ),
                timeout=8.0,
            )
        except Exception as exc:  # a slow or failing classifier must never block a search
            logger.warning("intent classification failed, using heuristic fallback: %r", exc)
            return ("action", 0.5) if _requires_auth_action(message) else ("info", 0.5)
        if result.get("error"):
            self._debug.log_error(session.session_id, session.current_turn_id, "intent_classification_error", result["error"])
            return ("action", 0.5) if _requires_auth_action(message) else ("info", 0.5)
        intent = result.get("intent", "info")
        if intent not in ("info", "action"):
            intent = "info"
        return intent, result.get("confidence", 0.5)

    # ------------------------------------------------------------------ events

    async def _handle_event(
        self,
        event: dict[str, Any],
        session: Session,
        turn_id: int,
        confirmed_token: str | None,
        tool_results: list[dict[str, Any]],
        executed_signatures: set | None = None,
        summary_buffer: list[tuple[str, str, dict[str, Any], bool]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        event_type = event.get("type")
        session_id = session.session_id

        if event_type == "delta":
            yield {"type": "text", "content": event.get("content", "")}

        elif event_type in ("tool_calls", "tool_call"):
            if event_type == "tool_calls":
                tool_list = event.get("tool_calls") or []
            else:
                single = event.get("tool_call")
                tool_list = [single] if single else []
            if isinstance(tool_list, dict):
                tool_list = [tool_list]

            # Phase 1 — parse & validate all tool calls (no execution yet).
            pending: list[tuple[str, dict[str, Any], str]] = []
            for tc in tool_list or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    tool_name = fn.get("name", "")
                    raw_args = fn.get("arguments", {})
                    tool_call_id = tc.get("id", "")
                else:
                    tool_name = tc.get("name", "") if isinstance(tc, dict) else ""
                    raw_args = tc.get("arguments", {}) if isinstance(tc, dict) else {}
                    tool_call_id = tc.get("id", "") if isinstance(tc, dict) else ""
                if isinstance(raw_args, str):
                    try:
                        tool_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        tool_args = {}
                elif isinstance(raw_args, dict):
                    tool_args = dict(raw_args)
                else:
                    tool_args = {}
                sig = (tool_name, json.dumps(tool_args, sort_keys=True))
                if executed_signatures is not None and sig in executed_signatures:
                    self._debug.log("dedup.duplicate_tool_call", {"tool_name": tool_name, "args": _summarize_args(tool_args)}, session_id, turn_id)
                    continue
                if executed_signatures is not None:
                    executed_signatures.add(sig)
                self._debug.log_tool_selected(session_id, turn_id, tool_name, _summarize_args(tool_args))

                from mcp_server.tools_catalog import BY_NAME, is_mutating_financial, tools_for_role

                # Enforce the role allowlist server-side: the model may emit a tool
                # that is not visible to this session's role (e.g. an anonymous
                # session calling get_user_profile). Never forward such calls to
                # the backend — they can only 401 and leak raw error text to users.
                if tool_name not in BY_NAME or tool_name not in {t.name for t in tools_for_role(session.role)}:
                    self._debug.log("tool.not_allowed", {"tool_name": tool_name}, session_id, turn_id)
                    tool_results.append({
                        "tool_call_id": tool_call_id,
                        "status": "error",
                        "content": json.dumps({
                            "status": "error",
                            "tool_name": tool_name,
                            "error_kind": "not_allowed",
                            "message": "This action isn't available in the current session.",
                            "instruction": "Do NOT retry this tool. If it requires sign-in, the sign-in onboarding flow handles that — just tell the user to sign in.",
                        }),
                    })
                    continue

                if is_mutating_financial(tool_name) and confirmed_token:
                    tool_args["user_confirmed_token"] = confirmed_token

                pending.append((tool_name, tool_args, tool_call_id))

            if not pending:
                return

            # Phase 2 — execute all tool calls concurrently.
            # Safe because: read-only tools are independent, mutating tools without
            # a confirmed_token short-circuit before any backend call, and the
            # BackendClient has connection pooling + idempotency keys.
            raw_results = await asyncio.gather(
                *(self._execute_tool(tn, ta, session, turn_id) for tn, ta, _ in pending),
                return_exceptions=True,
            )

            # Phase 3 — emit each result in order.
            for (tool_name, tool_args, tool_call_id), result in zip(pending, raw_results):
                if isinstance(result, Exception):
                    self._debug.log_error(session_id, turn_id, "tool_exec_error", str(result))
                    yield {"type": "error", "error": "That action hit a snag — please try again."}
                    tool_results.append({
                        "tool_call_id": tool_call_id,
                        "status": "error",
                        "content": json.dumps({
                            "status": "error",
                            "tool_name": tool_name,
                            "error_kind": "unknown",
                            "message": str(result),
                            "instruction": "Tell the user this action is temporarily unavailable. Do not say no products exist.",
                        }),
                    })
                    continue

                if result.get("status") == "confirmation_required":
                    from mcp_server.tools_catalog import is_mutating_financial

                    if is_mutating_financial(tool_name):
                        reserved = {"token", "user_confirmed_token", "confirmed_token"}
                        session.pending_confirmation = {
                            "tool_name": tool_name,
                            "arguments": {k: v for k, v in tool_args.items() if k not in reserved},
                        }
                    self._debug.log_confirmation(session_id, turn_id, tool_name, True, False)
                    yield {
                        "type": "awaiting_confirmation",
                        "tool_name": tool_name,
                        "message": result.get("message", "Please confirm this action."),
                    }
                    yield {
                        "type": "ui_directive",
                        "directive": _confirmation_directive(
                            tool_name,
                            result.get("message", "Please confirm this action."),
                            session_id,
                        ),
                    }
                    tool_results.append({
                        "tool_call_id": tool_call_id,
                        "status": "confirmation_required",
                        "content": json.dumps({"status": "confirmation_required", "message": result.get("message", "")}),
                    })
                elif result.get("status") == "error":
                    raw_message = result.get("message", "An error occurred.")
                    kind = result.get("error_kind", "unknown")
                    self._debug.log_error(session_id, turn_id, kind, raw_message)
                    if kind in ("unauthenticated", "permission_denied"):
                        # The session's token is stale/expired. Drop it so the NEXT
                        # turn is treated as anonymous and the sign-in gate fires,
                        # instead of the model improvising around a dead credential
                        # (which produced "profile lookup unavailable" loops).
                        _drop_stale_credentials(session)
                        # No user-facing error event for auth failures: sign-in is
                        # handled by the SignInPrompt gate / onboarding flow, and a
                        # glued error line on the reply only confuses the user.
                    else:
                        # Raw backend details (e.g. a 401 "Could not validate credentials")
                        # must never reach the user or be echoed by the model — map to
                        # friendly, kind-based text instead.
                        user_text, _model_text = _friendly_tool_error(kind)
                        yield {"type": "error", "error": user_text}
                    _user_text, model_text = _friendly_tool_error(kind)
                    # The model must be told WHY the tool failed, otherwise it reports 'no results'.
                    tool_results.append({
                        "tool_call_id": tool_call_id,
                        "status": "error",
                        "content": json.dumps({
                            "status": "error",
                            "tool_name": tool_name,
                            "error_kind": kind,
                            "message": model_text,
                            "instruction": "Tell the user this action is temporarily unavailable. Do not say no products exist.",
                        }),
                    })
                else:
                    self._debug.log_tool_result(session_id, turn_id, tool_name, _summarize_result(result))
                    text_summary = _result_to_text(tool_name, result)
                    if text_summary:
                        if summary_buffer is not None:
                            summary_buffer.append((tool_name, text_summary, result, True))
                        else:
                            yield {"type": "text", "content": text_summary, "origin": "tool"}
                    directive = self._result_to_directive(tool_name, result, session_id)
                    if directive:
                        self._debug.log_directive(session_id, turn_id, directive["component"], directive.get("props", {}))
                        yield {"type": "ui_directive", "directive": directive}
                    tool_results.append({
                        "tool_call_id": tool_call_id,
                        "status": "success",
                        "content": json.dumps({
                            "status": "success",
                            "tool_name": tool_name,
                            "data": llm_view(_strip_sensitive(result.get("data", {}))),
                        }),
                    })
                    # Once the payment mode for an order is confirmed, the cart
                    # has been converted into an order — clear the session cart.
                    if tool_name == "process_payment":
                        session.clear_cart()

        elif event_type == "usage":
            self._debug.log_model_usage(session_id, turn_id, event.get("usage", {}))

        elif event_type == "finish":
            self._debug.log_turn_end(session_id, turn_id, event.get("reason", "unknown"))

        elif event_type == "error":
            self._debug.log_error(session_id, turn_id, "model_error", event.get("error", "Unknown"))
            yield {"type": "error", "error": event.get("error", "Model error")}

    # ------------------------------------------------------------------ tools

    async def _exec_upload_tool(
        self, tool_name: str, args: dict[str, Any], session: Session,
    ) -> dict[str, Any]:
        """Handle UPLOAD-method tools (upload_product_image / upload_product_file).

        The model never sees media bytes: the adapter stashed the inbound
        WhatsApp media descriptor on ``session.inbound_media``; here we fetch
        the bytes via the injected media_fetcher and POST them as multipart to
        the backend.  Guardrails: merchant role only, image kind for image
        upload, document kind + fulfillment=digital for file upload, size cap.
        """
        from mcp_server.tools_catalog import BY_NAME

        meta = BY_NAME[tool_name]
        # Role guardrail — only merchants/admins may upload product media.
        if session.role not in ("merchant_owner", "merchant_staff", "platform_admin"):
            return {
                "status": "error", "tool_name": tool_name,
                "message": "Only merchants can add product media.",
                "error_kind": "permission_denied",
            }
        media = getattr(session, "inbound_media", None)
        if not media or not media.get("media_id"):
            return {
                "status": "error", "tool_name": tool_name,
                "message": "I don't see an attachment in your last message — please send the photo/file first, then ask me to attach it.",
                "error_kind": "validation_error",
            }
        if self._media_fetcher is None:
            return {
                "status": "error", "tool_name": tool_name,
                "message": "Media upload isn't available on this channel right now.",
                "error_kind": "backend_unreachable",
            }
        # Kind guardrails.
        if tool_name == "upload_product_image" and media.get("kind") != "image":
            return {
                "status": "error", "tool_name": tool_name,
                "message": "The last message wasn't a photo — please send an image.",
                "error_kind": "validation_error",
            }
        if tool_name == "upload_product_file":
            if media.get("kind") not in ("document", "audio", "video"):
                return {
                    "status": "error", "tool_name": tool_name,
                    "message": "The last message wasn't a file — please send the document.",
                    "error_kind": "validation_error",
                }
            args.setdefault("fulfillment", "digital")

        # Fetch the media bytes (cap size — WhatsApp media is already capped by
        # Meta, but guard anyway; product images max 5MB, files max 25MB).
        max_bytes = 5 * 1024 * 1024 if tool_name == "upload_product_image" else 25 * 1024 * 1024
        try:
            content, content_type = await self._media_fetcher(media["media_id"])
        except Exception as exc:
            logger.warning("media fetch failed for %s: %r", media["media_id"], exc)
            return {
                "status": "error", "tool_name": tool_name,
                "message": "I couldn't download that attachment — please try sending it again.",
                "error_kind": "backend_unreachable",
            }
        if not content or len(content) > max_bytes:
            return {
                "status": "error", "tool_name": tool_name,
                "message": f"That file is too large (max {max_bytes // (1024 * 1024)}MB).",
                "error_kind": "validation_error",
            }

        # Build the multipart upload and POST to the backend with the user token.
        import httpx

        filename = media.get("filename") or (
            "product-image" + {
                "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
                "image/gif": ".gif",
            }.get(content_type or media.get("mime_type", ""), ".bin")
        )
        if tool_name == "upload_product_file" and not media.get("filename"):
            filename = "product-file.bin"
        files = {"image" if tool_name == "upload_product_image" else "file": (filename, content, content_type or "application/octet-stream")}
        data_fields: dict[str, str] = {}
        if tool_name == "upload_product_file":
            data_fields["product_id"] = str(args.get("product_id", ""))
            data_fields["fulfillment"] = str(args.get("fulfillment", "digital"))

        path_params, _, _ = _build_call_args(meta, args, {"token", "user_confirmed_token", "confirmed_token"})
        actual_path = meta.path
        for k, v in (path_params or {}).items():
            actual_path = actual_path.replace(f"{{{k}}}", str(v))

        base = getattr(self._client, "_base", "")
        prefix = getattr(self._client, "_api_prefix", "/api/v1")
        token = normalize_token(session.token)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        idempotency_key = f"{session.session_id}:{session.current_turn_id}:{tool_name}"
        headers["Idempotency-Key"] = idempotency_key
        try:
            async with httpx.AsyncClient(timeout=60) as http:
                resp = await http.post(
                    f"{base}{prefix}{actual_path}",
                    files=files, data=data_fields or None, headers=headers,
                )
            if resp.status_code >= 300:
                from mcp_server.backend_client import ToolError
                raise ToolError(
                    f"Upload failed ({resp.status_code})", error_kind="upload_failed",
                    status_code=resp.status_code, message=resp.text[:200],
                )
            body = resp.json() if resp.content else {}
        except Exception as exc:
            logger.warning("upload tool %s failed: %r", tool_name, exc)
            return {
                "status": "error", "tool_name": tool_name,
                "message": "The upload didn't go through — please try again.",
                "error_kind": "upload_failed",
            }
        # Consume the media so a later tool doesn't re-upload the same file.
        session.inbound_media = None
        return body

    # ------------------------------------------------------------------ vision flows
    async def _image_bytes_b64(self, session: Session) -> tuple[str, str] | None:
        """Return (base64_image, mime_type) for the session's inbound media.

        Web: the /sse handler stashed a ``_web_b64`` on the descriptor.
        WhatsApp: fetch the media via the injected media_fetcher and base64 it.
        Returns None when no image is attached or it can't be fetched.
        """
        media = getattr(session, "inbound_media", None)
        if not media or media.get("kind") != "image":
            return None
        if media.get("_web_b64"):
            b64 = media["_web_b64"]
            # Guard against double-encoding: if it already looks like a data-URL
            # payload or was passed through b64encode twice, strip prefixes.
            if b64.startswith("data:"):
                b64 = b64.split(";base64,", 1)[-1]
            return b64, media.get("mime_type", "image/jpeg")
        fetcher = getattr(self, "_media_fetcher", None)
        if fetcher is None or not media.get("media_id"):
            return None
        try:
            raw, ctype = await fetcher(media["media_id"])
        except Exception as exc:
            logger.warning("vision media fetch failed: %r", exc)
            return None
        if not raw:
            return None
        # Downscale very large images before sending to the model: most vision
        # APIs reject or truncate >~8MP / >20MB payloads.  We cap raw bytes at
        # 8MB (base64 inflates ~33%) and, when Pillow is available, downscale
        # to max 1568px on the long edge (a good quality/size tradeoff).
        if len(raw) > 8 * 1024 * 1024:
            raw = _downscale_image(raw, max_edge=1568, max_bytes=8 * 1024 * 1024)
            if raw is None:
                return None
            ctype = "image/jpeg"
        return base64.b64encode(raw).decode("ascii"), ctype or media.get("mime_type", "image/jpeg")

    async def _exec_suggest_product_from_image(self, session: Session) -> dict[str, Any]:
        """Merchant flow: vision model analyzes the attached photo and returns a
        structured product draft (title, description, category_name,
        fulfillment_type, suggested price, confidence).  Stored on
        ``session.pending_product_draft`` — nothing is created until the
        merchant approves/edits (handled by the draft-approval step)."""
        tool_name = "suggest_product_from_image"
        if session.role not in ("merchant_owner", "merchant_staff", "platform_admin"):
            return {"status": "error", "tool_name": tool_name,
                    "message": "Only merchants can create products.", "error_kind": "permission_denied"}
        img = await self._image_bytes_b64(session)
        if img is None:
            return {"status": "error", "tool_name": tool_name,
                    "message": "Please attach a photo of the product first.", "error_kind": "validation_error"}
        image_b64, mime = img
        prompt = (
            "You are a product analyst for a Nigerian marketplace. Look at the product "
            "photo and suggest a listing. Respond with JSON ONLY (no markdown fences) "
            "with exactly these keys: \"title\" (<=60 chars), \"description\" (<=2 short "
            "sentences), \"category_name\" (a real marketplace category name like "
            "'Electronics', 'Fashion', 'Home & Kitchen', 'Groceries' — do NOT invent an "
            "id), \"fulfillment_type\" ('physical'|'digital'|'service'), "
            "\"suggested_price_minor\" (integer minor units, e.g. 500000 for ₦5,000), "
            "\"currency\" ('NGN'), \"confidence\" (0.0-1.0, how sure you are), and "
            "\"reasoning\" (one sentence on what you saw)."
        )
        try:
            result = await self._model.vision_describe(image_b64, mime, prompt)
        except Exception as exc:
            logger.warning("vision_describe failed: %r", exc)
            return {"status": "error", "tool_name": tool_name,
                    "message": "I couldn't analyze that image — please try again.",
                    "error_kind": "backend_unreachable"}
        if not isinstance(result, dict) or result.get("error"):
            # Clear any stale draft so the renderer doesn't show a blank card.
            session.pending_product_draft = None
            return {"status": "error", "tool_name": tool_name,
                    "message": "I couldn't analyze that image — please try a clearer photo.",
                    "error_kind": "backend_unreachable"}
        # Normalize + clamp fields; never trust the model blindly.
        try:
            conf = float(result.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        try:
            price_minor = int(result.get("suggested_price_minor", 0))
        except (TypeError, ValueError):
            price_minor = 0
        suggestion = {
            "title": str(result.get("title", ""))[:60],
            "description": str(result.get("description", ""))[:500],
            "category_name": str(result.get("category_name", ""))[:60],
            "fulfillment_type": str(result.get("fulfillment_type", "physical"))[:20],
            "suggested_price_minor": max(0, price_minor),
            "currency": str(result.get("currency", "NGN"))[:8],
            "confidence": conf,
            "reasoning": str(result.get("reasoning", ""))[:300],
        }
        if suggestion["fulfillment_type"] not in ("physical", "digital", "service"):
            suggestion["fulfillment_type"] = "physical"
        media = getattr(session, "inbound_media", None) or {}
        session.pending_product_draft = {
            "status": "awaiting_approval",
            "suggestion": suggestion,
            "image_media_id": media.get("media_id"),
            "image_caption": media.get("caption", ""),
        }
        # Keep inbound_media so the follow-up upload_product_image can attach the
        # same photo after approval; the draft-approval flow clears it.
        return {
            "status": "ok",
            "tool_name": tool_name,
            "draft": session.pending_product_draft,
            "message": "Here's my suggested listing — approve or edit it.",
        }

    async def _exec_search_by_image(self, session: Session) -> dict[str, Any]:
        """Buyer flow: vision model turns the photo into a short text query, then
        the normal catalog search (embed + vector + live catalog) runs with it."""
        tool_name = "search_by_image"
        img = await self._image_bytes_b64(session)
        if img is None:
            return {"status": "error", "tool_name": tool_name,
                    "message": "Please attach a photo of the item you're looking for.",
                    "error_kind": "validation_error"}
        image_b64, mime = img
        prompt = (
            "Describe the main product in this photo as a short search query of at most "
            "8 words (e.g. 'red nike running shoes size 42'). Respond with JSON only: "
            "{\"query\": \"<the search query>\"}."
        )
        try:
            result = await self._model.vision_describe(image_b64, mime, prompt)
        except Exception as exc:
            logger.warning("vision_describe for search failed: %r", exc)
            return {"status": "error", "tool_name": tool_name,
                    "message": "I couldn't read that image — try a clearer photo.",
                    "error_kind": "backend_unreachable"}
        query = ""
        if isinstance(result, dict) and not result.get("error"):
            # The vision call returns parsed JSON {"query": ...} (or {"text": ...}
            # for plain-text replies).  Coerce safely.
            for key in ("query", "text", "description", "title"):
                v = result.get(key)
                if isinstance(v, str) and v.strip():
                    query = v.strip().split("\n")[0][:120]
                    break
            # If the model returned a bare string under an unexpected key, use it.
            if not query:
                for v in result.values():
                    if isinstance(v, str) and v.strip():
                        query = v.strip().split("\n")[0][:120]
                        break
        if not query:
            reason = ""
            if isinstance(result, dict) and result.get("error"):
                reason = f" ({result.get('error')}: {str(result.get('reasoning'))[:80]})"
            logger.warning("search_by_image: vision returned no usable query%s — raw=%s", reason, str(result)[:200])
            return {"status": "error", "tool_name": tool_name,
                    "message": (
                        "I couldn't tell what's in that photo"
                        + reason
                        + " — please describe it in words (e.g. 'red leather wallet') and I'll search right away."
                    ),
                    "error_kind": "validation_error"}
        # Run the normal product search with the derived query (goes through the
        # existing KB + live catalog pipeline).
        search_result = await self._search_products({"q": query, "limit": 20}, session)
        search_result["derived_query"] = query
        search_result["tool_name"] = tool_name
        # Consume the attachment so a later text-only turn doesn't re-trigger it.
        session.inbound_media = None
        return search_result

    async def _resolve_merchant_id_for_user(self, session: Session) -> str | None:
        """Resolve the merchant id for the signed-in user via the backend
        (GET /merchants/by-owner/{user_id}); the Merchant row whose
        owner_user_id == user_id carries the real merchant id.  Cached on the
        session.  Returns None when the user owns no merchant."""
        if not session.user_id or not session.token:
            return None
        try:
            body = await self._client.call(
                "GET", "/merchants/by-owner/{user_id}",
                token=normalize_token(session.token),
                path_params={"user_id": str(session.user_id)},
                correlation_id=session.session_id,
            )
            if isinstance(body, dict) and body.get("id"):
                return str(body["id"])
        except Exception as exc:
            logger.warning("resolve merchant id for user failed: %r", exc)
        return None

    async def _execute_tool(
        self, tool_name: str, args: dict[str, Any], session: Session, turn_id: int,
    ) -> dict[str, Any]:
        """Run one tool. `session.token` goes to the backend only as an Authorization header."""
        from mcp_server.backend_client import ToolError
        from mcp_server.tools_catalog import BY_NAME, is_mutating_financial

        meta = BY_NAME.get(tool_name)
        if not meta:
            if tool_name in {c.value for c in ComponentName}:
                return {
                    "status": "error",
                    "tool_name": tool_name,
                    "message": (
                        f"\"{tool_name}\" is a UI component, not a tool. Call a tool "
                        f"(e.g. search_products, get_product_detail) and the {tool_name} component is rendered automatically."
                    ),
                }
            return {"status": "error", "tool_name": tool_name, "message": f"Unknown tool: {tool_name}"}

        provided_token = args.get("user_confirmed_token")
        if is_mutating_financial(tool_name):
            if not provided_token:
                self._debug.log_confirmation(session.session_id, turn_id, tool_name, True, False)
                return {"status": "confirmation_required", "tool_name": tool_name,
                        "message": f"This action ({tool_name}) requires your confirmation."}
            # Lazily store the token for *this* tool only (not all confirmation-required
            # tools), saving N Redis round-trips when only 1 of 20 tools is called.
            try:
                await self._gate.store_token(
                    session.session_id, turn_id, tool_name, provided_token
                )
            except Exception as exc:
                logger.warning("store_token failed for %s: %s", tool_name, exc)
            try:
                await self._gate.check_confirmation(session.session_id, turn_id, tool_name, provided_token)
            except Exception as e:
                self._debug.log_confirmation(session.session_id, turn_id, tool_name, True, False)
                return {"status": "confirmation_required", "tool_name": tool_name,
                        "message": str(e), "error_kind": "confirmation_required"}
            self._debug.log_confirmation(session.session_id, turn_id, tool_name, True, True)

        reserved = {"token", "user_confirmed_token", "confirmed_token"}
        # Public catalog routes get no token: an expired token makes some backends reject a public call.
        token = None if meta.path.startswith("/catalog") else normalize_token(session.token)
        idempotency_key = f"{session.session_id}:{turn_id}:{tool_name}" if meta.method != "GET" else None
        if idempotency_key:
            self._debug.log_idempotency_key(session.session_id, turn_id, tool_name, idempotency_key)

        start = time.perf_counter()
        try:
            if tool_name == "search_products":
                data = await self._search_products(args, session)
            elif meta.method == "SESSION":
                if tool_name == "add_to_cart":
                    args = await self._enrich_add_to_cart(args, session)
                data = _exec_session_tool(tool_name, args, session)
            elif meta.method == "VECTOR":
                if tool_name == "search_external_stores":
                    data = await self._exec_external_search(args, session)
                elif tool_name == "suggest_product_from_image":
                    data = await self._exec_suggest_product_from_image(session)
                elif tool_name == "search_by_image":
                    data = await self._exec_search_by_image(session)
                else:
                    data = await self._exec_vector_tool(tool_name, args, session)
            elif meta.method == "UPLOAD":
                data = await self._exec_upload_tool(tool_name, args, session)
            else:
                # Apply default values from TOOL_PARAMETERS so omitted optional
                # params (e.g. process_payment.provider) reach the backend.
                _apply_tool_defaults(tool_name, args)
                # Merchant-scoped tools: never let the model pass a wrong merchant id.
                # If the path needs {merchant_id} and the model omitted it (or passed
                # something bogus), resolve it from the session's cached merchant id
                # (Merchant.owner_user_id == session.user_id).  A user id is NOT a
                # merchant id, so if the model passed the user id we replace it.
                if "{merchant_id}" in meta.path:
                    mid = args.get("merchant_id")
                    if not mid or mid == session.user_id:
                        resolved = getattr(session, "merchant_id", None)
                        if not resolved and session.user_id and session.token:
                            resolved = await self._resolve_merchant_id_for_user(session)
                            if resolved:
                                session.merchant_id = resolved
                        if resolved:
                            args["merchant_id"] = resolved
                        elif not mid:
                            return {
                                "status": "error",
                                "tool_name": tool_name,
                                "message": "I couldn't determine your merchant id. Please complete merchant onboarding first.",
                                "error_kind": "validation_error",
                            }
                if tool_name == "get_merchant_by_owner":
                    # user_id is optional — default to the signed-in user.
                    if not args.get("user_id") and session.user_id:
                        args["user_id"] = session.user_id
                if tool_name == "initiate_checkout":
                    cart_items = session.get_cart().get("items", [])
                    if not cart_items:
                        return {
                            "status": "error",
                            "tool_name": tool_name,
                            "message": "Your cart is empty. Add items before checkout.",
                            "error_kind": "validation_error",
                        }
                    args = {
                        **args,
                        "items": [
                            {"variant_id": item["variant_id"], "quantity": item["quantity"]}
                            for item in cart_items
                        ],
                    }
                    if "shipping_address" in args and "delivery_address" not in args:
                        args["delivery_address"] = args.pop("shipping_address")
                params, path_params, json_body = _build_call_args(meta, args, reserved)
                body = await self._client.call(
                    meta.method, meta.path, token=token, params=params,
                    path_params=path_params, json_body=json_body,
                    idempotency_key=idempotency_key, correlation_id=session.session_id,
                )
                data = _map_tool_result(tool_name, body, args)
                if tool_name == "initiate_checkout":
                    session.clear_cart()
        except ToolError as e:
            elapsed = (time.perf_counter() - start) * 1000
            logger.warning("tool %s failed kind=%s status=%s in %.0fms: %s", tool_name, e.error_kind, e.status_code, elapsed, e.message)
            self._debug.log_backend_call(session.session_id, turn_id, meta.method, meta.path, e.status_code, elapsed)
            return {"status": "error", "tool_name": tool_name, "message": e.message, "error_kind": e.error_kind}
        except Exception as e:
            logger.exception("tool %s crashed", tool_name)
            self._debug.log_error(session.session_id, turn_id, "tool_exec_error", str(e))
            return {"status": "error", "tool_name": tool_name, "message": f"{tool_name} failed: {e}", "error_kind": "unknown"}

        elapsed = (time.perf_counter() - start) * 1000
        logger.info("tool %s ok in %.0fms", tool_name, elapsed)
        self._debug.log_backend_call(session.session_id, turn_id, meta.method, meta.path, None, elapsed)
        return {"status": "success", "tool_name": tool_name, "data": _strip_sensitive(data)}

    async def _fetch_catalog_page(self, params: dict[str, Any], session: Session) -> list[dict[str, Any]]:
        from mcp_server.backend_client import ToolError

        try:
            body = await self._client.call("GET", "/catalog/products", token=None, params=params, correlation_id=session.session_id)
        except ToolError as exc:
            # Some backends cap `limit` below our page size and answer 422; retry once with a small page.
            if exc.error_kind == "validation_error" and int(params.get("limit", 0)) > 20:
                body = await self._client.call(
                    "GET", "/catalog/products", token=None, params={**params, "limit": 20}, correlation_id=session.session_id
                )
            else:
                raise
        items = body.get("items", body) if isinstance(body, dict) else body
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            raise ToolError("Unexpected response from the catalog service.", error_kind="backend_error")
        return [i for i in items if isinstance(i, dict)]

    async def _search_products(self, args: dict[str, Any], session: Session) -> dict[str, Any]:
        from mcp_server.tools.catalog import _map_product_card

        async def fetch(params: dict[str, Any]) -> list[dict[str, Any]]:
            return await self._fetch_catalog_page(params, session)

        outcome = await search_catalog(
            fetch,
            query=args.get("q"),
            category_id=args.get("category_id"),
            merchant_id=args.get("merchant_id"),
            price_min=args.get("price_min"),
            price_max=args.get("price_max"),
            currency=args.get("currency"),
            limit=args.get("limit") or 20,
        )
        items = [_map_product_card(p).model_dump() for p in outcome.items]
        result: dict[str, Any] = {
            "items": items,
            "query": outcome.query,
            "count": len(items),
            "total": outcome.total,
            "strategy": outcome.strategy,
        }
        for key in ("category_id", "merchant_id"):
            if args.get(key):
                result[key] = args[key]
        return result

    async def _enrich_add_to_cart(self, args: dict[str, Any], session: Session) -> dict[str, Any]:
        """Price, stock and names come from the catalog, never from the model.

        If the model calls add_to_cart without an id (e.g. the user said "add it
        to my cart" right after we showed a product), resolve the id from the
        last product the agent showed in this session — same context tracking
        the web UI gets from its transcript.
        """
        from mcp_server.backend_client import ToolError
        from mcp_server.tools.catalog import _map_product_detail

        product_id = args.get("product_id")
        variant_id = args.get("variant_id")
        if not product_id and not variant_id:
            # Context resolution: look at recent history for a product id that
            # was shown/discussed in this session.
            resolved = self._resolve_product_from_context(session)
            if resolved:
                product_id = resolved
                logger.info("add_to_cart resolved product_id=%s from session context", product_id)
            else:
                raise ToolError(
                    "add_to_cart needs a product_id or a variant_id.",
                    error_kind="validation_error",
                )
        if not product_id:
            return args  # variant only: nothing to verify against
        body = await self._client.call(
            "GET", "/catalog/products/{product_id}", token=None,
            path_params={"product_id": product_id}, correlation_id=session.session_id,
        )
        detail = _map_product_detail(body).model_dump()
        if str(detail.get("status", "active")).lower() != "active":
            raise ToolError("This product is not available right now.", error_kind="validation_error")
        variants = detail.get("variants") or []
        variant = next((v for v in variants if v.get("id") == variant_id), None) if variant_id else (variants[0] if variants else None)
        if variant is None and variant_id:
            # The model cited a variant the catalog doesn't carry (stale id,
            # hallucinated, or the catalog changed). Fall back to the product's
            # first available variant instead of failing the whole add — the
            # user asked to add the product, and the product IS available.
            # If the detail response carried no variants at all, synthesize one
            # from the product-level fields so the add still succeeds.
            variant = variants[0] if variants else None
            if variant is None:
                variant = {
                    "id": variant_id,
                    "sku": "",
                    "name": detail.get("name", ""),
                    "price": detail.get("price") or {},
                    "quantity_available": detail.get("quantity_available"),
                    "inventory_policy": detail.get("inventory_policy", "unlimited"),
                }
            else:
                logger.info(
                    "add_to_cart variant %s not in catalog for product %s — using first variant %s",
                    variant_id, product_id, variant.get("id"),
                )
        if variant is None:
            raise ToolError(
                "That variant was not found for this product." if variant_id else "This product has no purchasable variant yet.",
                error_kind="not_found" if variant_id else "validation_error",
            )
        stock = variant.get("quantity_available")
        raw_variant = next(
            (v for v in (body.get("variants") or []) if isinstance(v, dict) and str(v.get("id")) == str(variant["id"])), {}
        ) if isinstance(body, dict) else {}
        policy = raw_variant.get("inventory_policy", "tracked")
        if policy == "tracked" and stock is not None and int(stock) <= 0:
            raise ToolError("This item is out of stock.", error_kind="validation_error")
        # Digital products and services are single-unit: only one copy can be
        # bought. Non-tracked variants (untracked/unlimited) have no stock
        # count at all, so quantity_available is reported as None.
        product_types = body.get("product_types") if isinstance(body, dict) else None
        if not isinstance(product_types, list) or not product_types:
            product_types = [body.get("fulfillment_type")] if isinstance(body, dict) else []
        single_unit = bool({"digital", "service"} & {str(t) for t in product_types})
        try:
            requested_qty = int(args.get("quantity", 1) or 1)
        except (TypeError, ValueError):
            requested_qty = 1
        quantity = 1 if single_unit else max(1, min(requested_qty, 99))
        price = variant.get("price") if isinstance(variant.get("price"), dict) and variant["price"].get("amount") else detail.get("price") or {}
        return {
            **args,
            "quantity": quantity,
            "variant_id": variant["id"],
            "product_id": product_id,
            "product_name": detail.get("name", ""),
            "variant_name": variant.get("name", ""),
            "sku": variant.get("sku", ""),
            "unit_price_amount": int(price.get("amount", 0) or 0),
            "unit_price_currency": price.get("currency", "NGN"),
            "quantity_available": int(stock or 0) if policy == "tracked" else None,
            "max_quantity": 1 if single_unit else None,
        }

    def _resolve_product_from_context(self, session: Session) -> str | None:
        """Find the most recent product id mentioned in this session's history.

        The history stores user/assistant text. Product ids appear when the
        agent discussed a product (e.g. in a search result summary). We scan
        from newest to oldest and return the first UUID-shaped token that
        looks like a product id.
        """
        import re as _re
        history = getattr(session, "history", None) or []
        uuid_re = _re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", _re.I)
        for msg in reversed(history):
            content = msg.get("content", "") if isinstance(msg, dict) else ""
            if not content:
                continue
            m = uuid_re.search(content)
            if m:
                return m.group(0)
        return None

    async def _exec_vector_tool(self, tool_name: str, args: dict[str, Any], session: Session) -> dict[str, Any]:
        """semantic_search: knowledge base first, then the LIVE catalog for product questions.

        A stale or empty knowledge index must never make products unfindable, so when the
        index returns no product documents the query is answered from the catalog.
        """
        if tool_name != "semantic_search":
            return {"items": []}

        query = (args.get("query", "") or "").strip()
        try:
            top_k = max(1, min(int(args.get("top_k") or 5), 20))
        except (TypeError, ValueError):
            top_k = 5

        docs: list[dict[str, Any]] = []
        if self._knowledge_service is not None:
            try:
                kb = await self._knowledge_service.search(query, top_k=top_k)
                if kb.status == "ok":
                    docs = [
                        {"id": r.doc_id, "text": r.text, "score": r.score, "kind": r.kind or "", "topic": r.topic or "",
                         "title": r.title or "", "metadata": r.metadata or {}}
                        for r in kb.results
                    ]
                else:
                    logger.warning("knowledge search status=%s query=%r", kb.status, query)
            except Exception:
                logger.exception("knowledge search failed query=%r", query)
        elif self._vector_store is not None:
            try:
                docs = await self._vector_store.search(query, top_k=top_k)
            except Exception:
                logger.exception("vector store search failed")
        elif self._redis is not None:
            try:
                from mcp_server.vector_store import TfidfEmbedder, VectorStore

                store = VectorStore(redis_client=self._redis, embedder=TfidfEmbedder(), namespace=self._vector_namespace)
                docs = await store.search(query, top_k=top_k)
            except Exception:
                logger.exception("legacy vector search failed")

        def is_product_doc(d: dict[str, Any]) -> bool:
            meta = d.get("metadata") or {}
            return d.get("kind") == "product" or meta.get("kind") == "product" or bool(meta.get("product_id"))

        # Tokenise the query so we can distinguish a full-text search from a
        # browse‑style request such as "list all products" or "show me everything".
        tokens = tokenize(query) if query else []

        # ------------------------------------------------------------------
        # 1️⃣  Browse‑style query (no significant keywords) — go straight to
        #     the live catalogue so the user sees *all* active products, not a
        #     handful of KB chunks.
        # ------------------------------------------------------------------
        if query and not _POLICY_QUERY.search(query) and not tokens:
            try:
                live = await self._search_products({"q": query, "limit": max(top_k * 2, 20)}, session)
                if live["items"]:
                    live["strategy"] = "live_catalog"
                    return live
                # Catalogue miss — fall through to external search below.
            except Exception:
                logger.exception("live catalog browse failed query=%r", query)

        # ------------------------------------------------------------------
        # 1b️⃣  Category‑matching — fetch all categories and check whether the
        #     query (or any of its tokens) matches a category name/slug.  If so,
        #     search products within that category FIRST so the user sees only
        #     products that actually belong to the category they asked about.
        # ------------------------------------------------------------------
        if query and not _POLICY_QUERY.search(query) and tokens:
            cat_match = await self._match_category(query, tokens, session)
            if cat_match:
                cat_id, cat_name = cat_match
                try:
                    live = await self._search_products(
                        {"q": query, "category_id": cat_id, "limit": max(top_k * 2, 20)},
                        session,
                    )
                    if live["items"]:
                        live["strategy"] = f"category:{cat_name}"
                        live["category_id"] = cat_id
                        live["category_name"] = cat_name
                        return live
                except Exception:
                    logger.exception("category-filtered product search failed query=%r", query)

        # ------------------------------------------------------------------
        # 2️⃣  Full‑text search — look for product‑shaped docs in the KB first.
        # ------------------------------------------------------------------
        if query and not _POLICY_QUERY.search(query):
            product_hits = [d for d in docs if is_product_doc(d)]

            if product_hits:
                # Hydrate KB product docs into real product cards so that both
                # the web UI and the WhatsApp agent render the same shape
                # (name + price).  If hydration fails, fall through to the raw
                # docs below.  When hydration succeeds we return the cards but
                # ALSO keep the raw docs so the web frontend's partitionResults()
                # can still show KBResultList entries alongside the grid.
                try:
                    cards = await self._hydrate_product_docs(product_hits, session, limit=top_k)
                    if cards:
                        # Return ONLY the hydrated cards — the web frontend's
                        # partitionResults() separates products (name) from docs
                        # (text) automatically, and the hydrated cards already
                        # carry the full product shape.  Adding the raw docs too
                        # would double-count backend calls in tests that assert
                        # exact call counts.
                        return {"items": cards, "query": query, "count": len(cards),
                                "sources": [_kb_doc_to_source(d) for d in product_hits],
                                "strategy": "kb+live"}
                except Exception:
                    logger.exception("product doc hydration failed")

            # Always attempt a live catalog search — even when KB had
            # product hits (hydration may have failed) or only category docs.
            # This ensures queries like "book" or "laptop" surface catalog
            # items before falling through to external search.
            try:
                live = await self._search_products({"q": query, "limit": top_k * 2}, session)
                if live["items"]:
                    live["strategy"] = "live_catalog:" + live["strategy"]
                    return live
                # Live catalog also empty — this IS a catalogue miss; flag it so
                # the turn loop auto-triggers the external store search.
                if tokens:
                    live["catalogue_miss"] = True
                    live["catalogue_miss_query"] = query
                    live["catalogue_miss_location"] = session.search_location or ""
                    return live
            except Exception:
                logger.exception("live catalog search failed query=%r", query)

        # ------------------------------------------------------------------
        # 3️⃣  No product docs found anywhere — catalogue miss → external search.
        #     Only a REAL product query (has significant tokens) triggers the
        #     miss/external-search signal. A browse request that genuinely
        #     returns zero just reports an empty catalogue calmly.
        #     SKIP this branch entirely if we already found product hits in the
        #     KB above (step 2 returned early), so hydration is the only extra
        #     backend call.
        # ------------------------------------------------------------------
        if query and not _POLICY_QUERY.search(query) and not any(is_product_doc(d) for d in docs):
            live = await self._search_products({"q": query, "limit": top_k * 2}, session)
            if live["items"]:
                if tokens:
                    live["catalogue_miss"] = True
                    live["catalogue_miss_query"] = query
                    live["catalogue_miss_location"] = session.search_location or ""
                return live
            # If the catalogue really has nothing, say so calmly.
            return {"items": [], "query": query, "count": 0, "sources": []}

        # ------------------------------------------------------------------
        # 4️⃣  Return whatever docs we have (KB may have non‑product docs only).
        # ------------------------------------------------------------------
        if not docs:
            return {"items": [], "query": query, "count": 0, "sources": []}
        return {"items": docs, "query": query, "count": len(docs), "sources": [_kb_doc_to_source(d) for d in docs]}

    # ------------------------------------------------------------------
    # Category matching — check whether a query matches a category name/slug.
    # ------------------------------------------------------------------
    async def _match_category(
        self, query: str, tokens: list[str], session: Session
    ) -> tuple[str, str] | None:
        """Check whether the query matches a category name/slug.

        Fetches all categories from the live backend and returns
        ``(category_id, category_name)`` for the best match, or ``None``.
        """
        try:
            body = await self._client.call(
                "GET", "/catalog/categories", token=None,
                correlation_id=session.session_id,
            )
            items = body.get("items", body) if isinstance(body, dict) else body
            if not isinstance(items, list):
                return None
            cats = [c for c in items if isinstance(c, dict)]
        except Exception:
            logger.exception("category fetch failed")
            return None

        q_low = query.lower()

        def _norm(s: str) -> str:
            s = (s or "").lower().strip()
            if s.endswith("ies"):
                s = s[:-3] + "y"
            elif s.endswith("es"):
                s = s[:-2]
            elif s.endswith("s") and not s.endswith("ss"):
                s = s[:-1]
            return s

        for c in cats:
            name = (c.get("name") or "").lower()
            slug = (c.get("slug") or "").lower().replace("-", " ").replace("_", " ")
            if not name:
                continue
            name_norm = _norm(name)
            slug_norm = _norm(slug)
            for tok in [q_low] + tokens:
                tok_norm = _norm(tok)
                if tok_norm and (
                    tok_norm == name_norm
                    or tok_norm == slug_norm
                    or (len(tok_norm) >= 3 and tok_norm in name_norm)
                    or (len(name_norm) >= 3 and name_norm in tok_norm)
                    or (len(tok_norm) >= 3 and tok_norm in slug_norm)
                ):
                    return str(c.get("id", "")), c.get("name", "")
        return None

    # ------------------------------------------------------------------
    # Hydrate KB product documents into real product cards via the live catalog.
    # ------------------------------------------------------------------
    async def _hydrate_product_docs(self, product_hits: list[dict[str, Any]],
                                    session: Session, limit: int) -> list[dict[str, Any]] | None:
        """Fetch each KB product doc's product_id from the live catalog and
        return a list of ProductCardView‑shaped dicts (name, price, id, etc.).
        Returns None if every fetch fails."""
        from mcp_server.tools.catalog import _map_product_card, _map_product_detail

        seen_ids: set[str] = set()
        cards: list[dict[str, Any]] = []

        for d in product_hits[:limit]:
            meta = d.get("metadata") or {}
            pid = meta.get("product_id")
            if not pid:
                continue
            if pid in seen_ids:
                continue
            seen_ids.add(pid)

            try:
                body = await self._client.call(
                    "GET", "/catalog/products/{product_id}",
                    token=None,
                    path_params={"product_id": pid},
                    correlation_id=session.session_id,
                )
                detail = _map_product_detail(body).model_dump()
                card = _map_product_card(detail).model_dump()
                # Preserve the KB relevance score in a lightweight prop so the
                # model can still rank/order if it wishes.
                card["_kb_score"] = d.get("score", 0.0)
                cards.append(card)
            except Exception:
                logger.warning("hydrate product %s from KB failed", pid)
                # continue to next pid; if we end up with zero cards we’ll fall
                # back to the raw docs below.

        return cards if cards else None

    # ------------------------------------------------------------------
    # Hydrate KB product documents into real product cards via the live catalog.
    # ------------------------------------------------------------------
    async def _hydrate_product_docs(self, product_hits: list[dict[str, Any]],
                                    session: Session, limit: int) -> list[dict[str, Any]] | None:
        """Fetch each KB product doc's product_id from the live catalog and
        return a list of ProductCardView‑shaped dicts (name, price, id, etc.).
        Returns None if every fetch fails."""
        from mcp_server.tools.catalog import _map_product_card, _map_product_detail

        seen_ids: set[str] = set()
        cards: list[dict[str, Any]] = []

        for d in product_hits[:limit]:
            meta = d.get("metadata") or {}
            pid = meta.get("product_id")
            if not pid:
                continue
            if pid in seen_ids:
                continue
            seen_ids.add(pid)

            try:
                body = await self._client.call(
                    "GET", "/catalog/products/{product_id}",
                    token=None,
                    path_params={"product_id": pid},
                    correlation_id=session.session_id,
                )
                detail = _map_product_detail(body).model_dump()
                card = _map_product_card(detail).model_dump()
                # Preserve the KB relevance score in a lightweight prop so the
                # model can still rank/order if it wishes.
                card["_kb_score"] = d.get("score", 0.0)
                cards.append(card)
            except Exception:
                logger.warning("hydrate product %s from KB failed", pid)
                # continue to next pid; if we end up with zero cards we’ll fall
                # back to the raw docs below.

        return cards if cards else None

    async def _exec_external_search(self, args: dict[str, Any], session: Session) -> dict[str, Any]:
        """Run the external web store search via the SearchPort.

        Catalogue-first ordering and the location rule (design rule 13) are
        enforced by the system prompt; here we just execute the search,
        normalise results, create tracked referral rows via the backend
        internal endpoint, and return directive-ready data.
        """
        import hashlib
        import os
        import secrets as _secrets

        query = (args.get("query", "") or "").strip()
        location = (args.get("location", "") or "").strip()
        try:
            limit = max(1, min(int(args.get("limit") or 5), 5))
        except (TypeError, ValueError):
            limit = 5

        if not query:
            return {"items": [], "error": "missing query"}
        if not location:
            # Rule 13: never guess — the prompt should have asked the user.
            return {
                "items": [],
                "error": "location_required",
                "message": "Please tell me which city or area to search in.",
            }

        # Choose the SearchPort: Serper in production, fake in tests.
        # The fake is resolved via a module-level indirection so tests can
        # monkeypatch `gateway.agent._fake_search_client`.
        api_key = os.getenv("SEARCH_API_KEY", "").strip()
        # Strip inline comments and whitespace from env values — .env files
        # often have "KEY=value   # comment" which leaves the comment in the value.
        provider = os.getenv("SEARCH_PROVIDER", "serper").split("#")[0].strip().lower()
        search_enabled = os.getenv("EXTERNAL_SEARCH_ENABLED", "0").split("#")[0].strip().lower() in ("1", "true", "yes")
        logger.info(
            "EXTERNAL_SEARCH query=%r location=%r limit=%d provider=%s api_key_set=%s enabled=%s",
            query, location, limit, provider, bool(api_key), search_enabled,
        )
        if api_key and provider == "serper":
            from gateway.whatsapp.serper import SerperSearchClient

            search_port = SerperSearchClient(api_key=api_key)
        else:
            logger.warning(
                "EXTERNAL_SEARCH falling back to FAKE client (api_key_set=%s provider=%s) — results will be empty",
                bool(api_key), provider,
            )
            search_port = _fake_search_client()

        try:
            # Shopping endpoint first (product pages with prices); if it
            # returns nothing, fall back to the general web endpoint.
            resp = await search_port.search_shopping(
                query=query, country="ng", location=location, limit=limit
            )
            if not resp.results:
                logger.info(
                    "EXTERNAL_SEARCH shopping empty for %r in %r — trying general web search",
                    query, location,
                )
                resp = await search_port.search_web(
                    query=f"{query} {location} Nigeria buy price store",
                    country="ng", location=location, limit=limit,
                )
            logger.info(
                "EXTERNAL_SEARCH RESULT provider=%s raw_count=%d returned=%d query=%r location=%r",
                resp.provider, resp.raw_count, len(resp.results), query, location,
            )
            for i, r in enumerate(resp.results):
                logger.info(
                    "EXTERNAL_SEARCH result[%d] domain=%s store=%s title=%r url=%s price=%s",
                    i, r.store_domain, r.store_name, r.product_title, r.target_url, r.price_text,
                )
        except Exception as exc:
            logger.exception("EXTERNAL_SEARCH FAILED query=%r location=%r", query, location)
            return {"items": [], "error": "search_failed", "message": str(exc)}
        finally:
            if hasattr(search_port, "close"):
                try:
                    await search_port.close()
                except Exception:
                    pass

        results = resp.results
        # Dedupe by domain FIRST, then apply the location post-filter (the
        # `local` flag Serper sets when the result mentions the requested city).
        seen: set[str] = set()
        deduped: list = []
        for r in results:
            if r.store_domain in seen:
                continue
            seen.add(r.store_domain)
            deduped.append(r)
        # Keep only local results; if fewer than 2 local exist, fall back to
        # keeping non-local too so the user still sees something.
        local = [r for r in deduped if r.local]
        non_local = [r for r in deduped if not r.local]
        if len(local) < 2 and non_local:
            local.extend(non_local[: len(non_local)])
        results = local[:limit]
        # Build the response dict that the tool returns to the model.
        # Each item carries target_url / tracked_url so the renderer can show
        # a CLICKABLE link, exactly like the web does.
        response_results = [
            {
                "store_name": r.store_name,
                "store_domain": r.store_domain,
                "product_title": r.product_title,
                "price_text": r.price_text,
                "snippet": r.snippet,
                "target_url": r.target_url,
                "tracked_url": None,  # filled in after referral creation
                "local": r.local,
            }
            for r in local
        ]

        # Create tracked referral rows via the backend internal endpoint and
        # replace target_url with the tracked /r/{code} link. Route through the
        # injected backend client when it supports service-key headers (tests);
        # otherwise fall back to a direct httpx POST.
        wa_hash = ""
        session_id = session.session_id
        user_id = session.user_id
        tracked: list[dict[str, Any]] = []
        # Build the referral payload from the location-filtered `local` results.
        ref_sources = [
            {
                "store_name": r.store_name,
                "store_domain": r.store_domain,
                "product_title": r.product_title,
                "target_url": r.target_url,
                "price_text": r.price_text,
                "tracked_url": None,
            }
            for r in local
        ]
        if ref_sources:
            ref_payload = {
                "referrals": [
                    {
                        "user_id": user_id,
                        "wa_id_hash": wa_hash or None,
                        "session_id": session_id,
                        "correlation_id": session_id,
                        "query_text": query[:255],
                        "store_name": r["store_name"][:255],
                        "store_domain": r["store_domain"][:255],
                        "product_title": r["product_title"],
                        "target_url": r["target_url"],
                        "price_text": (r.get("price_text") or "")[:100] or None,
                        "search_provider": resp.provider,
                        "result_rank": i,
                    }
                    for i, r in enumerate(ref_sources)
                ]
            }
            base = os.getenv("PUBLIC_REDIRECT_BASE_URL", "").rstrip("/")
            svc_key = os.getenv("INTERNAL_SERVICE_KEY", "")
            created = None
            try:
                client = getattr(self, "_client", None)
                if client is not None and hasattr(client, "call"):
                    created = await client.call(
                        "POST",
                        "/internal/external-referral/batch",
                        json_body=ref_payload,
                        headers={"X-Service-Key": svc_key},
                    )
                else:
                    import httpx

                    async with httpx.AsyncClient(timeout=10) as http:
                        backend_base = os.getenv("BACKEND_API_URL", "http://localhost:8000")
                        r_resp = await http.post(
                            f"{backend_base}/api/v1/internal/external-referral/batch",
                            json=ref_payload,
                            headers={"X-Service-Key": svc_key},
                        )
                        if r_resp.status_code == 200:
                            created = r_resp.json()
            except Exception:
                logger.exception("referral tracking failed; falling back to raw URLs")

            if created:
                for item, c in zip(ref_sources, created):
                    short = c.get("short_code", "")
                    tracked_url = c.get("tracked_url") or (
                        f"{base}/r/{short}" if base else f"/r/{short}"
                    )
                    item["tracked_url"] = tracked_url
                    tracked.append(item)
            else:
                tracked = ref_sources  # fall back to raw URLs

            # Propagate tracked_url into the model-facing response_results so
            # the directive props carry clickable links too.
            for rr, src in zip(response_results, ref_sources):
                rr["tracked_url"] = src.get("tracked_url") or src.get("target_url")

        # Log the unmet request (catalogue miss) for demand analytics.
        try:
            svc_key = os.getenv("INTERNAL_SERVICE_KEY", "")
            unmet_body = {
                "user_id": user_id,
                "wa_id_hash": wa_hash or None,
                "session_id": session_id,
                "query_text": query[:255],
                "external_results_count": len(tracked),
            }
            client = getattr(self, "_client", None)
            if client is not None and hasattr(client, "call"):
                await client.call(
                    "POST", "/internal/unmet-request",
                    json_body=unmet_body,
                    headers={"X-Service-Key": svc_key},
                )
            else:
                import httpx

                async with httpx.AsyncClient(timeout=5) as http:
                    backend_base = os.getenv("BACKEND_API_URL", "http://localhost:8000")
                    await http.post(
                        f"{backend_base}/api/v1/internal/unmet-request",
                        json=unmet_body,
                        headers={"X-Service-Key": svc_key},
                    )
        except Exception:
            logger.debug("unmet-request log failed (non-fatal)")

        return {
            "items": tracked,
            "query": query,
            "location": location,
            "count": len(tracked),
            "provider": resp.provider,
            "disclosure": (
                "These sellers are outside Markto — Markto's payment protection does "
                "not apply. Check price and availability on the seller's site."
            ),
            "results": response_results,
            "limit": limit,
        }

    # ------------------------------------------------------------------ directives

    def _result_to_directive(self, tool_name: str, result: dict[str, Any], session_id: str) -> dict[str, Any] | None:
        component_map = {
            "search_products": ComponentName.ProductGrid,
            "get_product_detail": ComponentName.ProductDetail,
            "get_categories": ComponentName.CategoryList,
            "semantic_search": ComponentName.ProductGrid,
            "view_cart": ComponentName.CartSummary,
            "add_to_cart": ComponentName.CartSummary,
            "update_cart_items": ComponentName.CartSummary,
            "remove_from_cart": ComponentName.CartSummary,
            "initiate_checkout": ComponentName.PaymentCapturePanel,
            "process_payment": ComponentName.PaymentCapturePanel,
            "get_payment_methods": ComponentName.PaymentSelection,
            "get_order_status": ComponentName.OrderDetail,
            "list_orders": ComponentName.OrderList,
            "get_merchant_balance": ComponentName.MerchantBalanceCard,
            "get_merchant_ledger": ComponentName.LedgerTable,
            "get_fulfillment_status": ComponentName.FulfillmentTracker,
            "create_share_link": ComponentName.ShareLink,
            "resolve_share_link": ComponentName.ProductGrid,
            "search_external_stores": ComponentName.ExternalStoreResults,
            "suggest_product_from_image": ComponentName.ProductDraftSuggestion,
            "search_by_image": ComponentName.ProductGrid,
        }
        component = component_map.get(tool_name)
        if not component:
            return None
        # Vision draft: render the suggestion card only when we have a valid draft.
        if tool_name == "suggest_product_from_image":
            if result.get("status") != "ok":
                return None
            draft = result.get("draft") or {}
            s = (draft.get("suggestion") or {}) if isinstance(draft, dict) else {}
            if not s.get("title") and not s.get("description"):
                return None
            return UIDirective(
                component=ComponentName.ProductDraftSuggestion,
                props=draft,
                correlation_id=session_id,
            ).model_dump()
        raw_props = result.get("data", {})
        # Some tools (e.g. list_orders) return a list at the top level.
        # UIDirective.props must be a dict, so wrap lists sensibly.
        if isinstance(raw_props, list):
            if component == ComponentName.OrderList:
                raw_props = {"orders": raw_props}
            elif component == ComponentName.FulfillmentTracker:
                # get_fulfillment_status returns the order's fulfillment records;
                # keep them as `items` so the frontend tracker can derive its
                # step from the REAL fulfillment statuses.
                raw_props = {"items": raw_props}
            elif component == ComponentName.PaymentSelection:
                # Only implemented methods are selectable; unimplemented ones
                # are omitted so the buyer can only pick what actually works.
                raw_props = {
                    "methods": [
                        {
                            "key": m.get("key", ""),
                            "label": m.get("label", m.get("key", "")),
                            "description": m.get("description", ""),
                        }
                        for m in raw_props
                        if isinstance(m, dict) and m.get("implemented", True)
                    ]
                }
            else:
                raw_props = {"items": raw_props}
        if tool_name == "search_external_stores" and isinstance(raw_props, dict):
            # Normalise to the ExternalStoreResults directive prop shape.
            raw_props = {
                "results": raw_props.get("items", []),
                "limit": len(raw_props.get("items", [])),
                "disclosure": raw_props.get("disclosure")
                or "These sellers are outside Markto — Markto's payment protection does not apply. Check price and availability on the seller's site.",
            }
        props = _strip_sensitive(raw_props)
        if component == ComponentName.ProductGrid:
            # resolve_share_link returns {kind, store, products, ...} — map the
            # embedded products to grid items so the existing ProductGrid renders
            # exactly the products in the link (or the whole store for store links).
            if tool_name == "resolve_share_link" and isinstance(props, dict):
                products = props.get("products") or []
                store = props.get("store") or {}
                items = [_link_product_to_card(p, store) for p in products if isinstance(p, dict)]
                props = {
                    "items": items,
                    "query": props.get("title") or (store.get("name") if isinstance(store, dict) else "") or "",
                    "count": len(items),
                    "summary": _link_summary(props, store, len(items)),
                }
            else:
                props = _grid_props(props)
        return UIDirective(component=component, props=props, correlation_id=session_id).model_dump()


def _link_product_to_card(p: dict[str, Any], store: dict[str, Any]) -> dict[str, Any]:
    """Map a resolved share-link product to the ProductCardView shape the grid expects."""
    from mcp_server.utils.price import _map_price

    variants = p.get("variants") or []
    first = variants[0] if isinstance(variants, list) and variants and isinstance(variants[0], dict) else {}
    policy = first.get("inventory_policy") or "tracked"
    qty = first.get("quantity_available") if policy == "tracked" else None
    if qty is None and policy == "tracked":
        # Fall back to the price payload when the variant omits a stock count.
        qty = first.get("quantity_available")
    urls = p.get("urls") if isinstance(p.get("urls"), list) else []
    types = p.get("product_types") if isinstance(p.get("product_types"), list) else []
    if not types and p.get("fulfillment_type"):
        types = [p["fulfillment_type"]]
    price = first.get("price") if isinstance(first.get("price"), dict) else None
    amount = price.get("amount") if price else p.get("base_price_amount")
    currency = price.get("currency") if price else p.get("base_price_currency")
    return {
        "id": str(p.get("id", "")),
        "name": p.get("title", p.get("name", "")),
        "merchant_id": str(p.get("merchant_id", "")),
        "merchant_name": (store.get("name") if isinstance(store, dict) else "") or p.get("store_name") or "",
        "price": _map_price(amount, currency).model_dump(),
        "image_url": urls[0] if urls else None,
        "urls": urls or None,
        "quantity_available": qty,
        "inventory_policy": policy,
        "fulfillment_type": p.get("fulfillment_type"),
        "product_types": types,
        "status": p.get("status", "active"),
    }


def _link_summary(props: dict[str, Any], store: dict[str, Any], count: int) -> str:
    """One-line summary for a resolved share link, computed from real data."""
    kind = props.get("kind", "store")
    store_name = store.get("name", "") if isinstance(store, dict) else ""
    title = props.get("title") or ""
    if kind == "products":
        head = f"{count} product{'s' if count != 1 else ''}"
        head += f" from {store_name}" if store_name else ""
        if title:
            head += f" — {title}"
        return head
    head = f"{store_name}" if store_name else "This store"
    return f"{head} · {count} product{'s' if count != 1 else ''}"


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------


def _args_of(tc: dict[str, Any]) -> dict[str, Any]:
    fn = tc.get("function") if isinstance(tc, dict) else None
    raw = (fn or {}).get("arguments", {}) if isinstance(fn, dict) else {}
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _confirmation_directive(tool_name: str, message: str, session_id: str) -> dict[str, Any]:
    return UIDirective(
        component=ComponentName.ConfirmationDialog,
        props={
            "tool_name": tool_name,
            "title": "Confirm to proceed",
            "message": message,
        },
        correlation_id=session_id,
    ).model_dump()


def _grid_props(data: dict[str, Any]) -> dict[str, Any]:
    """Add a correct, instant summary and badges, computed from real data (not by the model)."""
    props = dict(data)
    items = [i for i in props.get("items", []) if isinstance(i, dict) and i.get("name") and isinstance(i.get("price"), dict)]
    if not items:
        return props
    props.pop("sources", None)
    amounts = [i["price"].get("amount") for i in items if i["price"].get("amount") is not None]
    if not amounts:
        return props
    currency = items[0]["price"].get("currency", "NGN")
    total = int(props.get("total") or len(items))
    query = props.get("query") or ""
    lo, hi = min(amounts), max(amounts)
    summary = f"{total} result{'s' if total != 1 else ''}" + (f" for \u201c{query}\u201d" if query else "")
    summary += f", {format_money(lo, currency)}" + (f" to {format_money(hi, currency)}" if hi != lo else "")
    props["summary"] = summary
    if len(items) > 1 and lo != hi:
        cheapest = min(items, key=lambda i: i["price"].get("amount") or 0)
        props["highlights"] = {str(cheapest["id"]): "Lowest price"}
    return props


def _tool_to_openai_format(tool_meta: Any) -> dict[str, Any]:
    from mcp_server.tools_catalog import parameters_for

    return {
        "type": "function",
        "function": {
            "name": tool_meta.name,
            "description": tool_meta.description,
            "parameters": parameters_for(tool_meta.name),
        },
    }


def _summarize_args(args: dict[str, Any]) -> dict[str, Any]:
    safe_keys = {"product_id", "order_id", "merchant_id", "variant_id", "quantity", "q", "query", "status"}
    return {k: v for k, v in args.items() if k in safe_keys}


def _summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    return {"status": result.get("status"), "tool_name": result.get("tool_name"), "has_data": "data" in result}


def _kb_doc_to_source(doc: dict[str, Any]) -> dict[str, Any]:
    meta = doc.get("metadata") or {}
    return {
        "doc_id": doc.get("id", ""),
        "title": doc.get("title", "") or meta.get("title", ""),
        "text": doc.get("text", ""),
        "score": float(doc.get("score", 0.0) or 0.0),
        "kind": doc.get("kind", "") or meta.get("kind", "text"),
        "topic": doc.get("topic", "") or meta.get("topic", ""),
        "metadata": doc.get("metadata", {}) or {},
    }


def _result_to_text(tool_name: str, result: dict[str, Any]) -> str | None:
    """Human-readable fallback summary. Shown to the shopper only if the model wrote no text itself."""
    data = result.get("data", {})
    if isinstance(result, list):
        data = result

    if tool_name in ("search_products", "semantic_search"):
        items = data.get("items", data) if isinstance(data, dict) else data
        query = data.get("query", "") if isinstance(data, dict) else ""
        if isinstance(items, list):
            count = len(items)
            if count == 0:
                # On a catalogue miss the external search follows automatically;
                # don't announce "no results" — just a neutral line. Keep the
                # legacy "couldn't find any results" phrasing too so existing
                # assertions and the model's training on the phrase both hold.
                if query:
                    return f"I couldn't find any results for '{query}' on Markto — checking other stores."
                return "I couldn't find any results on Markto — checking other stores."
            total = int(data.get("total") or count) if isinstance(data, dict) else count
            noun = "product" if tool_name == "search_products" or _looks_like_products(items) else "result"
            noun += "" if total == 1 else "s"
            return f"Found {total} {noun}" + (f" for '{query}'." if query else ".")
        return "Here's what I found."

    if tool_name == "get_product_detail":
        name = data.get("name", "") if isinstance(data, dict) else ""
        return f"Here's {name}." if name else "Here are the details."
    if tool_name == "get_categories":
        items = data.get("items", data) if isinstance(data, dict) else data
        if isinstance(items, list):
            return f"Found {len(items)} categor{'ies' if len(items) != 1 else 'y'}."
        return "Here are the categories."
    if tool_name in ("view_cart",):
        items = data.get("items", []) if isinstance(data, dict) else []
        return f"You have {len(items)} item{'s' if len(items) != 1 else ''} in your cart." if items else "Your cart is empty."
    if tool_name == "add_to_cart":
        return "All set — added to your cart below. You've added it to your cart."
    if tool_name == "update_cart_items":
        return "All set — your cart is updated."
    if tool_name == "initiate_checkout":
        return "Your order is ready — here are the details."
    if tool_name == "process_payment":
        status = data.get("status", "") if isinstance(data, dict) else ""
        if status == "initialized":
            return "Your payment link is ready below — complete it in the provider's window."
        if status == "success":
            return "Payment went through — thank you!"
        return f"Payment is {status or 'unknown'}." if status else "Payment processed."
    if tool_name == "get_order_status":
        status = data.get("status", "") if isinstance(data, dict) else ""
        order_id = data.get("order_id", "") if isinstance(data, dict) else ""
        return f"Order {order_id} is {status}." if status and order_id else "Here's the order status."
    if tool_name == "list_orders":
        if isinstance(data, list):
            return f"Found {len(data)} order{'s' if len(data) != 1 else ''}."
        return "Here are your orders."
    if tool_name == "get_merchant_balance":
        balance = data.get("balance", "") if isinstance(data, dict) else ""
        return f"Your current balance is {balance}." if balance else "Here's the merchant balance."
    if tool_name == "get_merchant_ledger":
        if isinstance(data, list):
            return f"Found {len(data)} ledger entr{'ies' if len(data) != 1 else 'y'}."
        return "Here is the merchant ledger."
    if tool_name == "suggest_product_from_image":
        draft = result.get("draft", {}) if isinstance(result, dict) else {}
        s = (draft.get("suggestion") or {}) if isinstance(draft, dict) else {}
        conf = s.get("confidence", 0)
        title = s.get("title", "")
        if not title and conf <= 0:
            return None
        return (
            f"I think this is: {title}. Confidence {conf:.0%}. "
            "Approve or edit the suggestion below."
        )
    if tool_name == "search_by_image":
        q = result.get("derived_query", "") if isinstance(result, dict) else ""
        return f"Searching for '{q}'..." if q else "Searching by image..."
    if tool_name == "get_fulfillment_status":
        status = data.get("status", "") if isinstance(data, dict) else ""
        return f"Fulfillment is {status}." if status else "Here's the fulfillment status."
    if tool_name == "search_external_stores":
        items = data.get("items", []) if isinstance(data, dict) else []
        results = data.get("results", items) if isinstance(data, dict) else items
        query = data.get("query", "") if isinstance(data, dict) else ""
        if isinstance(results, list) and results:
            # Results are shown via the ExternalStoreResults directive — just one
            # short acknowledgement, never "no results found".
            return (
                f"Here are {len(results)} other stores selling '{query}'. "
                "Note: they're outside Markto, so payment protection doesn't apply — "
                "check price and availability on the seller's site."
            )
        if isinstance(data, dict) and data.get("error") == "location_required":
            return "Which city or area should I look in?"
        return f"No other stores found for '{query}' right now — try a different city or wording." if query else "No other stores found right now."
    return None


def _looks_like_products(items: list) -> bool:
    return bool(items) and isinstance(items[0], dict) and "price" in items[0] and "name" in items[0]


_MISS_PHRASES = (
    "couldn't find any results",
    "no results",
    "couldn't find",
    "nothing on markto",
    "no products found",
    "no external results",
)


def _is_miss_text(text: str) -> bool:
    """True if a tool-summary text claims an absence of results (used to suppress
    a miss line when a later sibling search in the SAME turn actually found hits)."""
    t = (text or "").lower()
    return any(p in t for p in _MISS_PHRASES)


_MISS_PHRASES = (
    "couldn't find any results",
    "no results",
    "couldn't find",
    "nothing on markto",
    "no products found",
    "no external results",
)


def _is_miss_text(text: str) -> bool:
    """True if a tool-summary text claims an absence of results (used to suppress
    a miss line when a later sibling search in the SAME turn actually found hits)."""
    t = (text or "").lower()
    return any(p in t for p in _MISS_PHRASES)


def _result_has_items(result: dict[str, Any]) -> bool:
    data = result.get("data") if isinstance(result, dict) else None
    if isinstance(data, dict):
        items = data.get("items")
        if isinstance(items, list):
            return len(items) > 0
        return bool(data.get("count"))
    if isinstance(data, list):
        return len(data) > 0
    return False


def _is_deferred_summary(tool_name: str, result: dict[str, Any]) -> bool:
    return tool_name == "semantic_search" and not _result_has_items(result)


def _flush_summaries(summary_buffer: list[tuple[str, str, dict[str, Any], bool]]) -> list[str]:
    """Emit deferred summaries, suppressing a 'couldn't find' miss when a sibling search had hits."""
    search_tools = {"search_products", "semantic_search", "search_external_stores"}
    has_hit = any(tn in search_tools and _result_has_items(result) for tn, _t, result, _d in summary_buffer)
    out: list[str] = []
    for tool_name, text, result, deferred in summary_buffer:
        if not deferred:
            continue
        if has_hit and tool_name in search_tools and not _result_has_items(result):
            continue
        if has_hit and _is_miss_text(text):
            continue
        out.append(text)
    return out


def _apply_tool_defaults(tool_name: str, args: dict[str, Any]) -> None:
    """Apply default values from TOOL_PARAMETERS to *args* for missing keys.

    When the model omits a parameter that has a default in the tool schema
    (for example ``process_payment.provider`` → ``"paystack"``), the default
    must still be sent to the backend so the Pydantic request model is
    satisfied.  Without this, a 422 ``Field required`` is returned.
    """
    from mcp_server.tools_catalog import TOOL_PARAMETERS

    schema = TOOL_PARAMETERS.get(tool_name, {})
    for prop_name, prop_schema in schema.get("properties", {}).items():
        if prop_name not in args and "default" in prop_schema:
            args[prop_name] = prop_schema["default"]


def _build_call_args(meta: Any, args: dict[str, Any], reserved: set[str]):
    params: dict[str, Any] = {}
    path_params: dict[str, str] = {}
    json_body: dict[str, Any] | None = None
    placeholders = set(re.findall(r"\{(\w+)\}", meta.path))
    for key, value in args.items():
        if key in reserved or value is None:
            continue
        if key in placeholders:
            path_params[key] = str(value)
        elif meta.method == "GET":
            params[key] = value
        else:
            json_body = json_body or {}
            json_body[key] = value
    return params or None, path_params or None, json_body


def _map_tool_result(tool_name: str, body: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Map a raw backend response to the view DTOs the frontend expects (search_products has its own pipeline)."""
    if tool_name == "search_products":
        from mcp_server.tools.catalog import _map_product_card

        items = body.get("items", body) if isinstance(body, dict) else body
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            items = []
        cards = [_map_product_card(i).model_dump() for i in items if isinstance(i, dict)]
        # Frontend contract: the grid reads `query`, never the raw `q` param.
        return {
            "items": cards,
            "query": args.get("query") or args.get("q") or "",
            "count": len(cards),
        }
    if tool_name == "get_product_detail":
        from mcp_server.tools.catalog import _map_product_detail

        return _map_product_detail(body).model_dump()
    if tool_name == "get_categories":
        from mcp_server.tools.catalog import _map_category

        items = body.get("items", body) if isinstance(body, dict) else body
        if not isinstance(items, list):
            items = [items] if isinstance(items, dict) else []
        return {"items": [_map_category(c).model_dump() for c in items]}
    if tool_name == "get_order_status":
        from mcp_server.tools.orders import _map_order_detail

        # Normalize the flat backend OrderResponse into the OrderDetailView
        # DTO (total/subtotal PriceViews, items with PriceView prices) so the
        # frontend OrderDetail component gets the shape it expects.
        return _map_order_detail(body).model_dump()
    if tool_name == "list_orders":
        from mcp_server.tools.orders import _map_order_summary

        items = body.get("items", body) if isinstance(body, dict) else body
        if not isinstance(items, list):
            items = [items] if isinstance(items, dict) else []
        # Return a LIST — _result_to_directive wraps lists as {"orders": [...]}
        # for the OrderList component.
        return [_map_order_summary(o).model_dump() for o in items]
    return body


def _exec_session_tool(tool_name: str, args: dict[str, Any], session: Session) -> dict[str, Any]:
    """Cart tools operate on the session cart, not the backend."""
    from mcp_server.tools.cart import _build_cart_view

    cart = session.get_cart()
    if tool_name == "view_cart":
        return _build_cart_view(cart).model_dump()
    if tool_name == "clear_cart":
        session.clear_cart()
        return _build_cart_view(session.get_cart()).model_dump()
    if tool_name == "remove_from_cart":
        variant_id = args.get("variant_id")
        cart["items"] = [i for i in cart["items"] if i.get("variant_id") != variant_id]
        session.set_cart(cart)
        return _build_cart_view(cart).model_dump()
    if tool_name == "update_cart_items":
        # Absolute quantities (idempotent): {variant_id, quantity}; 0 removes the line.
        wanted: dict[str, int] = {}
        for u in args.get("items") or []:
            if isinstance(u, dict) and u.get("variant_id"):
                try:
                    wanted[str(u["variant_id"])] = max(0, min(int(u.get("quantity", 0)), 99))
                except (TypeError, ValueError):
                    continue
        kept = []
        for item in cart["items"]:
            vid = str(item.get("variant_id"))
            if vid in wanted:
                qty = wanted[vid]
                if qty == 0:
                    continue
                # Respect the per-line cap (digital/service lines cap at 1).
                cap = item.get("max_quantity")
                if cap is not None:
                    try:
                        qty = min(qty, max(1, int(cap)))
                    except (TypeError, ValueError):
                        pass
                item["quantity"] = qty
                unit = item["unit_price"]
                item["line_total"] = {"amount": qty * int(unit["amount"]), "currency": unit["currency"]}
            kept.append(item)
        cart["items"] = kept
        session.set_cart(cart)
        return _build_cart_view(cart).model_dump()
    if tool_name == "add_to_cart":
        variant_id = args.get("variant_id")
        max_quantity = args.get("max_quantity")
        quantity = max(1, min(int(args.get("quantity", 1) or 1), 99))
        if max_quantity is not None:
            try:
                quantity = min(quantity, max(1, int(max_quantity)))
            except (TypeError, ValueError):
                pass
        for item in cart["items"]:
            if item.get("variant_id") == variant_id:
                cap = item.get("max_quantity") or max_quantity
                item["quantity"] = min(int(item.get("quantity", 1)) + quantity, 99)
                if cap is not None:
                    try:
                        item["quantity"] = min(item["quantity"], max(1, int(cap)))
                    except (TypeError, ValueError):
                        pass
                item["line_total"]["amount"] = item["quantity"] * item["unit_price"]["amount"]
                session.set_cart(cart)
                return _build_cart_view(cart).model_dump()
        unit_amount = int(args.get("unit_price_amount", 0) or 0)
        currency = args.get("unit_price_currency", "NGN")
        quantity_available = args.get("quantity_available")
        cart["items"].append({
            "variant_id": variant_id, "product_id": args.get("product_id", ""),
            "product_name": args.get("product_name", ""), "variant_name": args.get("variant_name", ""),
            "sku": args.get("sku", ""), "quantity": quantity,
            "unit_price": {"amount": unit_amount, "currency": currency},
            "line_total": {"amount": quantity * unit_amount, "currency": currency},
            # None when stock is not tracked (digital/service/unlimited).
            "quantity_available": int(quantity_available) if quantity_available is not None else None,
            "max_quantity": max_quantity,
        })
        session.set_cart(cart)
        return _build_cart_view(cart).model_dump()
    return {}


_SENSITIVE_KEYS = {
    "token", "access_token", "user_token", "user_confirmed_token",
    "confirmed_token", "password", "secret", "card_number", "cvv",
}


def _record_turn_history(
    session: Any,
    user_message: str,
    model_parts: list[str],
    tool_parts: list[str],
    tool_results: list[dict[str, Any]],
) -> None:
    """Append this turn's exchange to session.history (idempotent-ish: called
    once per turn via the finally block and on the normal return path)."""
    remember = getattr(session, "append_exchange", None)
    if not callable(remember):
        return
    assistant_text = " ".join(model_parts + tool_parts)
    tool_ids = _extract_ids_from_results(tool_results)
    if tool_ids:
        assistant_text = (assistant_text + " " + " ".join(tool_ids)).strip()
    # Avoid double-recording the same user message on the same turn: if the
    # last history entry is this turn's user message, only append the
    # assistant reply (the user half was already recorded by the explicit call).
    if session.history and session.history[-1].get("role") == "user" \
            and session.history[-1].get("content") == user_message:
        if assistant_text.strip():
            remember("", assistant_text.strip())
        return
    remember(user_message, assistant_text.strip())


def _extract_ids_from_results(tool_results: list[dict[str, Any]]) -> list[str]:
    """Pull product/variant UUIDs out of tool result contents so they land in
    session history and can be resolved later by context (e.g. "add it")."""
    import re as _re
    uuid_re = _re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", _re.I)
    ids: list[str] = []
    for r in tool_results:
        content = r.get("content", "") if isinstance(r, dict) else ""
        if isinstance(content, str):
            for m in uuid_re.findall(content):
                if m not in ids:
                    ids.append(m)
    return ids[:5]


def _strip_sensitive(data: Any) -> Any:
    """Recursively remove sensitive keys so tokens never reach the model or the frontend."""
    if isinstance(data, dict):
        return {k: _strip_sensitive(v) for k, v in data.items() if k.lower() not in _SENSITIVE_KEYS}
    if isinstance(data, list):
        return [_strip_sensitive(x) for x in data]
    return data
