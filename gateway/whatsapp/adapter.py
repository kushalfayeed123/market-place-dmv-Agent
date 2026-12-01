"""WhatsApp adapter — handles verification, dedupe, per-user locking, echo mode,
and running the agent turn in-process.  Shares the gateway's Redis, sessions,
agent, and port so behaviour is identical to the /sse endpoint."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import PlainTextResponse, Response

from .meta import MetaWhatsAppClient
from .port import (
    SentMessage,
    WhatsAppPort,
    truncate_text,
)
from .renderer import WhatsAppRenderer

logger = logging.getLogger("gateway.whatsapp.adapter")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wa_id_hash(wa_id: str) -> str:
    return hashlib.sha256(wa_id.encode()).hexdigest()


def _session_id(wa_id: str) -> str:
    return "wa-" + hashlib.sha256(("session:" + wa_id).encode()).hexdigest()[:32]


def _dedupe_key(msg_id: str) -> str:
    return f"wa:dedupe:{msg_id}"


def _lock_key(wa_id: str) -> str:
    return f"wa:lock:{hashlib.sha256(wa_id.encode()).hexdigest()[:16]}"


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
# Renderer — turn agent events into WhatsApp messages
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
    ) -> None:
        self.config = config
        self.redis = redis_client
        self.sessions = sessions
        self.agent = agent
        self.port = port
        self.backend_client = backend_client
        # Optional lazy factories (set by the gateway lifespan) so agent /
        # backend_client resolve to the live singletons after startup.
        self._agent_factory = None
        self._backend_factory = None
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

    # ------------------------------------------------------------------
    # GET /webhooks/whatsapp  — handshake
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
    # POST /webhooks/whatsapp — signature, dedupe, lock, echo, agent turn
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
        2. Dedupe by message id (Redis SET NX, 24‑h TTL).
        3. Acquire a per‑user lock.
        4. Echo mode: if WHATSAPP_ECHO_MODE, reply and return 200.
        5. Run one agent turn and send the resulting messages.
        6. Release the lock.
        7. Return 200 OK to Meta.
        """

        # ── 1. Signature ──
        if not self._verify_signature(raw_body, signature_header):
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

        # ── 2. Dedupe ──
        # The payload structure: entry[0].changes[0].value.messages[0]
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

        msg = messages[0]
        msg_id = msg.get("id")
        msg.get("type")
        wa_id = _normalize_wa_id(msg.get("from"))
        msg.get("timestamp")

        if not msg_id or not wa_id:
            return Response(status_code=200)

        dedupe = await self.redis.set(_dedupe_key(msg_id), "1", nx=True, ex=86400)
        if not dedupe:
            # Replay — ack 200 and stop.
            return Response(status_code=200)

        # ── 3. Per‑user lock ──
        # Simple SET NX token lock (works on real Redis and fakeredis alike;
        # single gateway process, so no Lua needed).
        import uuid as _uuid

        lock_key = _lock_key(wa_id)
        lock_token = _uuid.uuid4().hex
        acquired = await self.redis.set(lock_key, lock_token, nx=True, ex=60)
        if not acquired:
            return Response(status_code=200)

        try:
            # ── 4. Session ──
            session_id = _session_id(wa_id)
            session = await self.sessions.get_session(session_id)
            if session is None:
                session = await self.sessions.create_session(
                    user_token=None, user_id=None, role=None
                )
                session.session_id = session_id

            # ── 4b. Identity resolve (M2): look up wa_id via backend internal
            # endpoint. If found and verified, bind a fresh short-lived token
            # (D3). If unknown, the user may browse the catalog; anything
            # needing an account starts the onboarding state machine.
            user_message = msg.get("text", {}).get("body", "") or ""
            if not session.user_token and not self.config.get("whatsapp_echo_mode"):
                identity = await self._lookup_identity(wa_id)
                if identity and identity.get("found"):
                    if identity.get("opted_out"):
                        await _safe_send_text(
                            self.port, wa_id, "You have opted out. Reply START to re-enable notifications."
                        )
                        return Response(status_code=200)
                    token_info = await self._mint_session_token(wa_id)
                    if token_info:
                        session.user_token = token_info["access_token"]
                        session.user_id = token_info["user_id"]
                        session.role = token_info["role"]
                elif not session.pending_confirmation:
                    # Unknown number — start onboarding (deterministic, not model)
                    await self._start_onboarding(session, wa_id, self.port, self.config)
                    await self.sessions.save_session(session)
                    return Response(status_code=200)

            # ── 5. Echo mode ──
            if self.config.get("whatsapp_echo_mode"):
                body = msg.get("text", {}).get("body", "")
                if body:
                    await _safe_send_text(self.port, wa_id, f"Echo: {body}")
                return Response(status_code=200)

            # ── 6. Onboarding state machine ──
            confirmed_token = None
            onboarding = session.pending_confirmation
            if onboarding and onboarding.get("step") and not confirmed_token:
                # User is in the middle of onboarding; only accept yes/no/change/skip/start_over
                pending_step = onboarding["step"]
                user_text = user_message.strip().lower()
                if user_text in ("yes", "y"):
                    # Confirm the pending field
                    if pending_step == "confirm":
                        # User confirmed — move to next state or create account
                        await self._finish_onboarding(session, wa_id, self.port, self.config)
                        return Response(status_code=200)
                    # Any other yes during confirmation just re-asks
                    await _safe_send_text(self.port, wa_id, "I didn't understand — please answer yes or no.")
                    return Response(status_code=200)
                elif user_text in ("no", "n"):
                    # Reject the pending field, go back a step or restart
                    if pending_step == "confirm":
                        await _safe_send_text(self.port, wa_id, "OK, let's start over. Should I use your WhatsApp profile name?")
                        session.pending_confirmation = {"step": "ask_name", "wa_id": wa_id}
                    else:
                        # Go back one step
                        steps = {"ask_name": "ask_role", "ask_email": "ask_name", "verify_email": "ask_email", "confirm": "ask_email"}
                        new_step = steps.get(pending_step, "ask_role")
                        session.pending_confirmation = {"step": new_step, "wa_id": wa_id}
                        await _safe_send_text(self.port, wa_id, f"Let's go back. {self._ask_question(new_step, wa_id)}")
                    return Response(status_code=200)
                elif user_text.startswith("change "):
                    # User wants to change a field — extract the field and new value
                    parts = user_text.split(" ", 2)
                    if len(parts) == 3:
                        field, value = parts[1], parts[2]
                        # Store the new value in the draft and re-ask
                        session.pending_confirmation = dict(onboarding, **{field: value})
                        await _safe_send_text(self.port, wa_id, f"Got it — I've noted {field} = {value}. {self._ask_question(onboarding['step'], wa_id)}")
                    else:
                        await _safe_send_text(self.port, wa_id, "Please say 'change <field> <value>'.")
                    return Response(status_code=200)
                elif user_text == "skip":
                    # Skip optional field, move on
                    steps = {"ask_name": "ask_email", "ask_email": "verify_email", "verify_email": "confirm", "confirm": "create"}
                    new_step = steps.get(pending_step, "create")
                    session.pending_confirmation = {"step": new_step, "wa_id": wa_id}
                    await _safe_send_text(self.port, wa_id, f"Skipped. {self._ask_question(new_step, wa_id)}")
                    return Response(status_code=200)
                elif user_text == "start over":
                    session.pending_confirmation = {"step": "ask_role", "wa_id": wa_id}
                    await _safe_send_text(self.port, wa_id, "Starting over. First, what is your role? (buyer or merchant)")
                    return Response(status_code=200)
                else:
                    await _safe_send_text(self.port, wa_id, "Please answer yes, no, start over, skip, or change <field> <value>.")
                    return Response(status_code=200)

            # ── 6. Agent turn ──
            if not user_message.strip():
                await _safe_send_text(self.port, wa_id, "I didn't catch that.")
                return Response(status_code=200)

            # Collect events from the agent turn.
            agent = self._resolve_agent()
            events: list[dict[str, Any]] = []
            async for ev in agent.run_turn(
                session=session,
                user_message=user_message,
                confirmed_token=None,
            ):
                events.append(ev)

            # Render every event through the WhatsApp renderer and dispatch.
            renderer = WhatsAppRenderer(self.port, self.config)
            for ev in events:
                etype = ev.get("type")
                if etype == "text":
                    await _safe_send_text(
                        self.port,
                        wa_id,
                        truncate_text(ev.get("content", "")),
                    )
                elif etype == "ui_directive":
                    directive = ev.get("directive", {})
                    comp = directive.get("component", "")
                    props = directive.get("props", {}) or {}
                    try:
                        await renderer.render_and_send(component=comp, props=props, to=wa_id)
                    except Exception as exc:
                        logger.warning(
                            "WhatsApp renderer failed for component %s: %r",
                            comp,
                            exc,
                        )
                elif etype == "error":
                    await _safe_send_text(
                        self.port,
                        wa_id,
                        truncate_text(ev.get("error", "Something went wrong.")),
                    )

        finally:
            # Release the lock only if we still hold it.
            try:
                held = await self.redis.get(lock_key)
                if held == lock_token:
                    await self.redis.delete(lock_key)
            except Exception:
                pass

        return Response(status_code=200)

    # ------------------------------------------------------------------
    # Backend internal calls (M2 identity + session token)
    # ------------------------------------------------------------------

    async def _backend_internal(self, path: str, payload: dict) -> dict | None:
        """Call a backend /internal/* endpoint.

        Uses the injected ``backend_client`` when it supports service-key
        internal calls (production: BackendClient with X-Service-Key header);
        otherwise falls back to a direct httpx POST with the service key.
        """
        # Preferred: route through the shared BackendClient so correlation,
        # timeouts and retries are uniform. BackendClient.call supports an
        # extra_headers passthrough via `headers` kwarg on newer versions;
        # to stay compatible we do a direct call with the service key.
        import httpx

        base = self.config.get("backend_api_url", "http://localhost:8000")
        prefix = self.config.get("backend_api_prefix", "/api/v1")
        key = self.config.get("internal_service_key", "")
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.post(
                    f"{base}{prefix}{path}",
                    json=payload,
                    headers={"X-Service-Key": key},
                )
                if resp.status_code == 200:
                    return resp.json()
                logger.warning("internal call %s -> %s %s", path, resp.status_code, resp.text[:120])
                return None
        except Exception as exc:
            logger.warning("internal call %s failed: %r", path, exc)
            return None

    async def _lookup_identity(self, wa_id: str) -> dict | None:
        """Resolve wa_id -> user. Uses the backend internal lookup endpoint;
        in tests the injected backend_client's ``call`` is used instead."""
        client = self._resolve_backend()
        if client is not None and hasattr(client, "call"):
            try:
                return await client.call(
                    "POST", "/internal/whatsapp/identity/lookup",
                    json_body={"wa_id": wa_id},
                    headers={"X-Service-Key": self.config.get("internal_service_key", "")},
                )
            except Exception as exc:
                logger.warning("identity lookup via client failed: %r", exc)
        return await self._backend_internal("/internal/whatsapp/identity/lookup", {"wa_id": wa_id})

    async def _mint_session_token(self, wa_id: str) -> dict | None:
        client = self._resolve_backend()
        if client is not None and hasattr(client, "call"):
            try:
                return await client.call(
                    "POST", "/internal/whatsapp/session-token",
                    json_body={"wa_id": wa_id},
                    headers={"X-Service-Key": self.config.get("internal_service_key", "")},
                )
            except Exception as exc:
                logger.warning("session-token via client failed: %r", exc)
        return await self._backend_internal("/internal/whatsapp/session-token", {"wa_id": wa_id})

    # ------------------------------------------------------------------
    # Onboarding state machine (M2)
    # ------------------------------------------------------------------

    def _ask_question(self, step: str, wa_id: str) -> str:
        """Return the question text for each onboarding step. Deterministic —
        never free-form model output."""
        questions = {
            "ask_role": "Welcome! Are you a buyer or a merchant? (Please reply 'buyer' or 'merchant')",
            "ask_name": "Great! What is your name? (You can also say 'use my WhatsApp name')",
            "ask_email": "Thanks! What email address should we use for your account?",
            "verify_email": "We sent a verification code to your email. Please reply with the code.",
            "confirm": "Please confirm your details:\n- Role: {role}\n- Name: {name}\n- Email: {email}\nReply 'yes' to create your account, 'no' to go back, or 'change <field> <value>'.",
            "create": "Creating your account...",
        }
        return questions.get(step, "Let's get started. Are you a buyer or a merchant?")

    async def _start_onboarding(self, session, wa_id: str, port: WhatsAppPort, config: dict) -> Response:
        """Entry point: begin onboarding for an unknown wa_id."""
        session.pending_confirmation = {"step": "ask_role", "wa_id": wa_id}
        await _safe_send_text(port, wa_id, self._ask_question("ask_role", wa_id))
        return Response(status_code=200)

    async def _finish_onboarding(self, session, wa_id: str, port: WhatsAppPort, config: dict) -> None:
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
        reg = await self._backend_internal("/internal/whatsapp/register", payload)
        if reg is None:
            await _safe_send_text(port, wa_id, "Sorry, I couldn't create your account right now. Please try again later.")
            return
        tok = await self._mint_session_token(wa_id)
        if tok:
            session.user_token = tok["access_token"]
            session.user_id = tok["user_id"]
            session.role = tok["role"]
        else:
            session.user_id = reg.get("user_id")
        await _safe_send_text(port, wa_id, "Your account has been created! You can now browse and shop.")
        session.pending_confirmation = None

    # ------------------------------------------------------------------
    # Signature verification
    # ------------------------------------------------------------------

    def _verify_signature(self, raw_body: bytes, signature_header: str | None) -> bool:
        """X-Hub-Signature-256 = "sha256=" + hex HMAC-SHA256(raw body, app secret).

        Constant-time compare. When no app secret is configured (local dev
        without Meta), unsigned payloads are accepted so the echo flow works.
        """
        secret = self.config.get("wa_app_secret") or os.getenv("WA_APP_SECRET", "")
        if not secret:
            return bool(signature_header) or True  # dev mode: accept
        if not signature_header:
            return False
        expected = "sha256=" + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, signature_header.strip())

    # ------------------------------------------------------------------
    # Router creation
    # ------------------------------------------------------------------

    @classmethod
    def build_router(cls, *, config: dict, redis_client: Any, sessions: Any,
                     agent: Any, backend_client: Any, port: WhatsAppPort | None = None) -> Any:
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
