"""Onboarding state machine must consume replies deterministically so the
user can actually reach checkout instead of the agent re-greeting them."""
import json

import fakeredis.aioredis as fakeredis
import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from gateway.session import SessionStore
from gateway.whatsapp.adapter import WhatsAppAdapter
from gateway.whatsapp.port import FakeWhatsAppClient
from tests.whatsapp.test_webhook import FakeBackend, make_config, msg_payload, sign


class NoTurnAgent:
    """Agent that should NOT be called while onboarding is active."""

    def __init__(self):
        self.calls = 0

    async def run_turn(self, session, user_message, confirmed_token=None):
        self.calls += 1
        yield {"type": "text", "content": "agent ran"}


def make_app(config, redis_client, port, agent, backend):
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    adapter = WhatsAppAdapter(
        config=config, redis_client=redis_client, sessions=sessions,
        agent=agent, port=port, backend_client=backend,
    )
    app = FastAPI()
    app.include_router(WhatsAppAdapter.build_router(
        config=config, redis_client=redis_client, sessions=sessions,
        agent=agent, backend_client=backend, port=port,
    ))
    return app, adapter


async def post(app, msg_id, wa_id, body):
    payload = msg_payload(msg_id=msg_id, wa_id=wa_id, body=body)
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(payload)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post("/webhooks/whatsapp", content=json.dumps(payload).encode(), headers=headers)
        assert resp.status_code == 200


@pytest.mark.asyncio
async def test_onboarding_advances_and_agent_not_called(monkeypatch):
    """buyer -> name -> email -> yes must advance the state machine without
    the agent re-greeting, and finish by registering."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    agent = NoTurnAgent()
    backend = FakeBackend(lookup_found=False)
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    # FakeBackend already returns register/session-token canned responses,
    # and _finish_onboarding now routes through the injected client.

    wa = "2348000066666"
    # Start onboarding directly (the adapter does this when the agent emits
    # SignInPrompt; here we drive it directly to test the state machine).
    from gateway.session import SessionStore
    import hashlib
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    sid = "wa-" + hashlib.sha256(("session:" + wa).encode()).hexdigest()[:32]
    sess = await sessions.get_session(sid) or await sessions.create_session()
    sess.session_id = sid
    await adapter._start_onboarding(sess, wa, port, adapter.config)
    await sessions.save_session(sess)
    assert any("buyer or a merchant" in m.body for m in port.sent)
    agent.calls = 0  # reset after the direct start

    # 2. Reply "buyer" -> should advance to ask_name, agent NOT called
    port.sent.clear()
    await post(app, "ob2", wa, "buyer")
    assert agent.calls == 0, "agent must not run during onboarding"
    assert any("name" in m.body.lower() for m in port.sent), f"expected name question, got {[m.body for m in port.sent]}"

    # 3. Reply name -> ask_email
    port.sent.clear()
    await post(app, "ob3", wa, "Ada Lovelace")
    assert any("email" in m.body.lower() for m in port.sent)

    # 4. Reply email -> confirm summary
    port.sent.clear()
    await post(app, "ob4", wa, "ada@example.com")
    assert any("confirm" in m.body.lower() for m in port.sent)

    # 5. Reply "yes" -> account created, token bound, agent still not called
    port.sent.clear()
    await post(app, "ob5", wa, "yes")
    assert agent.calls == 0
    assert any("account is ready" in m.body.lower() for m in port.sent), [m.body for m in port.sent]
    sess2 = await sessions.get_session(sid)
    assert sess2.user_token == "tok-123"
    assert sess2.pending_confirmation is None


class RejectingAuthBackend(FakeBackend):
    """Backend whose session-token is minted but then REJECTED by /auth/me
    (simulates an expired/invalid token) — the adapter must not store it."""

    async def call(self, method, path, **kwargs):
        if path == "/auth/me":
            from mcp_server.backend_client import ToolError

            raise ToolError("Could not validate credentials", error_kind="unauthenticated", status_code=401)
        return await super().call(method, path, **kwargs)


@pytest.mark.asyncio
async def test_onboarding_drops_token_rejected_by_auth_me():
    """If the freshly minted session token fails /auth/me, the session must stay
    anonymous (no stale token) so the sign-in gate can fire cleanly later."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    agent = NoTurnAgent()
    backend = RejectingAuthBackend(lookup_found=False)
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    wa = "2348000044444"
    import hashlib
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    sid = "wa-" + hashlib.sha256(("session:" + wa).encode()).hexdigest()[:32]
    sess = await sessions.create_session()
    sess.session_id = sid
    await adapter._start_onboarding(sess, wa, port, adapter.config)
    await sessions.save_session(sess)

    await post(app, "rt1", wa, "buyer")
    await post(app, "rt2", wa, "Ada Lovelace")
    await post(app, "rt3", wa, "ada@example.com")
    port.sent.clear()
    await post(app, "rt4", wa, "yes")

    sess2 = await sessions.get_session(sid)
    assert sess2.user_token is None, "a token rejected by /auth/me must not be stored"
    assert sess2.role is None
    assert sess2.user_id == "u-new"  # account was still created
    assert sess2.pending_confirmation is None


class CountingAgent:
    """Wraps a real Agent and counts run_turn invocations."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    async def run_turn(self, session, user_message, confirmed_token=None):
        self.calls += 1
        async for ev in self.inner.run_turn(session, user_message, confirmed_token=confirmed_token):
            yield ev


@pytest.mark.asyncio
async def test_link_account_phrase_enters_deterministic_onboarding():
    """Regression test for the reported bug: 'Link my account' on WhatsApp must
    fire the sign-in gate (even if the LLM classifier says 'info') and then be
    owned by the deterministic state machine — no model-improvised Q&A, no
    glued 'sign in' error text, no location questions mid-onboarding."""
    from tests.auth.test_anon_auth_gating import _make_agent

    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    inner, _b = _make_agent("info")  # model misclassifies; keyword gate must win
    agent = CountingAgent(inner)
    backend = FakeBackend(lookup_found=False)
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    wa = "2348000033333"
    import hashlib
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    sid = "wa-" + hashlib.sha256(("session:" + wa).encode()).hexdigest()[:32]

    # 1. "Link my account" -> gate fires, SignInPrompt -> adapter starts onboarding
    await post(app, "sg1", wa, "Link my account")
    assert agent.calls == 1
    bodies = [m.body for m in port.sent]
    assert any("buyer or a merchant" in b for b in bodies), bodies
    assert all("Could not validate credentials" not in b for b in bodies), bodies
    assert all("location" not in b.lower() for b in bodies), bodies

    # 2-5. Replies are consumed by the state machine; the agent is NOT called again
    port.sent.clear()
    await post(app, "sg2", wa, "merchant")
    assert agent.calls == 1, "onboarding reply must not reach the agent"
    assert any("name" in m.body.lower() for m in port.sent), [m.body for m in port.sent]

    port.sent.clear()
    await post(app, "sg3", wa, "Segun Ajanaku")
    assert agent.calls == 1
    assert any("email" in m.body.lower() for m in port.sent), [m.body for m in port.sent]

    port.sent.clear()
    await post(app, "sg4", wa, "segun@example.com")
    assert agent.calls == 1
    assert any("confirm" in m.body.lower() for m in port.sent), [m.body for m in port.sent]

    port.sent.clear()
    await post(app, "sg5", wa, "yes")
    # _finish_onboarding replays the resume message through the agent once
    assert agent.calls == 2, "resume replay after account creation is expected"
    assert any("account is ready" in m.body.lower() for m in port.sent), [m.body for m in port.sent]

    sess = await sessions.get_session(sid)
    assert sess is not None and sess.user_token == "tok-123"
    assert sess.pending_confirmation is None


@pytest.mark.asyncio
async def test_onboarding_invalid_email_reasks():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    agent = NoTurnAgent()
    backend = FakeBackend(lookup_found=False)
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    wa = "2348000055555"
    from gateway.session import SessionStore
    import hashlib
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    sid = "wa-" + hashlib.sha256(("session:" + wa).encode()).hexdigest()[:32]
    sess = await sessions.create_session()
    sess.session_id = sid
    sess.pending_confirmation = {"step": "ask_email", "wa_id": wa, "role": "buyer", "name": "Bob"}
    await sessions.save_session(sess)

    await post(app, "oe1", wa, "not-an-email")
    assert any("email" in m.body.lower() and "right" in m.body.lower() for m in port.sent)
    sess2 = await sessions.get_session(sid)
    assert sess2.pending_confirmation["step"] == "ask_email"  # stayed on ask_email


# ── OTP → link flow (email already belongs to a web account) ──────────────

@pytest.mark.asyncio
async def test_existing_email_triggers_otp_then_link():
    """When register 409s (email exists), the adapter must switch to the
    verify_email step, send an OTP, verify the code, link the wa_id, mint a
    token, and clear onboarding state."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    agent = NoTurnAgent()
    backend = FakeBackend(lookup_found=False, register_conflict=True, otp_code="654321")
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    wa = "2348000099999"
    import hashlib
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    sid = "wa-" + hashlib.sha256(("session:" + wa).encode()).hexdigest()[:32]
    sess = await sessions.create_session()
    sess.session_id = sid
    # Drive the state machine to ask_email with a name already collected.
    sess.pending_confirmation = {
        "step": "ask_email", "wa_id": wa, "role": "buyer", "name": "Existing User",
        "resume_message": "Link my account",
    }
    await sessions.save_session(sess)

    # 1. Provide the existing email -> register 409 -> OTP sent, step=verify_email
    port.sent.clear()
    await post(app, "otp1", wa, "existing@example.com")
    sess2 = await sessions.get_session(sid)
    assert sess2.pending_confirmation["step"] == "verify_email", sess2.pending_confirmation
    assert backend.otp_sent_for == (wa, "existing@example.com")
    assert any("verification code" in m.body.lower() or "6-digit" in m.body.lower() for m in port.sent), \
        [m.body for m in port.sent]
    assert agent.calls == 0

    # 2. Wrong code -> stays on verify_email, not linked
    port.sent.clear()
    await post(app, "otp2", wa, "000000")
    sess3 = await sessions.get_session(sid)
    assert sess3.pending_confirmation["step"] == "verify_email"
    assert backend.linked is False
    assert any("didn't match" in m.body.lower() for m in port.sent)

    # 3. Correct code -> linked, token minted, state cleared, resume replayed
    port.sent.clear()
    await post(app, "otp3", wa, "654321")
    assert backend.linked is True
    sess4 = await sessions.get_session(sid)
    assert sess4.pending_confirmation is None
    assert sess4.user_token == "tok-123"
    assert any("linked" in m.body.lower() or "ready" in m.body.lower() for m in port.sent), \
        [m.body for m in port.sent]
    # Resume message was replayed through the agent (agent.calls == 1)
    assert agent.calls == 1


@pytest.mark.asyncio
async def test_otp_flow_cancel_escapes_onboarding():
    """Typing 'cancel' during verify_email must clear the state and let the
    agent take over on the next message."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    agent = NoTurnAgent()
    backend = FakeBackend(lookup_found=False, register_conflict=True)
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    wa = "2348000088888"
    import hashlib
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    sid = "wa-" + hashlib.sha256(("session:" + wa).encode()).hexdigest()[:32]
    sess = await sessions.create_session()
    sess.session_id = sid
    sess.pending_confirmation = {"step": "verify_email", "wa_id": wa, "email": "x@example.com"}
    await sessions.save_session(sess)

    port.sent.clear()
    await post(app, "otp-cancel", wa, "cancel")
    sess2 = await sessions.get_session(sid)
    assert sess2.pending_confirmation is None
    assert any("cancel" in m.body.lower() for m in port.sent)


# ── Forget-me / opt-out ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_forget_me_wipes_session_and_unlinks():
    """'forget me' must delete the Redis session, call the backend forget
    endpoint, and confirm to the user — even mid-onboarding."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    agent = NoTurnAgent()
    backend = FakeBackend(lookup_found=True)
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    wa = "2348000077777"
    import hashlib
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    sid = "wa-" + hashlib.sha256(("session:" + wa).encode()).hexdigest()[:32]
    sess = await sessions.create_session()
    sess.session_id = sid
    sess.user_token = "tok-123"
    sess.pending_confirmation = {"step": "ask_name", "wa_id": wa}  # mid-onboarding
    await sessions.save_session(sess)
    # Also plant an OTP key + a gate token to prove they are wiped.
    wa_hash = hashlib.sha256(wa.encode()).hexdigest()
    await redis_client.set(f"wa:email:otp:{wa_hash}:abc", "123456", ex=600)
    await redis_client.set(f"test:confirmed_token:{sid}:1:initiate_checkout", "tok", ex=300)

    port.sent.clear()
    await post(app, "fg1", wa, "forget me")

    assert backend.forgotten is True, "backend /forget must be called"
    assert await sessions.get_session(sid) is None, "session must be deleted"
    assert await redis_client.exists(f"wa:email:otp:{wa_hash}:abc") == 0
    assert await redis_client.exists(f"test:confirmed_token:{sid}:1:initiate_checkout") == 0
    assert any("erased" in m.body.lower() or "unlinked" in m.body.lower() for m in port.sent), \
        [m.body for m in port.sent]
    assert agent.calls == 0, "agent must not run for a forget command"


@pytest.mark.asyncio
async def test_opted_out_start_reenables():
    """An opted-out user gets the opt-out notice, and replying START clears
    the flag via the backend and lets the turn continue."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    agent = NoTurnAgent()
    backend = FakeBackend(lookup_found=True)
    backend.opted_out = True  # simulate opted-out identity
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    wa = "2348000066666"

    # 1. Any message while opted out -> notice, no agent turn
    port.sent.clear()
    await post(app, "oo1", wa, "hello")
    assert any("opted out" in m.body.lower() for m in port.sent)
    assert agent.calls == 0

    # 2. START -> opt-in called, welcome back, agent runs
    port.sent.clear()
    await post(app, "oo2", wa, "START")
    assert backend.opted_out is False, "opt-in endpoint must have been called"
    assert any("re-enabled" in m.body.lower() or "welcome back" in m.body.lower() for m in port.sent)
    assert agent.calls == 1, "after START the turn should proceed to the agent"


@pytest.mark.asyncio
async def test_opt_out_command_sets_flag_and_clears_session():
    """'unsubscribe' must call backend opt-out and delete the local session."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    agent = NoTurnAgent()
    backend = FakeBackend(lookup_found=True)
    app, adapter = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, agent, backend)

    wa = "2348000055555"
    import hashlib
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    sid = "wa-" + hashlib.sha256(("session:" + wa).encode()).hexdigest()[:32]
    sess = await sessions.create_session()
    sess.session_id = sid
    await sessions.save_session(sess)

    port.sent.clear()
    await post(app, "optout1", wa, "unsubscribe")
    assert backend.opted_out is True
    assert await sessions.get_session(sid) is None
    assert any("opted out" in m.body.lower() for m in port.sent)
    assert agent.calls == 0
