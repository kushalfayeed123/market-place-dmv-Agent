"""M1: WhatsApp webhook handshake, signature verification, dedupe, echo mode.

No live Meta/model/Redis calls: fakeredis + FakeWhatsAppClient + a stub agent.
"""
import hashlib
import hmac
import json

import fakeredis.aioredis as fakeredis
import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from gateway.session import Session, SessionStore
from gateway.whatsapp.adapter import WhatsAppAdapter, _dedupe_key
from gateway.whatsapp.port import FakeWhatsAppClient

SECRET = "test_app_secret"
VERIFY = "test_verify_token"


class StubAgent:
    """Minimal agent: run_turn yields one text event echoing the input."""

    async def run_turn(self, session, user_message, confirmed_token=None):
        yield {"type": "text", "content": f"agent says: {user_message}"}


def make_config(**over):
    cfg = {
        "wa_verify_token": VERIFY,
        "wa_app_secret": SECRET,
        "wa_phone_number_id": "111",
        "wa_access_token": "token",
        "wa_graph_version": "v21.0",
        "whatsapp_enabled": True,
        "whatsapp_echo_mode": False,
        "internal_service_key": "svc",
        "public_redirect_base_url": "https://api.example",
        "backend_api_url": "http://backend.invalid",  # unreachable in tests
        "backend_api_prefix": "/api/v1",
    }
    cfg.update(over)
    return cfg


class FakeBackend:
    """Stand-in for BackendClient; records calls, returns canned responses.

    ``register_conflict`` makes register raise a 409-style ToolError so tests
    can exercise the OTP-linking path.  ``otp_code`` is the code the fake
    email-code/verify endpoint accepts.
    """

    def __init__(self, lookup_found=False, register_conflict=False, otp_code="123456"):
        self.calls = []
        self.lookup_found = lookup_found
        self.register_conflict = register_conflict
        self.otp_code = otp_code
        self.otp_sent_for = None  # (wa_id, email) the code was sent to
        self.linked = False
        self.forgotten = False
        self.opted_out = False

    async def call(self, method, path, **kwargs):
        from mcp_server.backend_client import ToolError

        self.calls.append((method, path, kwargs))
        if "identity/lookup" in path:
            if self.lookup_found:
                return {"found": True, "user_id": "u1", "role": "buyer", "opted_out": self.opted_out}
            return {"found": False}
        if "register" in path:
            if self.register_conflict:
                raise ToolError("Conflict", error_kind="conflict", status_code=409)
            return {"user_id": "u-new", "created": True}
        if "email-code/send" in path:
            body = kwargs.get("json_body") or {}
            self.otp_sent_for = (body.get("wa_id"), body.get("email"))
            return {"ok": True}
        if "forget" in path:
            self.forgotten = True
            self.lookup_found = False  # identity deleted
            return {"ok": True, "forgotten": True}
        if "opt-out" in path:
            self.opted_out = True
            return {"ok": True, "opted_out": True}
        if "opt-in" in path:
            self.opted_out = False
            return {"ok": True, "opted_out": False}
        if "email-code/verify" in path:
            body = kwargs.get("json_body") or {}
            if body.get("code") == self.otp_code and body.get("email") == (self.otp_sent_for or (None, None))[1]:
                self.linked = True
                self.lookup_found = True  # after linking, identity lookup finds the user
                return {"ok": True}
            return {"ok": False, "detail": "Code does not match"}
        if "session-token" in path:
            if self.lookup_found or not self.register_conflict:
                return {"access_token": "tok-123", "expires_in": 900, "user_id": "u-new", "role": "buyer"}
            # Not linked yet — 404
            raise ToolError("Not found", error_kind="not_found", status_code=404)
        return {}


def make_app(config, redis_client, port, backend=None):
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    adapter = WhatsAppAdapter(
        config=config,
        redis_client=redis_client,
        sessions=sessions,
        agent=StubAgent(),
        port=port,
        backend_client=backend or FakeBackend(),
    )
    app = FastAPI()
    app.include_router(
        WhatsAppAdapter.build_router(
            config=config,
            redis_client=redis_client,
            sessions=sessions,
            agent=adapter.agent,
            backend_client=adapter.backend_client,
            port=port,
        )
    )
    return app


def msg_payload(msg_id="wamid.1", wa_id="2348000000000", body="hello"):
    return {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "from": wa_id,
                                    "id": msg_id,
                                    "type": "text",
                                    "text": {"body": body},
                                }
                            ]
                        }
                    }
                ]
            }
        ]
    }


def sign(body: dict, secret=SECRET) -> str:
    raw = json.dumps(body).encode()
    return "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()


@pytest.mark.asyncio
async def test_get_handshake_ok_and_forbidden():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(), redis_client, port)
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        ok = await c.get(
            "/webhooks/whatsapp",
            params={"hub.mode": "subscribe", "hub.verify_token": VERIFY, "hub.challenge": "chal-123"},
        )
        assert ok.status_code == 200 and ok.text == "chal-123"
        bad = await c.get(
            "/webhooks/whatsapp",
            params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "x"},
        )
        assert bad.status_code == 403


@pytest.mark.asyncio
async def test_post_bad_signature_401():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(), redis_client, port)
    body = msg_payload()
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post(
            "/webhooks/whatsapp",
            content=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=bad"},
        )
        assert resp.status_code == 401
        assert port.sent == []  # nothing sent


@pytest.mark.asyncio
async def test_post_valid_signature_echo_mode_sends_one_reply():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(whatsapp_echo_mode=True), redis_client, port)
    body = msg_payload(msg_id="m1")
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post(
            "/webhooks/whatsapp",
            content=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)},
        )
        assert resp.status_code == 200
    assert len(port.sent) == 1
    assert port.sent[0].kind == "text"
    assert port.sent[0].body == "Echo: hello"
    assert port.sent[0].to == "2348000000000"


@pytest.mark.asyncio
async def test_replayed_message_produces_one_reply():
    """Same message id twice → dedupe → exactly one reply."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(whatsapp_echo_mode=True), redis_client, port)
    body = msg_payload(msg_id="dup1")
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r1 = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        r2 = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        assert r1.status_code == 200 and r2.status_code == 200
    assert len(port.sent) == 1  # second was deduped
    assert await redis_client.exists(_dedupe_key("dup1"))


@pytest.mark.asyncio
async def test_agent_turn_text_sent_when_known_identity():
    """A wa_id that the backend resolves to a user skips onboarding and runs
    the agent turn directly."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    backend = FakeBackend(lookup_found=True)
    app = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, backend=backend)
    body = msg_payload(msg_id="m2", body="hi there")
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        assert resp.status_code == 200
    assert len(port.sent) == 1
    assert port.sent[0].body == "agent says: hi there"


@pytest.mark.asyncio
async def test_unknown_identity_browses_anonymously():
    """Unknown wa_id -> user can browse anonymously; onboarding only starts
    when the agent emits a SignInPrompt (e.g. at checkout)."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    backend = FakeBackend(lookup_found=False)
    app = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, backend=backend)
    body = msg_payload(msg_id="m3-anon", wa_id="2348000088888", body="hello")
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        assert resp.status_code == 200
    # Agent turn ran (StubAgent echoes), no onboarding prompt
    assert len(port.sent) == 1
    assert port.sent[0].body == "agent says: hello"


@pytest.mark.asyncio
async def test_malformed_payload_acks_200():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(), redis_client, port)
    body = {"entry": []}
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        assert resp.status_code == 200
    assert port.sent == []
