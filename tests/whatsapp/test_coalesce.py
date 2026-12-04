"""WhatsApp replies must be coalesced into one natural message, not fragments."""
import json

import fakeredis.aioredis as fakeredis
import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from gateway.session import SessionStore
from gateway.whatsapp.adapter import WhatsAppAdapter, _dedupe_key
from gateway.whatsapp.port import FakeWhatsAppClient
from tests.whatsapp.test_webhook import (
    FakeBackend,
    make_config,
    msg_payload,
    sign,
    SECRET,
)


class FragmentedAgent:
    """Agent that streams text in small deltas like a real LLM."""

    async def run_turn(self, session, user_message, confirmed_token=None):
        for frag in ["Hello!", " Welcome", " to the marketplace.", " How can", " I help you today?"]:
            yield {"type": "text", "content": frag}


def make_app(config, redis_client, port, agent):
    sessions = SessionStore(redis_client=redis_client, namespace="test")
    adapter = WhatsAppAdapter(
        config=config,
        redis_client=redis_client,
        sessions=sessions,
        agent=agent,
        port=port,
        backend_client=FakeBackend(lookup_found=True),
    )
    app = FastAPI()
    app.include_router(
        WhatsAppAdapter.build_router(
            config=config,
            redis_client=redis_client,
            sessions=sessions,
            agent=agent,
            backend_client=adapter.backend_client,
            port=port,
        )
    )
    return app


@pytest.mark.asyncio
async def test_text_events_coalesced_into_single_message():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, FragmentedAgent())
    body = msg_payload(msg_id="coal1", wa_id="2348000077777", body="Hi")
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        assert resp.status_code == 200
    # All text fragments must arrive as ONE WhatsApp message
    assert len(port.sent) == 1
    assert port.sent[0].kind == "text"
    assert port.sent[0].body == "Hello! Welcome to the marketplace. How can I help you today?"


class SignInPlusErrorAgent:
    """Emits a tool error AND a SignInPrompt — the error must not be glued
    onto the sign-in message shown to the user."""

    async def run_turn(self, session, user_message, confirmed_token=None):
        yield {"type": "error", "error": "Could not validate credentials"}
        yield {"type": "ui_directive", "directive": {
            "component": "SignInPrompt",
            "props": {"message": "You'll need to sign in to do that.", "resume_message": user_message},
            "correlation_id": session.session_id,
        }}


@pytest.mark.asyncio
async def test_error_text_not_glued_onto_sign_in_prompt():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, SignInPlusErrorAgent())
    body = msg_payload(msg_id="coal2", wa_id="2348000077778", body="I want to link my merchant account")
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        assert resp.status_code == 200
    text_bodies = [m.body for m in port.sent if m.kind == "text"]
    # No message may contain the raw backend 401 detail glued to anything.
    assert all("Could not validate credentials" not in b for b in text_bodies)
