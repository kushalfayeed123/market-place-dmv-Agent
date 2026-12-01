"""Interactive button/list replies must be understood as real messages."""
import json

import fakeredis.aioredis as fakeredis
import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from gateway.session import SessionStore
from gateway.whatsapp.adapter import WhatsAppAdapter, _extract_user_message
from gateway.whatsapp.port import FakeWhatsAppClient
from tests.whatsapp.test_webhook import FakeBackend, make_config, sign


class EchoAgent:
    async def run_turn(self, session, user_message, confirmed_token=None):
        yield {"type": "text", "content": f"you said: {user_message}"}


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
    return app


def interactive_payload(msg_id, wa_id, itype, reply):
    return {
        "entry": [{"changes": [{"value": {"messages": [{
            "from": wa_id, "id": msg_id, "type": "interactive",
            "interactive": {"type": itype, itype: reply},
        }]}}]}]
    }


@pytest.mark.asyncio
async def test_button_reply_treated_as_message():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, EchoAgent(), FakeBackend(lookup_found=True))
    body = interactive_payload("btn1", "2348000044444", "button_reply", {"id": "checkout", "title": "Checkout"})
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        assert resp.status_code == 200
    # The agent should have received "Checkout", not "I didn't catch that."
    assert any("you said: Checkout" in m.body for m in port.sent), [m.body for m in port.sent]


@pytest.mark.asyncio
async def test_list_reply_treated_as_message():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    port = FakeWhatsAppClient()
    app = make_app(make_config(whatsapp_echo_mode=False), redis_client, port, EchoAgent(), FakeBackend(lookup_found=True))
    body = interactive_payload("lst1", "2348000033333", "list_reply", {"id": "prod-1", "title": "Crystal Shine Tiles Care"})
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": sign(body)}
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.post("/webhooks/whatsapp", content=json.dumps(body).encode(), headers=headers)
        assert resp.status_code == 200
    assert any("Crystal Shine Tiles Care" in m.body for m in port.sent), [m.body for m in port.sent]
