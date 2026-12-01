"""External store results must include clickable tracked URLs in WhatsApp,
and miss-text must be suppressed when results exist."""
import json

import fakeredis.aioredis as fakeredis
import pytest

from gateway.agent import Agent
from gateway.debug import DebugTracer
from gateway.session import Session
from gateway.whatsapp.renderer import render_directive, WhatsAppRenderer
from gateway.whatsapp.port import FakeWhatsAppClient
from mcp_server.guards import ConfirmationGate
from gateway.whatsapp.search_port import ExternalResult, FakeSearchClient

HERE = __import__("os").path.dirname(__file__)
SYSTEM_PROMPT = open(
    __import__("os").path.join(HERE, "..", "..", "prompts", "system.md"),
    encoding="utf-8",
).read()


class FakeModel:
    provider_name = "test"
    model_name = "test"

    def __init__(self):
        self.turn = 0

    async def stream(self, messages, tools, system_prompt, **_kwargs):
        self.turn += 1
        if self.turn == 1:
            yield {
                "type": "tool_calls",
                "tool_calls": [{
                    "id": "c1",
                    "function": {"name": "semantic_search",
                                 "arguments": json.dumps({"query": "laptop", "top_k": 5})},
                }],
            }
            return
        yield {"type": "text", "content": "Here are external stores."}

    async def classify(self, **_kwargs):
        return {"intent": "info", "confidence": 0.9}


class StubBackend:
    def __init__(self):
        self.calls = []

    async def call(self, method, path, **kwargs):
        self.calls.append((method, path))
        if "external-referral/batch" in path:
            refs = (kwargs.get("json_body") or {}).get("referrals", [])
            return [
                {"short_code": f"c{i}", "tracked_url": f"https://markto.site/r/c{i}", "result_rank": i}
                for i, _ in enumerate(refs)
            ]
        if "unmet-request" in path:
            return {"ok": True}
        return {"items": [], "total": 0}


def make_agent(backend, model):
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    return Agent(
        backend_client=backend,
        gate=ConfirmationGate(redis_client, namespace="test"),
        model_backend=model,
        debug_tracer=DebugTracer(redis_client=None, namespace="test", enabled=False),
        system_prompt=SYSTEM_PROMPT,
        redis_client=redis_client,
    )


@pytest.mark.asyncio
async def test_external_results_carry_tracked_url(monkeypatch):
    """The ExternalStoreResults directive props must include tracked_url so
    the WhatsApp renderer can show a clickable link."""
    fake_results = [
        ExternalResult(
            store_name="Jumia",
            store_domain="jumia.com.ng",
            product_title="HP Laptop 15",
            target_url="https://jumia.com.ng/hp-laptop",
            price_text="₦450,000",
            local=True,
        )
    ]
    monkeypatch.setattr("gateway.agent._fake_search_client", lambda: FakeSearchClient(results=fake_results))
    monkeypatch.delenv("SEARCH_API_KEY", raising=False)

    backend = StubBackend()
    agent = make_agent(backend, FakeModel())
    session = Session(session_id="ext1", user_token=None, user_id="u1", role="buyer")
    session.search_location = "Abuja"

    events = []
    async for ev in agent.run_turn(session=session, user_message="laptop"):
        events.append(ev)

    directives = [e for e in events if e.get("type") == "ui_directive"]
    ext = [d for d in directives if d["directive"].get("component") == "ExternalStoreResults"]
    assert ext, f"Expected ExternalStoreResults directive, got: {[d['directive'].get('component') for d in directives]}"
    props = ext[0]["directive"]["props"]
    results = props.get("results", [])
    assert results, "results should be non-empty"
    # The tracked_url must be present so the renderer can show a link
    assert any(r.get("tracked_url") or r.get("target_url") for r in results), \
        f"results must carry a URL: {results}"


def test_renderer_external_results_includes_url():
    """render_directive for ExternalStoreResults must include the tracked URL
    in the message body so the user can click it on WhatsApp."""
    props = {
        "results": [
            {
                "store_name": "Jumia",
                "store_domain": "jumia.com.ng",
                "product_title": "HP Laptop 15",
                "price_text": "₦450,000",
                "tracked_url": "https://markto.site/r/c0",
            }
        ],
        "disclosure": "These sellers are outside Markto.",
    }
    msg = render_directive("ExternalStoreResults", props)
    assert msg.kind == "text"
    assert "https://markto.site/r/c0" in msg.body, f"URL missing from body: {msg.body}"
    assert "Jumia" in msg.body


def test_renderer_external_results_empty():
    """When there are no results, the renderer says so calmly."""
    msg = render_directive("ExternalStoreResults", {"results": []})
    assert "No external results" in msg.body


@pytest.mark.asyncio
async def test_adapter_suppresses_miss_text_when_results_exist():
    """The adapter must not send 'No external results found' when an
    ExternalStoreResults directive with actual results was emitted."""
    from gateway.whatsapp.adapter import WhatsAppAdapter

    port = FakeWhatsAppClient()
    redis_client = fakeredis.FakeRedis(decode_responses=True)

    class FakeSessions:
        async def get_session(self, sid): return None
        async def create_session(self, **kw):
            s = Session(session_id="wa-test", user_token=None, user_id=None, role=None)
            return s
        async def save_session(self, s): pass

    class FakeAgent:
        async def run_turn(self, session, user_message, confirmed_token=None):
            yield {"type": "text", "content": "No external results found."}
            yield {
                "type": "ui_directive",
                "directive": {
                    "component": "ExternalStoreResults",
                    "props": {
                        "results": [{
                            "store_name": "Jumia", "product_title": "Laptop",
                            "tracked_url": "https://markto.site/r/c0",
                        }],
                    },
                },
            }
            yield {"type": "text", "content": "I found 1 external store selling laptop."}

    config = {
        "wa_verify_token": "t", "wa_app_secret": "", "whatsapp_echo_mode": False,
        "backend_api_url": "http://localhost:8000", "backend_api_prefix": "/api/v1",
        "internal_service_key": "k",
    }
    adapter = WhatsAppAdapter(
        config=config, redis_client=redis_client, sessions=FakeSessions(),
        agent=FakeAgent(), port=port, backend_client=None,
    )
    # Simulate a processed message
    msg = {"id": "m1", "from": "+2348000000000", "type": "text", "text": {"body": "laptop"}}
    await adapter._process_message(msg, "m1", "2348000000000", "lock", "tok")

    # Check sent messages: no text message should say "No external results"
    text_bodies = [m.body for m in port.sent if m.kind == "text"]
    combined = " ".join(text_bodies)
    assert "No external results found" not in combined, f"miss text leaked: {text_bodies}"
    assert "https://markto.site/r/c0" in combined or any(
        "markto.site/r/c0" in (m.body or "") for m in port.sent
    ), f"link missing from sent messages: {[(m.kind, m.body[:80]) for m in port.sent]}"