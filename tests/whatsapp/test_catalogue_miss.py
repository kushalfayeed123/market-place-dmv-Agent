"""M3b: catalogue-miss auto-follow-up — the agent must call search_external_stores
when semantic_search returns zero products."""
import json
import os

import fakeredis.aioredis as fakeredis
import pytest

from gateway.agent import Agent
from gateway.debug import DebugTracer
from gateway.session import Session
from mcp_server.guards import ConfirmationGate
from gateway.whatsapp.search_port import ExternalResult, FakeSearchClient

HERE = os.path.dirname(__file__)
SYSTEM_PROMPT = open(
    os.path.join(HERE, "..", "..", "prompts", "system.md"),
    encoding="utf-8",
).read()


class FakeModel:
    """Model that first calls semantic_search, then reacts to tool results."""

    provider_name = "test"
    model_name = "test"

    def __init__(self):
        self.turn = 0

    async def stream(self, messages, tools, system_prompt, **_kwargs):
        self.turn += 1
        # First turn: emit a semantic_search tool call
        if self.turn == 1:
            yield {
                "type": "tool_calls",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "semantic_search",
                            "arguments": json.dumps({"query": "rice and beans", "top_k": 5}),
                        },
                    }
                ],
            }
            return
        # Subsequent turns: just emit text
        yield {"type": "text", "content": "Here are external stores."}

    async def classify(self, **_kwargs):
        return {"intent": "info", "confidence": 0.9}


class StubBackend:
    def __init__(self):
        self.calls = []

    async def call(self, method, path, **kwargs):
        self.calls.append((method, path))
        if "external-referral/batch" in path:
            refs = kwargs.get("json_body", {}).get("referrals", [])
            return [
                {"short_code": f"c{i}", "tracked_url": f"https://api.test/r/c{i}", "result_rank": i}
                for i, _ in enumerate(refs)
            ]
        if "unmet-request" in path:
            return {"ok": True}
        # Catalog search returns empty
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
async def test_catalogue_miss_triggers_external_search(monkeypatch):
    """semantic_search returns no products -> agent must call
    search_external_stores automatically and emit ExternalStoreResults."""
    fake_results = [
        ExternalResult(
            store_name="Jumia",
            store_domain="jumia.com.ng",
            product_title="Rice and Beans",
            target_url="https://jumia.com.ng/rice",
            price_text="₦5,000",
            local=True,
        )
    ]
    monkeypatch.setattr(
        "gateway.agent._fake_search_client",
        lambda: FakeSearchClient(results=fake_results),
    )
    monkeypatch.delenv("SEARCH_API_KEY", raising=False)

    backend = StubBackend()
    model = FakeModel()
    agent = make_agent(backend, model)
    session = Session(session_id="miss1", user_token=None, user_id="u1", role="buyer")
    session.search_location = "Lagos"  # user already provided a location

    events = []
    async for ev in agent.run_turn(session=session, user_message="rice and beans"):
        events.append(ev)

    # Should have emitted an ExternalStoreResults directive
    directives = [e for e in events if e.get("type") == "ui_directive"]
    ext = [d for d in directives if d["directive"].get("component") == "ExternalStoreResults"]
    assert ext, f"Expected ExternalStoreResults directive, got: {[d['directive'].get('component') for d in directives]}"
    props = ext[0]["directive"]["props"]
    assert len(props["results"]) == 1
    assert props["results"][0]["store_domain"] == "jumia.com.ng"


@pytest.mark.asyncio
async def test_catalogue_miss_without_location_asks_user(monkeypatch):
    """No location in session -> the agent should be told to ask the user,
    NOT call search_external_stores."""
    monkeypatch.delenv("SEARCH_API_KEY", raising=False)
    backend = StubBackend()
    model = FakeModel()
    agent = make_agent(backend, model)
    session = Session(session_id="miss2", user_token=None, user_id="u2", role="buyer")
    # no search_location set

    events = []
    async for ev in agent.run_turn(session=session, user_message="rice and beans"):
        events.append(ev)

    # No ExternalStoreResults directive should be emitted (no location)
    directives = [e for e in events if e.get("type") == "ui_directive"]
    ext = [d for d in directives if d["directive"].get("component") == "ExternalStoreResults"]
    assert not ext, "Should not emit ExternalStoreResults without a location"
