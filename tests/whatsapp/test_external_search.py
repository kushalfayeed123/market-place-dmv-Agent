"""M3b: external search — catalogue-first, location rule, tracked links, fallback text."""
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


class StubModel:
    provider_name = "test"
    model_name = "test"

    async def stream(self, **_kwargs):
        yield {"type": "text", "content": "ok"}

    async def classify(self, **_kwargs):
        return ("information", 0.9)


class StubBackend:
    """Records internal calls; returns canned referral batch."""

    def __init__(self):
        self.calls = []

    async def call(self, method, path, **kwargs):
        self.calls.append((method, path))
        if "external-referral/batch" in path:
            refs = kwargs.get("json_body", {}).get("referrals", [])
            return [
                {
                    "short_code": f"code{i}",
                    "tracked_url": f"https://api.test/r/code{i}",
                    "result_rank": i,
                }
                for i, _ in enumerate(refs)
            ]
        if "unmet-request" in path:
            return {"ok": True}
        return {}


def make_agent(backend):
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    return Agent(
        backend_client=backend,
        gate=ConfirmationGate(redis_client, namespace="test"),
        model_backend=StubModel(),
        debug_tracer=DebugTracer(redis_client=None, namespace="test", enabled=False),
        system_prompt=SYSTEM_PROMPT,
        redis_client=redis_client,
    )


@pytest.mark.asyncio
async def test_external_search_requires_location(monkeypatch):
    """Rule 13: no location -> the tool must refuse, not guess."""
    agent = make_agent(StubBackend())
    session = Session(session_id="s1", user_token=None, user_id="u1", role="buyer")
    result = await agent._exec_external_search({"query": "flux capacitor"}, session)
    assert result.get("error") == "location_required"
    assert result["items"] == []


@pytest.mark.asyncio
async def test_external_search_returns_tracked_results(monkeypatch):
    """With a location, the search returns normalised results with tracked URLs."""
    fake_results = [
        ExternalResult(
            store_name="Jumia",
            store_domain="jumia.com.ng",
            product_title="Flux Capacitor",
            target_url="https://jumia.com.ng/flux",
            price_text="₦5,000,000",
            snippet="Great Scott!",
            local=True,
        ),
        ExternalResult(
            store_name="Konga",
            store_domain="konga.com",
            product_title="Flux Capacitor Deluxe",
            target_url="https://konga.com/flux",
            price_text=None,
            local=True,
        ),
        # duplicate domain — should be deduped
        ExternalResult(
            store_name="Jumia Alt",
            store_domain="jumia.com.ng",
            product_title="Another",
            target_url="https://jumia.com.ng/other",
            local=True,
        ),
    ]
    monkeypatch.setattr(
        "gateway.agent._fake_search_client",
        lambda: FakeSearchClient(results=fake_results),
    )
    # Force the fake path (no SEARCH_API_KEY)
    monkeypatch.delenv("SEARCH_API_KEY", raising=False)

    backend = StubBackend()
    agent = make_agent(backend)
    session = Session(session_id="s2", user_token=None, user_id="u2", role="buyer")
    result = await agent._exec_external_search(
        {"query": "flux capacitor", "location": "Lagos", "limit": 5}, session
    )
    assert result["count"] == 2  # deduped
    assert result["items"][0]["store_domain"] == "jumia.com.ng"
    assert result["items"][0]["tracked_url"] == "https://api.test/r/code0"
    assert result["items"][1]["tracked_url"] == "https://api.test/r/code1"
    assert result["disclosure"].startswith("These sellers are outside Markto")
    # unmet-request logged
    assert any("unmet-request" in p for _, p in backend.calls)


@pytest.mark.asyncio
async def test_external_search_directive_props(monkeypatch):
    """The directive for search_external_stores carries results + disclosure."""
    fake_results = [
        ExternalResult(
            store_name="Jumia",
            store_domain="jumia.com.ng",
            product_title="Thing",
            target_url="https://jumia.com.ng/t",
            local=True,
        )
    ]
    monkeypatch.setattr(
        "gateway.agent._fake_search_client",
        lambda: FakeSearchClient(results=fake_results),
    )
    monkeypatch.delenv("SEARCH_API_KEY", raising=False)

    agent = make_agent(StubBackend())
    session = Session(session_id="s3", user_token=None, user_id="u3", role="buyer")
    result = await agent._exec_external_search(
        {"query": "thing", "location": "Abuja"}, session
    )
    # Simulate the _result_to_directive path
    directive = agent._result_to_directive(
        "search_external_stores", {"data": result}, "s3"
    )
    assert directive is not None
    assert directive["component"] == "ExternalStoreResults"
    props = directive["props"]
    assert isinstance(props["results"], list) and len(props["results"]) == 1
    assert "outside Markto" in props["disclosure"]


@pytest.mark.asyncio
async def test_result_to_text_external_search(monkeypatch):
    """Fallback text mentions outside-Markto disclosure."""
    from gateway.agent import _result_to_text

    text = _result_to_text(
        "search_external_stores",
        {"data": {"items": [{"store_name": "X"}], "query": "flux"}},
    )
    assert "outside Markto" in text
    assert "flux" in text

    text2 = _result_to_text(
        "search_external_stores", {"data": {"error": "location_required"}}
    )
    assert "city or area" in text2
