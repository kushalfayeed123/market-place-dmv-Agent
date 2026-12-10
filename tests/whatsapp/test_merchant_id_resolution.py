"""Merchant-scoped tools must receive the correct merchant id.

The merchant id is the Merchant row id whose owner_user_id == the signed-in
user id — NOT the user id itself.  The agent must resolve it (from the session
cache or via GET /merchants/by-owner/{user_id}) before calling any
/stores/merchant/{merchant_id} or /merchants/{merchant_id}/... tool, and must
replace a bogus merchant_id (e.g. the user id passed by the model).
"""
import json

import fakeredis.aioredis as fakeredis
import pytest

from gateway.agent import Agent
from gateway.debug import DebugTracer
from gateway.session import Session
from mcp_server.guards import ConfirmationGate

HERE = __import__("os").path.dirname(__file__)
SYSTEM_PROMPT = open(
    __import__("os").path.join(HERE, "..", "..", "prompts", "system.md"),
    encoding="utf-8",
).read()

USER_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
MERCHANT_ID = "11111111-2222-3333-4444-555555555555"


class StubModel:
    provider_name = "test"
    model_name = "test"

    def __init__(self, tool_name, args):
        self._tool = tool_name
        self._args = args

    async def stream(self, messages, tools, system_prompt, **_kwargs):
        yield {
            "type": "tool_calls",
            "tool_calls": [{
                "id": "c1",
                "function": {"name": self._tool, "arguments": json.dumps(self._args)},
            }],
        }
        yield {"type": "text", "content": "done"}

    async def classify(self, **_kwargs):
        return {"intent": "info", "confidence": 0.9}


class StubBackend:
    """Records calls; /merchants/by-owner/{user_id} returns the merchant row."""

    def __init__(self):
        self.calls = []

    async def call(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        if "by-owner" in path:
            pp = (kwargs.get("path_params") or {}).get("user_id")
            assert pp == USER_ID, f"by-owner must use the user id, got {pp}"
            return {"id": MERCHANT_ID, "owner_user_id": USER_ID, "business_name": "Test Store"}
        if "stores/merchant" in path:
            return [{"id": "store-1", "merchant_id": MERCHANT_ID, "name": "Test Store"}]
        return {}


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


def merchant_session(**kw):
    s = Session(session_id="mtest", user_token="tok", user_id=USER_ID, role="merchant_owner")
    for k, v in kw.items():
        setattr(s, k, v)
    return s


@pytest.mark.asyncio
async def test_omitted_merchant_id_resolved_from_owner_lookup():
    """Model omits merchant_id -> agent resolves it via by-owner and calls
    /stores/merchant/{merchant_id} with the MERCHANT id, not the user id."""
    backend = StubBackend()
    agent = make_agent(backend, StubModel("get_store_by_merchant", {}))
    session = merchant_session()
    events = []
    async for ev in agent.run_turn(session=session, user_message="show my store"):
        events.append(ev)
    store_calls = [c for c in backend.calls if "stores/merchant" in c[1]]
    assert store_calls, f"expected a stores/merchant call, got {backend.calls}"
    mid = (store_calls[0][2].get("path_params") or {}).get("merchant_id")
    assert mid == MERCHANT_ID, f"merchant_id must be {MERCHANT_ID}, got {mid}"
    assert session.merchant_id == MERCHANT_ID, "resolved merchant id must be cached on the session"


@pytest.mark.asyncio
async def test_user_id_passed_as_merchant_id_is_replaced():
    """Model wrongly passes the USER id as merchant_id -> agent replaces it
    with the merchant id resolved from by-owner."""
    backend = StubBackend()
    agent = make_agent(backend, StubModel("get_store_by_merchant", {"merchant_id": USER_ID}))
    session = merchant_session()
    async for _ in agent.run_turn(session=session, user_message="my store"):
        pass
    store_calls = [c for c in backend.calls if "stores/merchant" in c[1]]
    assert store_calls
    mid = (store_calls[0][2].get("path_params") or {}).get("merchant_id")
    assert mid == MERCHANT_ID, f"user id leaked as merchant_id: {mid}"


@pytest.mark.asyncio
async def test_cached_merchant_id_used_without_extra_lookup():
    """If the session already caches merchant_id, no by-owner call is made."""
    backend = StubBackend()
    agent = make_agent(backend, StubModel("get_store_by_merchant", {}))
    session = merchant_session(merchant_id=MERCHANT_ID)
    async for _ in agent.run_turn(session=session, user_message="my store"):
        pass
    assert not any("by-owner" in c[1] for c in backend.calls), "should use cached merchant id"
    store_calls = [c for c in backend.calls if "stores/merchant" in c[1]]
    mid = (store_calls[0][2].get("path_params") or {}).get("merchant_id")
    assert mid == MERCHANT_ID


@pytest.mark.asyncio
async def test_get_merchant_by_owner_defaults_to_current_user():
    """get_merchant_by_owner with no args must use the signed-in user id."""
    backend = StubBackend()
    agent = make_agent(backend, StubModel("get_merchant_by_owner", {}))
    session = merchant_session()
    async for _ in agent.run_turn(session=session, user_message="who am I as merchant"):
        pass
    owner_calls = [c for c in backend.calls if "by-owner" in c[1]]
    assert owner_calls
    uid = (owner_calls[0][2].get("path_params") or {}).get("user_id")
    assert uid == USER_ID


@pytest.mark.asyncio
async def test_no_merchant_returns_friendly_error_not_user_id():
    """User with no merchant: tool must fail gracefully, never call the backend
    with the user id as merchant id."""
    class NoMerchantBackend(StubBackend):
        async def call(self, method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            if "by-owner" in path:
                from mcp_server.backend_client import ToolError
                raise ToolError("Merchant not found for this user", error_kind="not_found", status_code=404)
            return {}

    backend = NoMerchantBackend()
    agent = make_agent(backend, StubModel("get_store_by_merchant", {}))
    session = merchant_session()
    events = []
    async for ev in agent.run_turn(session=session, user_message="my store"):
        events.append(ev)
    store_calls = [c for c in backend.calls if "stores/merchant" in c[1]]
    assert not store_calls, "must NOT call /stores/merchant with a bogus id"
    # The turn should contain an error event, not a crash
    errors = [e for e in events if e.get("type") == "error"]
    assert errors, f"expected a friendly error event, got {events}"
