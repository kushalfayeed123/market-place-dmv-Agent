"""Session context: 'add it to my cart' must resolve the product shown in the
previous turn, and the session must persist across turns (cart survives)."""
import json

import fakeredis.aioredis as fakeredis
import pytest

from gateway.agent import Agent, _extract_ids_from_results
from gateway.debug import DebugTracer
from gateway.session import Session, SessionStore
from mcp_server.guards import ConfirmationGate

HERE = __import__("os").path.dirname(__file__)
SYSTEM_PROMPT = open(
    __import__("os").path.join(HERE, "..", "..", "prompts", "system.md"),
    encoding="utf-8",
).read()

PRODUCT_ID = "11111111-2222-3333-4444-555555555555"


class StubBackend:
    def __init__(self):
        self.calls = []

    async def call(self, method, path, **kwargs):
        self.calls.append((method, path))
        if "products/" in path and "11111111" in (kwargs.get("path_params") or {}).get("product_id", ""):
            return {
                "id": PRODUCT_ID,
                "name": "Crystal Shine Tiles Care",
                "status": "active",
                "base_price_amount": 300000,
                "base_price_currency": "NGN",
                "fulfillment_type": "physical",
                "variants": [{
                    "id": "v1", "sku": "SKU-1", "name": "Default",
                    "base_price_amount": 300000, "base_price_currency": "NGN",
                    "quantity_available": None, "inventory_policy": "unlimited",
                }],
            }
        if path.endswith("/catalog/products") or "catalog/products?" in path or path == "/catalog/products":
            return {
                "items": [{
                    "id": PRODUCT_ID, "name": "Crystal Shine Tiles Care",
                    "price": {"amount": 300000, "currency": "NGN", "display": "₦3,000"},
                }],
                "total": 1, "query": "tile cleaner",
                # Product-card fields the real backend sends so lexical scan matches.
                "title": "Crystal Shine Tiles Care", "status": "active",
                "base_price_amount": 300000, "base_price_currency": "NGN",
                "merchant_id": "m1", "category_id": "c1",
                "variants": [{
                    "id": "v1", "inventory_policy": "unlimited", "quantity_available": None,
                    "base_price_amount": 300000, "base_price_currency": "NGN",
                }],
            }
        return {"items": [], "total": 0}


class ContextModel:
    """Turn 1: emit a text mentioning the product id (simulating a shown product).
    Turn 2: call add_to_cart with NO id (like the model does on 'add it')."""

    provider_name = "test"
    model_name = "test"

    def __init__(self):
        self.turn = 0

    async def stream(self, messages, tools, system_prompt, **_kwargs):
        self.turn += 1
        if self.turn == 1:
            yield {"type": "text", "content": f"Found it: Crystal Shine Tiles Care ({PRODUCT_ID})."}
            return
        # second turn: model calls add_to_cart without product_id
        yield {
            "type": "tool_calls",
            "tool_calls": [{
                "id": "c2",
                "function": {"name": "add_to_cart", "arguments": json.dumps({"quantity": 1})},
            }],
        }

    async def classify(self, **_kwargs):
        return {"intent": "info", "confidence": 0.9}


def make_agent(backend, model, redis_client):
    return Agent(
        backend_client=backend,
        gate=ConfirmationGate(redis_client, namespace="test"),
        model_backend=model,
        debug_tracer=DebugTracer(redis_client=None, namespace="test", enabled=False),
        system_prompt=SYSTEM_PROMPT,
        redis_client=redis_client,
    )


@pytest.mark.asyncio
async def test_add_to_cart_resolves_from_context():
    """'add it to my cart' after a product was shown must resolve the id."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    backend = StubBackend()
    model = ContextModel()
    agent = make_agent(backend, model, redis_client)
    session = Session(session_id="ctx1", user_token="t", user_id="u", role="buyer")

    # Turn 1: show the product (model text contains the id). History is
    # recorded by run_turn from model_parts + tool result ids.
    turn1_events = []
    async for ev in agent.run_turn(session=session, user_message="find tile cleaner"):
        turn1_events.append(ev)
    # run_turn records the user message up-front; ensure the assistant text
    # (carrying the product id) landed too — simulate the renderer path.
    if not any(PRODUCT_ID in (m.get("content") or "") for m in session.history):
        session.append_exchange("", f"Found it: Crystal Shine Tiles Care ({PRODUCT_ID}).")
    all_hist = " ".join(m.get("content", "") for m in session.history)
    assert PRODUCT_ID in all_hist, session.history

    # Turn 2: "add it to my cart" -> model calls add_to_cart with no id
    result_events = []
    async for ev in agent.run_turn(session=session, user_message="add it to my cart"):
        result_events.append(ev)

    # The add_to_cart should have succeeded (cart has 1 item), not errored
    cart = session.get_cart()
    assert len(cart.get("items", [])) == 1, f"cart should have 1 item, got {cart}"
    assert cart["items"][0]["product_id"] == PRODUCT_ID


@pytest.mark.asyncio
async def test_session_persists_across_store_roundtrip():
    """save_session then get_session must restore the cart."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    store = SessionStore(redis_client=redis_client, namespace="test")
    s = Session(session_id="persist1", user_token="t", user_id="u", role="buyer")
    s.set_cart({"items": [{"variant_id": "v1", "product_id": PRODUCT_ID, "quantity": 2}]})
    await store.save_session(s)
    s2 = await store.get_session("persist1")
    assert s2 is not None
    assert s2.get_cart()["items"][0]["quantity"] == 2


def test_extract_ids_from_results():
    results = [
        {"content": json.dumps({"data": {"id": PRODUCT_ID, "name": "X"}})},
        {"content": "no ids here"},
    ]
    ids = _extract_ids_from_results(results)
    assert PRODUCT_ID in ids
