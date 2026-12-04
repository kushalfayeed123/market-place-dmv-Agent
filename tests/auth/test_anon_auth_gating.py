"""Tests for anonymous-user auth gating.

Keyword heuristics supplement the LLM intent classifier so that:
  1. Anonymous users can ALWAYS search / browse / manage their cart.
  2. Anonymous users are ALWAYS prompted to sign in for authenticated actions.
  3. Sign-in / account-linking phrases always fire the sign-in gate, and tools
     not visible to the session role are never forwarded to the backend.
"""
import json
import os

import pytest

from gateway.agent import (
    Agent,
    _friendly_tool_error,
    _is_anon_safe_query,
    _is_how_to_query,
    _requires_auth_action,
)
from gateway.debug import DebugTracer
from gateway.session import Session
from mcp_server.backend_client import ToolError
from mcp_server.guards import ConfirmationGate
from schemas.components import ComponentName

HERE = os.path.dirname(__file__)
_PARENT = os.path.dirname(os.path.dirname(HERE))
SYSTEM_PROMPT = open(os.path.join(_PARENT, "prompts", "system.md"), encoding="utf-8").read()


class MisclassifyingModel:
    """Fake model whose classify returns a caller-supplied intent."""

    def __init__(self, classify_result):
        self._classify_result = classify_result
        self.calls = 0

    @property
    def provider_name(self):
        return "stub"

    @property
    def model_name(self):
        return "misclassifying-stub"

    async def stream(self, messages, tools, system_prompt, temperature=0.7, max_tokens=4096):
        yield {"type": "finish", "reason": "end_turn"}

    async def classify(self, message, system_prompt, valid_intents, temperature=0.0):
        return self._classify_result


class _SilentBackend:
    """A backend that records calls but never returns products."""

    def __init__(self):
        self.calls = 0

    async def call(self, method, path, *, token=None, params=None, path_params=None,
                   json_body=None, idempotency_key=None, correlation_id=None):
        self.calls += 1
        return {"items": []}


def _make_agent(classify_intent: str, classify_conf: float = 0.99):
    """Build an Agent with a FakeModel that misclassifies to the given intent."""
    model = MisclassifyingModel({
        "intent": classify_intent,
        "confidence": classify_conf,
        "reasoning": "stub",
        "error": None,
    })
    backend = _SilentBackend()
    return Agent(
        backend_client=backend,
        gate=ConfirmationGate(redis_client=None, namespace="agent"),
        model_backend=model,
        debug_tracer=DebugTracer(redis_client=None, namespace="agent", enabled=False),
        system_prompt=SYSTEM_PROMPT,
        vector_store=None,
        vector_namespace="agent",
    ), backend


def _get_components(events):
    """Extract component names from ui_directive events in *events*."""
    directives = [e.get("directive") for e in events if e.get("type") == "ui_directive"]
    return [d["component"] for d in directives if d]


# -- Keyword heuristic unit tests --

class TestAnonSafeQueryDetection:
    """Verify _is_anon_safe_query identifies search/browse/cart queries."""

    def test_search_query_detected(self):
        assert _is_anon_safe_query("search for shoes") is True
        assert _is_anon_safe_query("Find me a laptop") is True
        assert _is_anon_safe_query("show me products in electronics") is True

    def test_browsing_query_detected(self):
        assert _is_anon_safe_query("browse all categories") is True
        assert _is_anon_safe_query("what do you have?") is True
        assert _is_anon_safe_query("how many items are there") is True

    def test_cart_operation_detected(self):
        assert _is_anon_safe_query("add to cart") is True
        assert _is_anon_safe_query("add this to my cart") is True
        assert _is_anon_safe_query("view my cart") is True
        assert _is_anon_safe_query("remove from cart") is True

    def test_non_safe_query_returns_false(self):
        assert _is_anon_safe_query("buy this now") is False
        assert _is_anon_safe_query("checkout please") is False
        assert _is_anon_safe_query("process payment") is False


class TestRequiresAuthAction:
    """Verify _requires_auth_action identifies auth-requiring actions."""

    def test_buy_detected(self):
        assert _requires_auth_action("buy this phone") is True
        assert _requires_auth_action("I want to purchase this") is True

    def test_checkout_detected(self):
        assert _requires_auth_action("checkout please") is True
        assert _requires_auth_action("I want to checkout") is True

    def test_refund_detected(self):
        assert _requires_auth_action("refund this order") is True
        assert _requires_auth_action("I need a refund") is True

    def test_payment_detected(self):
        assert _requires_auth_action("pay for this") is True
        assert _requires_auth_action("process payment") is True

    def test_non_auth_query_returns_false(self):
        assert _requires_auth_action("search for shoes") is False
        assert _requires_auth_action("what is the price") is False
        assert _requires_auth_action("add to cart") is False


# -- How-to query detection tests --

class TestHowToQueryDetection:
    """Verify _is_how_to_query identifies process questions."""

    def test_how_to_checkout_detected(self):
        assert _is_how_to_query("how do I checkout") is True
        assert _is_how_to_query("how to use this site") is True
        assert _is_how_to_query("how can I return an item") is True

    def test_what_is_order_status_not_how_to(self):
        """'what is my order status' contains auth keyword 'order'
        and must NOT be matched as a how-to query."""
        assert _is_how_to_query("what is my order status") is False

    def test_imperative_command_not_how_to(self):
        assert _is_how_to_query("buy this phone") is False
        assert _is_how_to_query("checkout please") is False


# -- Agent-level auth gating tests --

class TestAnonymousAuthGating:
    """End-to-end tests of the agent turn loop for anonymous users.

    Uses MisclassifyingModel to simulate an LLM that gets intent
    classification WRONG -- keyword heuristics must correct it.
    """

    @pytest.mark.asyncio
    async def test_anonymous_search_not_blocked_when_model_says_action(self):
        """Search misclassified as 'action' must still be allowed for anonymous."""
        agent, _b = _make_agent("action")
        session = Session(session_id="anon-search", role=None)
        events = [ev async for ev in agent.run_turn(session, "search for red shoes")]
        assert ComponentName.SignInPrompt not in _get_components(events)

    @pytest.mark.asyncio
    async def test_anonymous_search_not_blocked_when_model_says_info(self):
        """Normal case: model correctly classifies search as 'info'."""
        agent, _b = _make_agent("info")
        session = Session(session_id="anon-search-ok", role=None)
        events = [ev async for ev in agent.run_turn(session, "search for red shoes")]
        assert ComponentName.SignInPrompt not in _get_components(events)

    @pytest.mark.asyncio
    async def test_anonymous_buy_prompted_when_model_says_info(self):
        """Buy misclassified as 'info' must still trigger SignInPrompt."""
        agent, _b = _make_agent("info")
        session = Session(session_id="anon-buy", role=None)
        events = [ev async for ev in agent.run_turn(session, "I want to buy this phone")]
        assert ComponentName.SignInPrompt in _get_components(events)

    @pytest.mark.asyncio
    async def test_anonymous_buy_prompted_when_model_says_action(self):
        """Normal case: model correctly classifies buy as 'action'."""
        agent, _b = _make_agent("action")
        session = Session(session_id="anon-buy-ok", role=None)
        events = [ev async for ev in agent.run_turn(session, "buy this phone")]
        assert ComponentName.SignInPrompt in _get_components(events)

    @pytest.mark.asyncio
    async def test_anonymous_add_to_cart_not_blocked_when_model_says_action(self):
        """add_to_cart is anon-safe -- must not be blocked even if model says 'action'."""
        agent, _b = _make_agent("action")
        session = Session(session_id="anon-cart", role=None)
        events = [ev async for ev in agent.run_turn(session, "add this to my cart")]
        assert ComponentName.SignInPrompt not in _get_components(events)

    @pytest.mark.asyncio
    async def test_anonymous_checkout_prompted_when_model_says_info(self):
        """checkout requires auth -- must trigger SignInPrompt even if model says 'info'."""
        agent, _b = _make_agent("info")
        session = Session(session_id="anon-checkout", role=None)
        events = [ev async for ev in agent.run_turn(session, "checkout please")]
        assert ComponentName.SignInPrompt in _get_components(events)
        prompt = next(
            event["directive"]
            for event in events
            if event.get("type") == "ui_directive"
            and event["directive"]["component"] == ComponentName.SignInPrompt
        )
        assert prompt["props"]["resume_message"] == "checkout please"

    @pytest.mark.asyncio
    async def test_anonymous_refund_prompted_when_model_says_info(self):
        """refund requires auth -- must trigger SignInPrompt even if model says 'info'."""
        agent, _b = _make_agent("info")
        session = Session(session_id="anon-refund", role=None)
        events = [ev async for ev in agent.run_turn(session, "refund this order")]
        assert ComponentName.SignInPrompt in _get_components(events)

    @pytest.mark.asyncio
    async def test_anonymous_order_status_prompted_when_model_says_info(self):
        """Order status is user-scoped -- must trigger SignInPrompt for anonymous."""
        agent, _b = _make_agent("info")
        session = Session(session_id="anon-order", role=None)
        events = [ev async for ev in agent.run_turn(session, "what is my order status")]
        assert ComponentName.SignInPrompt in _get_components(events)

    @pytest.mark.asyncio
    async def test_signed_in_user_not_blocked_even_for_actions(self):
        """A signed-in user (has token) must bypass the auth gate entirely."""
        agent, _b = _make_agent("action")
        session = Session(session_id="authed-action", role="buyer",
                          user_token="Bearer test-token-123")
        events = [ev async for ev in agent.run_turn(session, "buy this phone")]
        assert ComponentName.SignInPrompt not in _get_components(events)

    @pytest.mark.asyncio
    async def test_how_to_checkout_is_informational(self):
        """'How do I checkout?' is informational -- must NOT trigger SignInPrompt."""
        agent, _b = _make_agent("action")
        session = Session(session_id="howto-checkout", role=None)
        events = [ev async for ev in agent.run_turn(session, "how do I checkout")]
        assert ComponentName.SignInPrompt not in _get_components(events)


# -- Sign-in / link / store phrases must fire the gate even if the model says 'info' --

class TestSignInLinkPhrases:
    def test_sign_in_phrases_detected(self):
        assert _requires_auth_action("sign me in") is True
        assert _requires_auth_action("sign in") is True
        assert _requires_auth_action("log in please") is True
        assert _requires_auth_action("login") is True

    def test_link_and_store_phrases_detected(self):
        assert _requires_auth_action("I want to link my merchant account") is True
        assert _requires_auth_action("link my account") is True
        assert _requires_auth_action("open my store") is True
        assert _requires_auth_action("I want to become a merchant") is True
        assert _requires_auth_action("create a store") is True

    def test_how_to_sign_in_is_not_gated(self):
        """'how do I sign in' is a question, not an action — stays informational."""
        assert _is_how_to_query("how do I sign in") is True

    def test_unrelated_messages_not_gated(self):
        assert _requires_auth_action("show me red shoes") is False
        assert _requires_auth_action("what is the price of rice") is False

    @pytest.mark.asyncio
    async def test_sign_me_in_prompted_when_model_says_info(self):
        agent, _b = _make_agent("info")
        session = Session(session_id="anon-signme", role=None)
        events = [ev async for ev in agent.run_turn(session, "sign me in")]
        assert ComponentName.SignInPrompt in _get_components(events)

    @pytest.mark.asyncio
    async def test_link_merchant_account_prompted_when_model_says_info(self):
        agent, _b = _make_agent("info")
        session = Session(session_id="anon-link", role=None)
        events = [ev async for ev in agent.run_turn(session, "I want to link my merchant account")]
        assert ComponentName.SignInPrompt in _get_components(events)

    @pytest.mark.asyncio
    async def test_how_to_sign_in_not_gated_even_if_model_says_action(self):
        agent, _b = _make_agent("action")
        session = Session(session_id="howto-signin", role=None)
        events = [ev async for ev in agent.run_turn(session, "how do I sign in")]
        assert ComponentName.SignInPrompt not in _get_components(events)


# -- Role allowlist enforcement & error sanitisation --

class ToolCallingModel:
    """Emits one tool_call on the first stream; answers once tool results arrive."""

    def __init__(self, tool_name, args=None):
        self._tool = {
            "id": "call-1",
            "type": "function",
            "function": {"name": tool_name, "arguments": json.dumps(args or {})},
        }

    @property
    def provider_name(self):
        return "stub"

    @property
    def model_name(self):
        return "tool-calling-stub"

    async def stream(self, messages, tools, system_prompt, temperature=0.7, max_tokens=4096):
        if any(m.get("role") == "tool" for m in messages):
            yield {"type": "delta", "content": "ok"}
            yield {"type": "finish", "reason": "end_turn"}
        else:
            yield {"type": "tool_calls", "tool_calls": [self._tool]}
            yield {"type": "finish", "reason": "tool_calls"}

    async def classify(self, message, system_prompt, valid_intents, temperature=0.0):
        return {"intent": "info", "confidence": 0.99, "reasoning": "stub", "error": None}


class RecordingBackend:
    def __init__(self):
        self.calls = []

    async def call(self, method, path, *, token=None, params=None, path_params=None,
                   json_body=None, idempotency_key=None, correlation_id=None):
        self.calls.append((method, path))
        return {"items": []}


class UnauthorizedBackend:
    """Simulates the backend's 401 for an authed route with an expired token."""

    async def call(self, method, path, **kwargs):
        raise ToolError("Could not validate credentials", error_kind="unauthenticated", status_code=401)


def _make_tool_agent(model, backend):
    return Agent(
        backend_client=backend,
        gate=ConfirmationGate(redis_client=None, namespace="agent"),
        model_backend=model,
        debug_tracer=DebugTracer(redis_client=None, namespace="agent", enabled=False),
        system_prompt=SYSTEM_PROMPT,
        vector_store=None,
        vector_namespace="agent",
    )


class TestRoleAllowlistEnforcement:
    @pytest.mark.asyncio
    async def test_anonymous_profile_call_never_reaches_backend(self):
        """get_user_profile is not visible to anonymous sessions; even if the model
        emits it, the gateway must NOT call the backend (no 401, no leaked detail)."""
        model = ToolCallingModel("get_user_profile")
        backend = RecordingBackend()
        agent = _make_tool_agent(model, backend)
        session = Session(session_id="anon-profile-call", role=None)
        events = [ev async for ev in agent.run_turn(session, "hi there")]
        assert backend.calls == []
        errors = [e.get("error", "") for e in events if e.get("type") == "error"]
        assert all("Could not validate credentials" not in e for e in errors)

    @pytest.mark.asyncio
    async def test_unauthenticated_error_drops_stale_token_silently(self):
        """A 401 means the session token is stale: it must be dropped (so the
        sign-in gate fires next turn) and NO error event may leak raw backend
        detail to the user — sign-in is handled by the SignInPrompt gate."""
        model = ToolCallingModel("get_user_profile")
        agent = _make_tool_agent(model, UnauthorizedBackend())
        session = Session(session_id="expired-token", role="buyer", user_token="Bearer expired")
        events = [ev async for ev in agent.run_turn(session, "show my profile")]
        errs = [e["error"] for e in events if e.get("type") == "error"]
        assert all("Could not validate credentials" not in e for e in errs)
        # Stale credentials cleared -> next turn is anonymous -> gate fires
        assert session.user_token is None
        assert session.role is None
        assert session.user_id is None
        intent, _ = await agent._decide_intent("buy this phone", session)
        assert intent == "action"

    @pytest.mark.asyncio
    async def test_non_auth_error_still_yields_friendly_event_and_keeps_token(self):
        """Non-auth tool errors keep the friendly error event and do NOT clear
        the session token."""
        class FlakyBackend:
            async def call(self, method, path, **kwargs):
                raise ToolError("database is on fire", error_kind="backend_error", status_code=500)

        model = ToolCallingModel("get_user_profile")
        agent = _make_tool_agent(model, FlakyBackend())
        session = Session(session_id="flaky", role="buyer", user_token="Bearer ok")
        events = [ev async for ev in agent.run_turn(session, "show my profile")]
        errs = [e["error"] for e in events if e.get("type") == "error"]
        assert errs, "expected a friendly error event for non-auth failures"
        assert all("database is on fire" not in e for e in errs)
        assert session.user_token == "Bearer ok"

    def test_friendly_tool_error_mapping(self):
        user_text, model_text = _friendly_tool_error("unauthenticated")
        assert "sign in" in user_text.lower()
        assert "not signed in" in model_text.lower()
        generic_user, _ = _friendly_tool_error("unknown")
        assert "snag" in generic_user.lower()
