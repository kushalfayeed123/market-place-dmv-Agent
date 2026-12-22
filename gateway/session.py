"""Session management: per-user session state stored in Redis.

Holds the user's backend token (never shown to the model), identity, the turn counter,
the session cart (the backend has no cart resource yet) and a short conversation history
so follow-ups such as 'add the second one' work.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import redis.asyncio as redis

HISTORY_LIMIT = 12  # messages kept (user + assistant text only)


class Session:
    def __init__(
        self,
        session_id: str,
        user_token: str | None = None,
        user_id: str | None = None,
        role: str | None = None,
    ):
        self.session_id = session_id
        self.user_token = user_token
        self.user_id = user_id
        self.role = role
        # Merchant id resolved from Merchant.owner_user_id == user_id.  Cached so
        # merchant-scoped tools never receive a wrong/guessed merchant id.
        self.merchant_id: str | None = None
        self.turn_counter: int = 0
        self._cart: dict = {"items": []}
        self.history: list[dict[str, str]] = []
        self.pending_confirmation: dict[str, Any] | None = None
        # Per-user "search location" slot (design rule 13): set only from
        # something the user said/shared or a saved value they agreed to keep.
        # Never inferred from phone, IP, profile, or delivery address.
        self.search_location: str | None = None
        # WhatsApp phone number for this session (set by the channel adapter).
        # Used to prefill buyer_phone at checkout — never shown to the model.
        self.wa_id: str | None = None
        # Latest inbound WhatsApp media (image/audio/document) descriptor —
        # set by the adapter so the agent's product-creation flow can fetch and
        # upload it.  Never sent to the model as raw bytes; only the descriptor.
        self.inbound_media: dict | None = None
        # Merchant product-creation draft awaiting approval/editing, produced by
        # suggest_product_from_image.  Shape: {suggestion..., status, image_ref}.
        self.pending_product_draft: dict | None = None
        # Last text we sent to the user (used to avoid repeating identical replies).
        self._last_sent_text: str | None = None

    @property
    def token(self) -> str | None:
        """Never surfaces in model messages or directive props."""
        return self.user_token

    def next_turn(self) -> int:
        self.turn_counter += 1
        return self.turn_counter

    @property
    def current_turn_id(self) -> int:
        return self.turn_counter

    # cart
    def get_cart(self) -> dict:
        return self._cart

    def set_cart(self, cart: dict) -> None:
        self._cart = cart

    def clear_cart(self) -> None:
        self._cart = {"items": []}

    # history
    def append_exchange(self, user_text: str, assistant_text: str) -> None:
        if user_text:
            self.history.append({"role": "user", "content": user_text[:1000]})
        if assistant_text:
            self.history.append({"role": "assistant", "content": assistant_text[:1000]})
        self.history = self.history[-HISTORY_LIMIT:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_token": self.user_token,
            "user_id": self.user_id,
            "role": self.role,
            "merchant_id": self.merchant_id,
            "turn_counter": self.turn_counter,
            "cart": self._cart,
            "history": self.history,
            "pending_confirmation": self.pending_confirmation,
            "search_location": self.search_location,
            "wa_id": self.wa_id,
            "inbound_media": self.inbound_media,
            "pending_product_draft": self.pending_product_draft,
            "last_sent_text": self._last_sent_text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Session:
        s = cls(
            session_id=data["session_id"],
            user_token=data.get("user_token"),
            user_id=data.get("user_id"),
            role=data.get("role"),
        )
        s.merchant_id = data.get("merchant_id")
        s.turn_counter = data.get("turn_counter", 0)
        s._cart = data.get("cart", {"items": []})
        s.history = list(data.get("history", []))[-HISTORY_LIMIT:]
        s.pending_confirmation = data.get("pending_confirmation")
        s.search_location = data.get("search_location")
        s.wa_id = data.get("wa_id")
        s.inbound_media = data.get("inbound_media")
        s.pending_product_draft = data.get("pending_product_draft")
        s._last_sent_text = data.get("last_sent_text")
        return s


class SessionStore:
    """Redis-backed session store. The TTL is refreshed on every read and write."""

    def __init__(self, redis_client: redis.Redis, namespace: str = "agent", ttl: int = 7 * 24 * 3600):
        self._redis = redis_client
        self._ns = namespace
        self._ttl = ttl

    def _key(self, session_id: str) -> str:
        return f"{self._ns}:session:{session_id}"

    async def create_session(
        self, user_token: str | None = None, user_id: str | None = None, role: str | None = None
    ) -> Session:
        session = Session(session_id=uuid.uuid4().hex, user_token=user_token, user_id=user_id, role=role)
        await self._save(session)
        return session

    async def get_session(self, session_id: str) -> Session | None:
        key = self._key(session_id)
        data = await self._redis.get(key)
        if data is None:
            return None
        try:
            session = Session.from_dict(json.loads(data))
        except (json.JSONDecodeError, KeyError):
            return None
        await self._redis.expire(key, self._ttl)
        return session

    async def save_session(self, session: Session) -> None:
        await self._save(session)

    async def _save(self, session: Session) -> None:
        await self._redis.setex(self._key(session.session_id), self._ttl, json.dumps(session.to_dict()))

    async def delete_session(self, session_id: str) -> None:
        await self._redis.delete(self._key(session_id))
