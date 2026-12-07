"""Meta WhatsApp Cloud API implementation of the WhatsAppPort.

Sends messages via POST https://graph.facebook.com/{version}/{phone_number_id}/messages
and reads media in two steps (GET /{media_id} -> url, then GET url with the
bearer token). All calls carry the system-user access token; it is never
logged or returned to callers.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from .port import (
    INTERACTIVE_BODY_LIMIT,
    MAX_BUTTONS,
    MAX_LIST_ROWS,
    Button,
    ListSection,
    WhatsAppPort,
    truncate_text,
)

logger = logging.getLogger("gateway.whatsapp.meta")

GRAPH_BASE = "https://graph.facebook.com"


class MetaWhatsAppClient(WhatsAppPort):
    def __init__(
        self,
        phone_number_id: str,
        access_token: str,
        graph_version: str = "v21.0",
        *,
        timeout: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._phone_number_id = phone_number_id
        self._token = access_token
        self._base = f"{GRAPH_BASE}/{graph_version}"
        self._client = httpx.AsyncClient(
            timeout=timeout,
            transport=transport,
            headers={"Authorization": f"Bearer {access_token}"},
        )

    async def close(self) -> None:
        await self._client.aclose()

    def _messages_url(self) -> str:
        return f"{self._base}/{self._phone_number_id}/messages"

    async def _post_message(self, payload: dict[str, Any]) -> str | None:
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            **payload,
        }
        resp = await self._client.post(self._messages_url(), json=payload)
        if resp.status_code >= 300:
            # Never log the token; the response body may echo request fields.
            # Return None instead of raising so provider failures never crash
            # the webhook handler — the adapter always returns 200 to Meta.
            logger.error("WA send failed: %s %s", resp.status_code, resp.text[:300])
            return None
        data = resp.json()
        return (data.get("messages") or [{}])[0].get("id", "")

    async def send_text(self, to: str, body: str, *, preview_url: bool = False) -> str:
        return await self._post_message(
            {
                "to": to,
                "type": "text",
                "text": {"body": truncate_text(body), "preview_url": preview_url},
            }
        )

    async def send_buttons(self, to: str, body: str, buttons: list[Button]) -> str:
        if not buttons:
            return await self.send_text(to, body)
        if len(buttons) > MAX_BUTTONS:
            raise ValueError(f"max {MAX_BUTTONS} buttons, got {len(buttons)}")
        return await self._post_message(
            {
                "to": to,
                "type": "interactive",
                "interactive": {
                    "type": "button",
                    "body": {"text": truncate_text(body, INTERACTIVE_BODY_LIMIT)},
                    "action": {
                        "buttons": [
                            {"type": "reply", "reply": {"id": b.id, "title": b.title}}
                            for b in buttons
                        ]
                    },
                },
            }
        )

    async def send_list(
        self, to: str, body: str, button_text: str, sections: list[ListSection]
    ) -> str:
        for section in sections:
            if len(section.rows) > MAX_LIST_ROWS:
                raise ValueError(f"max {MAX_LIST_ROWS} rows per section, got {len(section.rows)}")
        return await self._post_message(
            {
                "to": to,
                "type": "interactive",
                "interactive": {
                    "type": "list",
                    "body": {"text": truncate_text(body, INTERACTIVE_BODY_LIMIT)},
                    "action": {
                        "button": button_text[:20] or "Menu",
                        "sections": [
                            {
                                "title": s.title,
                                "rows": [
                                    # Omit "description" key when it is None so Meta
                                    # never sees an empty string it might reject.
                                    {k: v for k, v in (
                                        ("id", r.id), ("title", r.title),
                                        ("description", r.description),
                                    ) if not (k == "description" and v is None)}
                                    for r in s.rows
                                ],
                            }
                            for s in sections
                        ],
                    },
                },
            }
        )

    async def send_image(
        self, to: str, *, image_url: str | None = None, image_id: str | None = None, caption: str | None = None
    ) -> str:
        image: dict[str, str] = {}
        if image_id:
            image["id"] = image_id
        elif image_url:
            image["link"] = image_url
        else:
            raise ValueError("send_image requires image_url or image_id")
        payload: dict[str, Any] = {"to": to, "type": "image", "image": image}
        if caption:
            payload["image"]["caption"] = truncate_text(caption, 1024)
        return await self._post_message(payload)

    async def send_link_button(self, to: str, body: str, url: str, title: str) -> str:
        if not (url.startswith("https://") or url.startswith("http://")):
            raise ValueError(f"link button URL must be http(s): {url!r}")
        return await self._post_message(
            {
                "to": to,
                "type": "interactive",
                "interactive": {
                    "type": "cta_url",
                    "body": {"text": truncate_text(body, INTERACTIVE_BODY_LIMIT)},
                    "action": {
                        "name": "cta_url",
                        "parameters": {"display_text": title[:20], "url": url},
                    },
                },
            }
        )

    async def mark_read(self, message_id: str) -> None:
        resp = await self._client.post(
            self._messages_url(),
            json={
                "messaging_product": "whatsapp",
                "status": "read",
                "message_id": message_id,
            },
        )
        if resp.status_code >= 300:
            logger.warning("WA mark_read failed: %s", resp.status_code)

    async def fetch_media(self, media_id: str) -> tuple[bytes, str]:
        # Step 1: look up the media object to get its temporary URL.
        resp = await self._client.get(f"{self._base}/{media_id}")
        if resp.status_code >= 300:
            raise RuntimeError(f"WA media lookup failed with status {resp.status_code}")
        media_url = resp.json().get("url")
        if not media_url:
            raise RuntimeError("WA media lookup returned no url")
        # Step 2: download the bytes with the same bearer token.
        resp = await self._client.get(media_url)
        if resp.status_code >= 300:
            raise RuntimeError(f"WA media download failed with status {resp.status_code}")
        content_type = resp.headers.get("content-type", "application/octet-stream")
        return resp.content, content_type
