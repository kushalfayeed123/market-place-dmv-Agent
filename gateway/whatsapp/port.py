"""Provider-neutral WhatsApp port.

The channel adapter talks to WhatsApp exclusively through this interface so a
second provider (e.g. Twilio) can be added later without touching agent code.

Limits enforced here (Meta Cloud API): text <= 4096 chars, reply buttons max 3
with titles <= 20 chars, list messages max 10 rows per section (title <= 24,
description <= 72), one call-to-action URL button per message.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

MAX_TEXT_LENGTH = 4096
# Interactive message bodies (buttons, lists, CTA) are capped at 1024 by Meta,
# not 4096 — only plain text messages get the full 4096.
INTERACTIVE_BODY_LIMIT = 1024
MAX_BUTTONS = 3
MAX_BUTTON_TITLE = 20
MAX_LIST_ROWS = 10
MAX_ROW_TITLE = 24
MAX_ROW_DESCRIPTION = 72


@dataclass(frozen=True)
class Button:
    id: str
    title: str

    def __post_init__(self):
        if len(self.title) > MAX_BUTTON_TITLE:
            raise ValueError(f"button title too long ({len(self.title)} > {MAX_BUTTON_TITLE}): {self.title!r}")


@dataclass(frozen=True)
class ListRow:
    id: str
    title: str
    description: str | None = None  # None = omit the key (Meta can reject empty "")

    def __post_init__(self):
        if len(self.title) > MAX_ROW_TITLE:
            raise ValueError(f"row title too long ({len(self.title)} > {MAX_ROW_TITLE})")
        if self.description is not None and len(self.description) > MAX_ROW_DESCRIPTION:
            raise ValueError(f"row description too long ({len(self.description)} > {MAX_ROW_DESCRIPTION})")


@dataclass(frozen=True)
class ListSection:
    title: str
    rows: list[ListRow]


@dataclass
class SentMessage:
    """Record of one outbound message, kept by the fake and useful in logs."""

    to: str
    kind: str  # text | buttons | list | image | link
    body: str
    buttons: list[Button] = field(default_factory=list)
    sections: list[ListSection] = field(default_factory=list)
    url: str | None = None
    image_url: str | None = None
    caption: str | None = None
    provider_message_id: str | None = None


class WhatsAppPort(abc.ABC):
    """Everything the adapter needs from a WhatsApp provider."""

    @abc.abstractmethod
    async def send_text(self, to: str, body: str, *, preview_url: bool = False) -> str:
        """Send a plain text message. Returns the provider message id."""
        ...

    @abc.abstractmethod
    async def send_buttons(self, to: str, body: str, buttons: list[Button]) -> str:
        """Send text with up to 3 quick-reply buttons."""
        ...

    @abc.abstractmethod
    async def send_list(
        self, to: str, body: str, button_text: str, sections: list[ListSection]
    ) -> str:
        """Send an interactive list message (max 10 rows per section)."""
        ...

    @abc.abstractmethod
    async def send_image(
        self, to: str, *, image_url: str | None = None, image_id: str | None = None, caption: str | None = None
    ) -> str:
        """Send an image (by public URL or provider media id) with a caption."""
        ...

    @abc.abstractmethod
    async def send_link_button(self, to: str, body: str, url: str, title: str) -> str:
        """Send text with a single call-to-action URL button."""
        ...

    @abc.abstractmethod
    async def mark_read(self, message_id: str) -> None:
        """Mark an inbound message as read."""
        ...

    @abc.abstractmethod
    async def fetch_media(self, media_id: str) -> tuple[bytes, str]:
        """Download a media object. Returns (bytes, content_type)."""
        ...


def truncate_text(body: str, limit: int = MAX_TEXT_LENGTH) -> str:
    if len(body) <= limit:
        return body
    cut = body[: limit - 1]
    # Prefer a word boundary so the last visible word is never cut in half.
    space = cut.rfind(" ")
    if space > limit * 0.5:
        cut = cut[:space]
    return cut.rstrip() + "…"


class FakeWhatsAppClient(WhatsAppPort):
    """In-memory port for tests. Records everything sent; never calls Meta."""

    def __init__(self) -> None:
        self.sent: list[SentMessage] = []
        self.read: list[str] = []
        self.media: dict[str, tuple[bytes, str]] = {}
        self._seq = 0

    def _next_id(self) -> str:
        self._seq += 1
        return f"wamid.fake.{self._seq}"

    def _record(self, msg: SentMessage) -> str:
        mid = self._next_id()
        self.sent.append(
            SentMessage(
                to=msg.to,
                kind=msg.kind,
                body=msg.body,
                buttons=msg.buttons,
                sections=msg.sections,
                url=msg.url,
                image_url=msg.image_url,
                caption=msg.caption,
                provider_message_id=mid,
            )
        )
        return mid

    async def send_text(self, to: str, body: str, *, preview_url: bool = False) -> str:
        return self._record(SentMessage(to=to, kind="text", body=truncate_text(body)))

    async def send_buttons(self, to: str, body: str, buttons: list[Button]) -> str:
        if len(buttons) > MAX_BUTTONS:
            raise ValueError(f"max {MAX_BUTTONS} buttons, got {len(buttons)}")
        return self._record(
            SentMessage(to=to, kind="buttons", body=truncate_text(body), buttons=list(buttons))
        )

    async def send_list(
        self, to: str, body: str, button_text: str, sections: list[ListSection]
    ) -> str:
        for section in sections:
            if len(section.rows) > MAX_LIST_ROWS:
                raise ValueError(f"max {MAX_LIST_ROWS} rows per section, got {len(section.rows)}")
        return self._record(
            SentMessage(to=to, kind="list", body=truncate_text(body), sections=list(sections))
        )

    async def send_image(
        self, to: str, *, image_url: str | None = None, image_id: str | None = None, caption: str | None = None
    ) -> str:
        return self._record(
            SentMessage(
                to=to,
                kind="image",
                body="",
                image_url=image_url,
                caption=truncate_text(caption) if caption else None,
            )
        )

    async def send_link_button(self, to: str, body: str, url: str, title: str) -> str:
        if not (url.startswith("https://") or url.startswith("http://")):
            raise ValueError(f"link button URL must be http(s): {url!r}")
        return self._record(SentMessage(to=to, kind="link", body=truncate_text(body), url=url))

    async def mark_read(self, message_id: str) -> None:
        self.read.append(message_id)

    async def fetch_media(self, media_id: str) -> tuple[bytes, str]:
        if media_id in self.media:
            return self.media[media_id]
        return (b"fake-audio-bytes", "audio/ogg")
