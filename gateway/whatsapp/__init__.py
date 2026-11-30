"""WhatsApp channel adapter for the agent gateway.

Provider-neutral: business logic lives in the shared agent/tool layers; this
package only handles transport (Meta Cloud API) and rendering. A fake client
is provided for tests (no live Meta calls).
"""

from .meta import MetaWhatsAppClient
from .port import (
    Button,
    FakeWhatsAppClient,
    ListRow,
    ListSection,
    SentMessage,
    WhatsAppPort,
)

__all__ = [
    "Button",
    "FakeWhatsAppClient",
    "ListRow",
    "ListSection",
    "MetaWhatsAppClient",
    "SentMessage",
    "WhatsAppPort",
]
