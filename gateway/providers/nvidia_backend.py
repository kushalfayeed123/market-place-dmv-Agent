"""NVIDIA model backend — default provider.

Uses the OpenAI-compatible chat completions API at integrate.api.nvidia.com.
NVIDIA's API supports tool-calling via the OpenAI `tools` format.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.provider import ModelBackend

logger = logging.getLogger("gateway.nvidia_backend")

# HTTP status codes that are safe to retry (transient errors)
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_RETRIES = 3
BASE_RETRY_DELAY = 1.0  # seconds

# Status codes that are permanent — retrying wastes tokens and time.
PERMANENT_STATUS_CODES = {400, 401, 403, 404, 410}


def _http2_available() -> bool:
    try:
        import h2  # noqa: F401
        return True
    except ImportError:
        return False


def _is_rate_limit_error(status_code: int, response_text: str) -> bool:
    """Check if the error is a rate limit or resource exhaustion error."""
    if status_code == 429:
        return True
    if status_code == 503:
        # Check for resource exhaustion messages
        lower_text = response_text.lower()
        return (
            "resourceexhausted" in lower_text
            or "rate limit" in lower_text
            or "request limit" in lower_text
        )
    return False


async def _retry_with_backoff(
    func,
    *args,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_RETRY_DELAY,
    status_code: int | None = None,
    **kwargs,
) -> Any:
    """Execute a function with exponential backoff retry for transient errors.

    Permanent HTTP errors (401/403/404/410) are never retried.
    """
    last_exception = None
    for attempt in range(max_retries + 1):
        try:
            result = await func(*args, **kwargs)
            if isinstance(result, dict) and result.get("error"):
                # Extract status_code from result (classify path) or parameter.
                result_status = result.get("status_code") or status_code
                if result_status is not None and result_status in PERMANENT_STATUS_CODES:
                    return result
                error_msg = result.get("error", "")
                if (
                    any(
                        code in error_msg
                        for code in ["429", "500", "502", "503", "504"]
                    )
                    and attempt < max_retries
                    and result_status not in PERMANENT_STATUS_CODES
                ):
                    delay = base_delay * (2**attempt)
                    logger.debug(
                        "Retryable error detected, retrying in %.1fs (attempt %d/%d)",
                        delay, attempt + 1, max_retries,
                    )
                    await asyncio.sleep(delay)
                    continue
            return result
        except httpx.TimeoutException:
            if attempt < max_retries:
                delay = base_delay * (2**attempt)
                logger.debug(
                    "Request timed out, retrying in %.1fs (attempt %d/%d)",
                    delay, attempt + 1, max_retries,
                )
                await asyncio.sleep(delay)
                continue
            raise
        except Exception as e:
            last_exception = e
            if attempt < max_retries:
                delay = base_delay * (2**attempt)
                logger.debug(
                    "Error: %s, retrying in %.1fs (attempt %d/%d)",
                    e, delay, attempt + 1, max_retries,
                )
                await asyncio.sleep(delay)
                continue
            raise
    return result


class NvidiaBackend(ModelBackend):
    """NVIDIA NIM backend using OpenAI-compatible chat completions."""

    BASE_URL = "https://integrate.api.nvidia.com/v1"

    async def vision_describe(
        self,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Send an image to a vision-capable model and return parsed JSON.

        Uses the OpenAI-compatible multipart ``content`` format:
        ``[{"type": "image_url", "image_url": {"url": "data:<mime>;base64,..."}},
           {"type": "text", "text": "<prompt>"}]``.  Returns the parsed JSON
        object from the model, or ``{"error": ...}`` on failure.
        """
        if not self._supports_vision:
            return {"error": "vision_unavailable", "reasoning": f"{self._model} is not vision-capable"}
        if not image_b64:
            return {"error": "vision_unavailable", "reasoning": "no image provided"}
        mime = mime_type or "image/jpeg"
        # Some NVIDIA NIM endpoints reject data-URLs and want a plain https URL,
        # or reject base64 inline and want an HTTP fetchable image.  We try the
        # data-URL first; if the API answers 400/422 with an image-related error,
        # we retry once with a minimal "image_url" URL field (no data-URL) so a
        # proxy/host that fetches URLs can still resolve it — and if that also
        # fails we return the original error.  We also log the payload size.
        data_url = f"data:{mime};base64,{image_b64}"
        logger.info(
            "vision_describe model=%s mime=%s image_bytes=%d",
            self._model, mime, len(image_b64) * 3 // 4,
        )
        user_content: Any = [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": "Describe the image per the system prompt. Respond with JSON only."},
        ]
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        async def _do_vision() -> dict[str, Any]:
            client = self._get_client()
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self._timeout,
            )
            if resp.status_code != 200:
                err = {
                    "error": f"vision_api_error_{resp.status_code}",
                    "reasoning": resp.text[:300],
                    "status_code": resp.status_code,
                }
                # A 400/422 that complains about the image/data-URL means the
                # endpoint wants a fetchable URL instead of inline base64.  We
                # can't host one here, so just surface a clear reason.
                if resp.status_code in (400, 422):
                    low = resp.text.lower()
                    if "image" in low or "data:" in low or "url" in low:
                        err["reasoning"] = (
                            f"model {self._model} rejected the inline image "
                            f"(HTTP {resp.status_code}): {resp.text[:200]}"
                        )
                logger.warning("vision API error model=%s: %s", self._model, err["reasoning"])
                return err
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            # Some models return content as a list of parts — join text parts.
            if isinstance(content, list):
                content = "".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )
            text = content.strip()
            if text.startswith("```"):
                text = text.strip("`")
                if text.lower().startswith("json"):
                    text = text[4:]
                text = text.strip()
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
                if isinstance(parsed, str) and parsed.strip():
                    return {"text": parsed.strip()}
            except json.JSONDecodeError:
                pass
            # Not JSON — if it's plain text, wrap it so callers can still use it.
            if text:
                return {"text": text[:500]}
            return {"error": "vision_parse_failed", "reasoning": content[:300]}

        try:
            return await _retry_with_backoff(_do_vision)
        except Exception as exc:
            logger.warning("vision_describe failed on %s: %r", self._model, exc)
            return {"error": "vision_unavailable", "reasoning": str(exc)[:200]}

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout: float = 60.0,
        *,
        supports_vision: bool = False,
    ):
        self._model = model
        self._api_key = api_key
        self._base_url = (base_url or self.BASE_URL).rstrip("/")
        self._timeout = timeout
        self._http2 = _http2_available()
        self._client: httpx.AsyncClient | None = None
        self._supports_vision = supports_vision

    @property
    def supports_vision(self) -> bool:
        return self._supports_vision

    def _get_client(self) -> httpx.AsyncClient:
        """Return the persistent HTTP client, creating it lazily on first use."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout),
                follow_redirects=True,
                http2=self._http2,
            )
        return self._client

    async def close(self) -> None:
        """Close the persistent HTTP client. Call on app shutdown."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def provider_name(self) -> str:
        return "nvidia"

    @property
    def model_name(self) -> str:
        return self._model

    async def classify(
        self,
        message: str,
        system_prompt: str,
        valid_intents: list[str],
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Classify message intent using a non-streaming chat completion."""
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ],
            "temperature": temperature,
            "max_tokens": 256,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        # Log the request payload at debug level (no print in hot path)
        logger.debug(
            "Classification payload: model=%s, message=%s...",
            self._model, message[:100],
        )

        async def _do_classify() -> dict[str, Any]:
            client = self._get_client()
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            if resp.status_code != 200:
                error_msg = f"API error {resp.status_code}: {resp.text[:200]}"
                logger.debug("Classification API error: %s", error_msg)
                return {
                    "intent": "info",
                    "confidence": 0.0,
                    "reasoning": "",
                    "error": error_msg,
                    "status_code": resp.status_code,
                }
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            logger.debug("Classification response: %s...", content[:200])
            return _parse_classification(content, valid_intents)

        try:
            result = await _retry_with_backoff(_do_classify)
            # If the result indicates a permanent error, add status_code for FailoverBackend
            if result.get("error") and "status_code" not in result:
                # Extract status code from error string for classification
                msg = result.get("error", "")
                for code in PERMANENT_STATUS_CODES | RETRYABLE_STATUS_CODES:
                    if f" {code}" in msg:
                        result["status_code"] = code
                        break
            return result
        except Exception as e:
            error_msg = f"Exception: {e!s}"
            logger.debug("Classification error: %s", error_msg)
            return {
                "intent": "info",
                "confidence": 0.0,
                "reasoning": "",
                "error": error_msg,
            }

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream a chat completion with tool-calling support."""
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "system", "content": system_prompt}] + messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        # Log the request payload at debug level (no print in hot path)
        user_msg = messages[0].get("content", "")[:100] if messages else ""
        logger.debug(
            "Stream payload: model=%s, tools=%d, messages=%d, user_message=%s...",
            self._model, len(tools), len(messages), user_msg,
        )

        # Retry loop for rate limiting
        for attempt in range(MAX_RETRIES + 1):
            logger.debug(
                "Streaming request to %s with %d tools (attempt %d)",
                self._model, len(tools), attempt + 1,
            )
            try:
                client = self._get_client()
                async with client.stream(
                    "POST",
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                ) as response:
                    if response.status_code != 200:
                        body = await response.aread()
                        error_msg = f"NVIDIA API error {response.status_code}: {body.decode()[:500]}"
                        logger.debug("Stream error: %s", error_msg)

                        # Permanent errors — don't retry, yield immediately.
                        if response.status_code in PERMANENT_STATUS_CODES:
                            yield {
                                "type": "error",
                                "error": error_msg,
                                "status_code": response.status_code,
                            }
                            return

                        # Transient errors — retry with backoff.
                        if (
                            _is_rate_limit_error(response.status_code, body.decode())
                            and attempt < MAX_RETRIES
                        ):
                            delay = BASE_RETRY_DELAY * (2**attempt)
                            logger.debug("Rate limited, retrying in %.1fs...", delay)
                            await asyncio.sleep(delay)
                            continue

                        yield {
                            "type": "error",
                            "error": error_msg,
                            "status_code": response.status_code,
                        }
                        return

                    event_count = 0
                    async for event in _parse_sse(response, tools):
                        event_count += 1
                        if event.get("type") == "tool_calls":
                            tc_names = [
                                (tc.get('function') or {}).get('name') or tc.get('name')
                                for tc in event.get('tool_calls', [])
                            ]
                            logger.debug("Stream yielded tool_calls event: %s", tc_names)
                        yield event
                    logger.debug("Stream completed with %d events", event_count)
                    return  # Success, exit retry loop

            except httpx.TimeoutException:
                error_msg = "NVIDIA API request timed out"
                logger.debug("%s", error_msg)
                if attempt < MAX_RETRIES:
                    delay = BASE_RETRY_DELAY * (2**attempt)
                    logger.debug("Retrying in %.1fs...", delay)
                    await asyncio.sleep(delay)
                    continue
                yield {"type": "error", "error": error_msg, "status_code": 408}
                return
            except Exception as e:
                error_msg = f"Unexpected error: {e!s}"
                logger.debug("%s", error_msg)
                if attempt < MAX_RETRIES:
                    delay = BASE_RETRY_DELAY * (2**attempt)
                    logger.debug("Retrying in %.1fs...", delay)
                    await asyncio.sleep(delay)
                    continue
                yield {"type": "error", "error": error_msg, "status_code": None}
                return


async def _parse_sse(
    response: httpx.Response, tools: list[dict[str, Any]]
) -> AsyncIterator[dict[str, Any]]:
    """Parse NVIDIA's SSE stream into structured events."""
    tool_calls_buffer: dict[int, dict[str, Any]] = {}

    async for line in response.aiter_lines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            break

        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue

        choices = chunk.get("choices", [])
        if not choices:
            continue

        choice = choices[0]
        delta = choice.get("delta", {})

        # Text content
        if delta.get("content"):
            yield {"type": "delta", "content": delta["content"]}

        # Tool calls (streamed in chunks)
        if delta.get("tool_calls"):
            for tc in delta["tool_calls"]:
                idx = tc.get("index", 0)
                if idx not in tool_calls_buffer:
                    tool_calls_buffer[idx] = {
                        "id": tc.get("id", ""),
                        "function": {"name": "", "arguments": ""},
                    }
                buf = tool_calls_buffer[idx]
                if tc.get("id"):
                    buf["id"] = tc["id"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    buf["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    buf["function"]["arguments"] += fn["arguments"]

        # Finish reason
        finish = choice.get("finish_reason")
        if finish:
            # Emit any completed tool calls
            if tool_calls_buffer:
                tool_calls = []
                for idx in sorted(tool_calls_buffer):
                    buf = tool_calls_buffer[idx]
                    # Keep arguments as JSON string for API compatibility
                    args_str = buf["function"]["arguments"]
                    try:
                        json.loads(args_str)  # Validate it's valid JSON
                    except json.JSONDecodeError:
                        args_str = "{}"
                    tool_calls.append(
                        {
                            "id": buf["id"],
                            "type": "function",
                            "function": {
                                "name": buf["function"]["name"],
                                "arguments": args_str,
                            },
                        }
                    )
                yield {"type": "tool_calls", "tool_calls": tool_calls}

            # Usage
            usage = chunk.get("usage")
            if usage:
                yield {"type": "usage", "usage": usage}

            yield {"type": "finish", "reason": finish}


def _parse_classification(content: str, valid_intents: list[str]) -> dict[str, Any]:
    """Parse a classification response from the model."""
    # Try to parse as JSON first
    try:
        parsed = json.loads(content)
        intent = parsed.get("intent", "info")
        if intent not in valid_intents:
            intent = "info"
        return {
            "intent": intent,
            "confidence": float(parsed.get("confidence", 0.5)),
            "reasoning": str(parsed.get("reasoning", "")),
            "error": None,
        }
    except json.JSONDecodeError:
        pass
    # Fallback: search for intent keywords in the text
    content_lower = content.lower().strip()
    for intent in valid_intents:
        if intent in content_lower:
            return {
                "intent": intent,
                "confidence": 0.7,
                "reasoning": content.strip(),
                "error": None,
            }
    # Default fallback
    return {
        "intent": "info",
        "confidence": 0.5,
        "reasoning": content.strip(),
        "error": None,
    }
