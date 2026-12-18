"""Agent Gateway: FastAPI app with SSE streaming, health checks and guarded debug endpoints."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import redis.asyncio as redis
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Re-exported for backwards compatibility (tests and other modules import them from here).
from .streaming import coalesce_text, finalize_directives, sse, stream_turn  # noqa: F401
from .tokens import normalize_token

load_dotenv()
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("gateway")

_MERCHANT_ROLES = {"merchant_owner", "merchant_staff", "platform_admin"}


class SseRequest(BaseModel):
    """Request body for the /sse endpoint."""

    message: str = Field(..., description="The user's message to the agent")
    session_id: str | None = Field(None, description="Existing session ID to resume a conversation.")
    confirmed_token: str | None = Field(None, description="Token from a prior user_confirmed directive.")
    user_token: str | None = Field(
        None,
        description="The signed-in user's backend access token. 'Bearer <token>' and '<token>' are both accepted.",
    )
    # Browser geolocation (web only): the frontend asks for permission via
    # navigator.geolocation and forwards the resolved city/area name here so
    # the agent can use it for external store searches without asking again.
    # Rule 13: only ever set from an explicit user-permitted browser prompt or
    # a typed/shared location — never inferred from IP/phone/profile.
    location: str | None = Field(
        None,
        description="City/area the user explicitly allowed via browser geolocation or typed.",
    )
    # Optional image attached to this message, as a base64 data-URL
    # ("data:image/png;base64,....").  Used for image search (buyer) and
    # product-draft suggestion (merchant).  Never logged; only the decoded
    # descriptor reaches the agent.
    image: str | None = Field(
        None,
        description="Optional base64 data-URL of an image attached to this message.",
    )


# ----------------------------------------------------------------------------- config


def _load_config() -> dict:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    if redis_url.startswith("https://"):
        redis_url = "rediss://" + redis_url[len("https://"):]
    elif redis_url.startswith("http://"):
        redis_url = "redis://" + redis_url[len("http://"):]
    elif not redis_url.startswith(("redis://", "rediss://", "unix://")):
        redis_url = f"redis://{redis_url}"
    return {
        "backend_api_url": os.getenv("BACKEND_API_URL", "http://localhost:8000"),
        "backend_api_prefix": os.getenv("BACKEND_API_PREFIX", "/api/v1"),
        "redis_url": redis_url,
        "agent_namespace": os.getenv("AGENT_REDIS_NAMESPACE", "agent"),
        "model_provider": os.getenv("AGENT_MODEL_PROVIDER", "nvidia"),
        "model_name": os.getenv("AGENT_MODEL", "nvidia/llama-3.1-nemotron-70b-instruct"),
        "nvidia_api_key": os.getenv("NVIDIA_API_KEY", ""),
        "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", ""),
        "chat_models": os.getenv("NVIDIA_CHAT_MODELS", ""),
        # Debug endpoints are OFF unless AGENT_DEBUG=1, and then require X-Debug-Key.
        "debug_enabled": os.getenv("AGENT_DEBUG", "0") == "1",
        "debug_key": os.getenv("AGENT_DEBUG_KEY", ""),
        "gateway_host": os.getenv("AGENT_GATEWAY_HOST", "0.0.0.0"),
        "gateway_port": int(os.getenv("AGENT_GATEWAY_PORT", os.getenv("PORT", "8001"))),
        "confirmed_token_ttl": int(os.getenv("CONFIRMED_TOKEN_TTL", "300")),
        "turn_timeout": float(os.getenv("AGENT_TURN_TIMEOUT", "100")),
        "heartbeat": float(os.getenv("AGENT_HEARTBEAT", "15")),
        "kb_sync_enabled": os.getenv("KB_SYNC_ENABLED", "1") == "1",
        # WhatsApp channel (Meta Cloud API) — see gateway/whatsapp/
        "whatsapp_enabled": os.getenv("WHATSAPP_ENABLED", "0").split("#")[0].strip().lower() in ("1", "true", "yes"),
        "whatsapp_echo_mode": os.getenv("WHATSAPP_ECHO_MODE", "0").split("#")[0].strip().lower() in ("1", "true", "yes"),
        "wa_provider": os.getenv("WA_PROVIDER", "meta").split("#")[0].strip().lower(),
        "wa_verify_token": os.getenv("WA_VERIFY_TOKEN", "").strip(),
        "wa_app_secret": os.getenv("WA_APP_SECRET", "").strip(),
        "wa_phone_number_id": os.getenv("WA_PHONE_NUMBER_ID", "").strip(),
        "wa_access_token": os.getenv("WA_ACCESS_TOKEN", "").strip(),
        "wa_graph_version": os.getenv("WA_GRAPH_VERSION", "v21.0").strip(),
        "wa_max_audio_seconds": int(os.getenv("WA_MAX_AUDIO_SECONDS", "60").split("#")[0].strip()),
        "wa_rate_limit_per_min": int(os.getenv("WA_RATE_LIMIT_PER_MIN", "20").split("#")[0].strip()),
        "internal_service_key": os.getenv("INTERNAL_SERVICE_KEY", "").strip(),
        "public_redirect_base_url": os.getenv("PUBLIC_REDIRECT_BASE_URL", "").strip(),
        "stt_provider": os.getenv("STT_PROVIDER", "").split("#")[0].strip().lower(),
        "stt_api_key": os.getenv("STT_API_KEY", "").strip(),
        "external_search_enabled": os.getenv("EXTERNAL_SEARCH_ENABLED", "0").split("#")[0].strip().lower() in ("1", "true", "yes"),
        "search_provider": os.getenv("SEARCH_PROVIDER", "serper").split("#")[0].strip().lower(),
        "search_api_key": os.getenv("SEARCH_API_KEY", "").strip(),
        "search_max_results": int(os.getenv("SEARCH_MAX_RESULTS", "5")),
        "search_daily_limit_per_user": int(os.getenv("SEARCH_DAILY_LIMIT_PER_USER", "20")),
    }


def _is_production() -> bool:
    return bool(os.getenv("RENDER")) or os.getenv("ENV", "").lower() == "production"


def validate_config(config: dict) -> None:
    """Fail loudly at startup instead of silently searching an unreachable localhost."""
    # WhatsApp validation applies in every environment: enabling the channel
    # without its secrets would silently drop or leak messages.
    if config.get("whatsapp_enabled"):
        wa_problems = []
        for key in ("wa_verify_token", "wa_app_secret", "wa_phone_number_id", "wa_access_token"):
            if not config.get(key):
                wa_problems.append(f"{key.upper()} is required when WHATSAPP_ENABLED=1")
        if config.get("wa_provider") != "meta":
            wa_problems.append(f"WA_PROVIDER={config.get('wa_provider')!r} is not supported (only 'meta')")
        if not config.get("internal_service_key"):
            wa_problems.append("INTERNAL_SERVICE_KEY is required when WHATSAPP_ENABLED=1 (backend /internal/* guard)")
        if not config.get("public_redirect_base_url"):
            wa_problems.append("PUBLIC_REDIRECT_BASE_URL is required when WHATSAPP_ENABLED=1 (tracked /r/{code} links)")
        if wa_problems:
            raise RuntimeError("Invalid WhatsApp configuration: " + "; ".join(wa_problems))
    if not _is_production():
        return
    problems = []
    backend = config["backend_api_url"]
    if not os.getenv("BACKEND_API_URL") or "localhost" in backend or "127.0.0.1" in backend:
        problems.append(f"BACKEND_API_URL is missing or points at localhost ({backend})")
    if "localhost" in config["redis_url"] or "127.0.0.1" in config["redis_url"]:
        problems.append("REDIS_URL points at localhost")
    if config["model_provider"] == "nvidia" and not config["nvidia_api_key"]:
        problems.append("NVIDIA_API_KEY is not set")
    if config["debug_enabled"] and not config["debug_key"]:
        problems.append("AGENT_DEBUG=1 requires AGENT_DEBUG_KEY")
    # Chroma in production requires an HTTP host (not embedded/ephemeral mode).
    kb_provider = os.getenv("KB_VECTOR_STORE", "redis").lower()
    if kb_provider == "chroma" and _is_production():
        chroma_host = os.getenv("KB_CHROMA_HOST", "")
        chroma_port = os.getenv("KB_CHROMA_PORT", "8000")
        if not chroma_host:
            problems.append("KB_VECTOR_STORE=chroma in production requires KB_CHROMA_HOST to be set (HTTP server mode)")
        elif chroma_host in ("localhost", "127.0.0.1", "0.0.0.0"):
            problems.append("KB_CHROMA_HOST must point at a reachable Chroma server, not localhost")
        if not chroma_port:
            problems.append("KB_CHROMA_PORT is empty")
    if problems:
        raise RuntimeError("Invalid production configuration: " + "; ".join(problems))


def _create_redis(url: str) -> redis.Redis:
    kwargs: dict[str, Any] = {"decode_responses": True}
    if url.startswith("rediss://"):
        kwargs["ssl_cert_reqs"] = None
    return redis.from_url(url, **kwargs)


def _load_system_prompt() -> str:
    prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "system.md")
    try:
        with open(prompt_path, encoding="utf-8") as f:
            return f.read()
    except (FileNotFoundError, UnicodeDecodeError):
        logger.warning("system prompt not found at %s; using a minimal default", prompt_path)
        return "You are a helpful marketplace assistant."


# ----------------------------------------------------------------------------- background tasks


async def _connect_redis(app: FastAPI) -> None:
    delay, max_delay = 1.0, 30.0
    while True:
        try:
            await app.state.redis.ping()
            app.state.redis_connected = True
            logger.info("Redis connected")
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            app.state.redis_connected = False
            logger.warning("Redis connection failed: %s. Retrying in %.0fs", exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, max_delay)


async def _kb_sync_loop(app: FastAPI) -> None:
    """Keep the knowledge index fresh: one full sync at startup, then incremental syncs."""
    from mcp_server.knowledge.config import load_knowledge_config
    from mcp_server.knowledge.sync import run_sync

    status = app.state.kb_status
    cfg = load_knowledge_config()
    while not app.state.redis_connected:
        await asyncio.sleep(1)
    first = True
    try:
        while True:
            started = time.monotonic()
            try:
                result = await run_sync(app.state.redis, cfg, full=first)
                status.update(last_sync_at=time.time(), last_error=None, last_result=repr(result)[:200], mode="full" if first else "incremental")
                logger.info("KB sync ok (%s) in %.1fs: %s", status["mode"], time.monotonic() - started, status["last_result"])
                first = False
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                status["last_error"] = f"{type(exc).__name__}: {exc}"
                logger.exception("KB sync failed")
            status["runs"] += 1
            await asyncio.sleep(cfg.sync_interval_seconds)
    except asyncio.CancelledError:
        return


async def _self_test(app: FastAPI) -> None:
    """Log, at startup, whether the backend is reachable and returns products."""
    result: dict[str, Any] = {"status": "running"}
    app.state.selftest = result
    try:
        client = app.state.get_backend_client()
        health = await client.get_root("/health")
        result["backend_health"] = health.status_code
        body = await client.call("GET", "/catalog/products", params={"limit": 1})
        items = body.get("items", body) if isinstance(body, dict) else body
        result["catalog_items_returned"] = len(items) if isinstance(items, list) else -1
        result["status"] = "ok"
        logger.info("startup self-test ok: %s", result)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        logger.error("STARTUP SELF-TEST FAILED: the agent cannot reach the catalog (%s)", result["error"])


async def _probe_models(app: FastAPI) -> None:
    """Lightweight probe at startup — GET /v1/models to verify the API key works."""
    result: dict[str, Any] = {"status": "pending", "models": []}
    app.state.model_health = result
    api_key = app.state.config.get("nvidia_api_key", "")
    if not api_key:
        result.update(status="no_key", error="NVIDIA_API_KEY not set")
        return
    try:
        import httpx
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://integrate.api.nvidia.com/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
        if resp.status_code == 200:
            data = resp.json()
            model_ids = [m["id"] for m in data.get("data", [])]
            result["models"] = model_ids
            result["count"] = len(model_ids)
            result["status"] = "ok"
            logger.info("model probe ok: %d models available", len(model_ids))
        else:
            result.update(
                status="error",
                error=f"HTTP {resp.status_code}: {resp.text[:200]}",
            )
            logger.warning("model probe failed: HTTP %d", resp.status_code)
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        logger.warning("model probe error: %s", exc)


async def _probe_vision(app: FastAPI) -> None:
    """Probe the vision model at startup with a tiny 1x1 PNG so a bad
    NVIDIA_VISION_MODEL / non-multimodal model is caught in the logs at boot,
    not on the first user photo.  Stores result on app.state.vision_health.

    Uses the module-level backend directly (created lazily via the same getter
    the app uses) so this works regardless of where ``get_model_backend`` is
    defined in the file scope.
    """
    result: dict[str, Any] = {"status": "pending", "model": None, "error": None}
    app.state.vision_health = result
    try:
        getter = getattr(app.state, "get_model_backend", None)
        backend = getter() if callable(getter) else app.state.model_backend
        if backend is None:
            result.update(status="not_started", error="model backend not initialised yet")
            return
        if not hasattr(backend, "vision_describe"):
            result.update(status="unsupported", error="backend has no vision_describe")
            return
        # 1x1 transparent PNG
        png_b64 = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABXvMqOgAAAABJRU5ErkJggg=="
        )
        model_name = os.getenv("NVIDIA_VISION_MODEL", "").split("#")[0].strip() or "nvidia/nemotron-3.5-super-vl-120b-a12b"
        result["model"] = model_name
        out = await backend.vision_describe(
            png_b64, "image/png",
            "Reply with JSON only: {\"ok\": true}.",
        )
        if out.get("error"):
            result.update(status="error", error=f"{out.get('error')}: {str(out.get('reasoning'))[:200]}")
            logger.warning("VISION PROBE FAILED model=%s: %s", model_name, result["error"])
        else:
            result.update(status="ok")
            logger.info("vision probe ok: model=%s answered", model_name)
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        logger.warning("vision probe error: %s", exc)


async def _probe_chroma(app: FastAPI) -> None:
    """At startup, verify the Chroma server is reachable when KB_VECTOR_STORE=chroma."""
    kb_provider = os.getenv("KB_VECTOR_STORE", "redis").lower()
    if kb_provider != "chroma":
        return
    chroma_host = os.getenv("KB_CHROMA_HOST", "")
    chroma_port = os.getenv("KB_CHROMA_PORT", "8000")
    import httpx
    url = f"http://{chroma_host}:{chroma_port}/api/v2/heartbeat"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url)
        if resp.status_code == 200:
            logger.info("Chroma server reachable at %s:%s", chroma_host, chroma_port)
        else:
            logger.warning("Chroma server returned HTTP %d at %s:%s", resp.status_code, chroma_host, chroma_port)
    except Exception as exc:
        logger.warning("Chroma server probe failed (%s:%s): %s. KB sync will retry on use.", chroma_host, chroma_port, exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = app.state.config
    # Initialise ALL state before any task starts.
    app.state.redis = _create_redis(config["redis_url"])
    app.state.redis_connected = False
    app.state.backend_client = None
    app.state.gate = None
    app.state.model_backend = None
    app.state.debug_tracer = None
    app.state.agent = None
    app.state.knowledge_service = None
    app.state.kb_status = {"runs": 0, "last_sync_at": None, "last_error": None}
    app.state.model_health = {"status": "pending", "models": []}
    app.state.selftest = {"status": "pending"}

    # Build the WhatsApp adapter now that Redis + factories are available.
    # Done here (not in create_app) because app.state.redis only exists after
    # this point. When WHATSAPP_ENABLED=0 nothing is built and web/agent
    # flows are completely unaffected.
    if config.get("whatsapp_enabled"):
        from .whatsapp.adapter import WhatsAppAdapter
        from .whatsapp.meta import MetaWhatsAppClient

        wa_port = MetaWhatsAppClient(
            phone_number_id=config["wa_phone_number_id"],
            access_token=config["wa_access_token"],
            graph_version=config["wa_graph_version"],
        )
        app.state.whatsapp_port = wa_port
        from .session import SessionStore

        app.state.whatsapp_adapter = WhatsAppAdapter(
            config=config,
            redis_client=app.state.redis,
            sessions=SessionStore(redis_client=app.state.redis, namespace=config["agent_namespace"]),
            agent=None,  # resolved lazily via _agent_factory on first use
            port=wa_port,
            backend_client=None,  # resolved lazily via _backend_factory
        )
        # Wire lazy factories so the adapter always sees the live instances.
        # IMPORTANT: the factories must call the getters (get_agent /
        # get_backend_client) which CREATE the singletons on first use and
        # store them on app.state — reading app.state.agent directly returns
        # None until someone has called get_agent() once.
        def _get_agent():
            agent = app.state.get_agent()
            app.state.agent = agent  # ensure app.state reflects it
            return agent

        def _get_backend():
            client = app.state.get_backend_client()
            app.state.backend_client = client
            return client

        def _get_gate():
            gate = app.state.get_gate()
            app.state.gate = gate
            return gate

        app.state.whatsapp_adapter._gate_factory = _get_gate

        # Give the agent a media fetcher so UPLOAD tools (product image / digital
        # file) can pull WhatsApp media bytes via the Meta port.
        # Keep a reference to the original factory to avoid recursion.
        _original_get_agent = _get_agent

        def _wire_media_fetcher():
            agent = _original_get_agent()
            if agent is not None and getattr(agent, "_media_fetcher", None) is None:
                agent._media_fetcher = wa_port.fetch_media
            return agent

        # Wire the media fetcher into the agent factory so the agent gets
        # the fetcher when it's first created (or on subsequent calls).
        app.state.whatsapp_adapter._agent_factory = _wire_media_fetcher
        app.state.whatsapp_adapter._backend_factory = _get_backend

        # Also wrap the module-level getter so other callers get the fetcher.
        _get_agent = _wire_media_fetcher  # noqa: F811 — wrap the factory
        logger.info("WhatsApp adapter initialised (provider=%s, echo=%s)", config["wa_provider"], config["whatsapp_echo_mode"])

    tasks = [
        asyncio.create_task(_connect_redis(app)),
        asyncio.create_task(_self_test(app)),
        asyncio.create_task(_probe_models(app)),
        asyncio.create_task(_probe_chroma(app)),
        asyncio.create_task(_probe_vision(app)),
    ]
    if config["kb_sync_enabled"]:
        app.state.kb_sync_task = asyncio.create_task(_kb_sync_loop(app))
        tasks.append(app.state.kb_sync_task)
    yield

    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    if app.state.backend_client is not None:
        await app.state.backend_client.close()
    if app.state.model_backend is not None:
        close = getattr(app.state.model_backend, "close", None)
        if close is not None:
            await close()
    if app.state.knowledge_service is not None:
        embedder = getattr(app.state.knowledge_service, "_embedder", None)
        if embedder is not None and hasattr(embedder, "close"):
            try:
                await embedder.close()
            except Exception:
                pass
    closer = getattr(app.state.redis, "aclose", None) or app.state.redis.close
    await closer()


# ----------------------------------------------------------------------------- app


def create_app() -> FastAPI:
    config = _load_config()
    validate_config(config)
    app = FastAPI(title="Marketplace Agent Gateway", version="0.2.0", lifespan=lifespan)
    app.state.config = config

    origins = [
        o.strip()
        for o in os.getenv(
            "AGENT_CORS_ORIGINS",
            "http://localhost:8443,http://localhost:3000,https://market-place-dmv-fe.vercel.app",
        ).split(",")
        if o.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=os.getenv("AGENT_CORS_ORIGIN_REGEX") or None,  # e.g. https://.*\.vercel\.app for previews
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_backend_client():
        if app.state.backend_client is None:
            from mcp_server.backend_client import BackendClient

            app.state.backend_client = BackendClient(
                base_url=config["backend_api_url"], api_prefix=config["backend_api_prefix"]
            )
        return app.state.backend_client

    app.state.get_backend_client = get_backend_client

    def get_gate():
        if app.state.gate is None:
            from mcp_server.guards import ConfirmationGate

            app.state.gate = ConfirmationGate(
                redis_client=app.state.redis, namespace=config["agent_namespace"], ttl=config["confirmed_token_ttl"]
            )
        return app.state.gate

    app.state.get_gate = get_gate

    def get_debug_tracer():
        if app.state.debug_tracer is None:
            from .debug import DebugTracer

            app.state.debug_tracer = DebugTracer(
                redis_client=app.state.redis, namespace=config["agent_namespace"], enabled=config["debug_enabled"]
            )
        return app.state.debug_tracer

    def get_model_backend():
        if app.state.model_backend is None:
            provider = config["model_provider"]
            api_key = config["nvidia_api_key"] if provider == "nvidia" else config["anthropic_api_key"]
            if provider == "nvidia":
                from .model_router import NIM_MODELS, FailoverBackend

                app.state.model_backend = FailoverBackend(models=NIM_MODELS, api_key=api_key)
                logger.info("FailoverBackend with %d models, primary %s", len(NIM_MODELS), NIM_MODELS[0].name)
            else:
                from .provider import get_backend

                app.state.model_backend = get_backend(provider, config["model_name"], api_key)
        return app.state.model_backend

    app.state.get_model_backend = get_model_backend

    def get_knowledge_service():
        if app.state.knowledge_service is not None:
            return app.state.knowledge_service
        from mcp_server.knowledge.config import load_knowledge_config
        from mcp_server.knowledge.embedders import create_embedder
        from mcp_server.knowledge.service import KnowledgeService

        kb_config = load_knowledge_config()
        embedder = create_embedder(
            provider=kb_config.embedding_provider,
            api_key=kb_config.nvidia_api_key,
            model=kb_config.embedding_model,
            dim=kb_config.embedding_dim,
            batch_size=kb_config.embedding_batch_size,
            timeout=kb_config.embedding_timeout,
        )
        app.state.knowledge_service = KnowledgeService(redis_client=app.state.redis, embedder=embedder, config=kb_config)
        return app.state.knowledge_service

    def get_agent():
        if app.state.agent is None:
            from .agent import Agent

            try:
                knowledge = get_knowledge_service()
            except Exception:
                # Products are answered from the live catalog; a broken index must not take search down.
                logger.exception("knowledge service unavailable; continuing without it")
                knowledge = None
            app.state.agent = Agent(
                backend_client=get_backend_client(),
                gate=get_gate(),
                model_backend=get_model_backend(),
                debug_tracer=get_debug_tracer(),
                system_prompt=_load_system_prompt(),
                redis_client=app.state.redis,
                vector_namespace=config["agent_namespace"],
                knowledge_service=knowledge,
            )
        return app.state.agent

    app.state.get_agent = get_agent

    def get_session_store():
        from .session import SessionStore

        return SessionStore(redis_client=app.state.redis, namespace=config["agent_namespace"])

    def require_debug(key: str | None) -> None:
        if not config["debug_enabled"] or not config["debug_key"]:
            raise HTTPException(404, "Not found")
        if not key or not hmac.compare_digest(key, config["debug_key"]):
            raise HTTPException(403, "Invalid debug key")

    async def resolve_identity(session) -> None:
        """Fill user_id and role from the backend; drop an expired or invalid token."""
        if not session.user_token:
            session.user_id = session.role = None
            return
        try:
            body = await asyncio.wait_for(
                get_backend_client().call("GET", "/auth/me", token=session.user_token), timeout=6.0
            )
            if isinstance(body, dict):
                session.user_id = str(body.get("id") or "") or None
                session.role = body.get("role") or None
        except Exception as exc:
            kind = getattr(exc, "error_kind", "")
            if kind in ("unauthenticated", "permission_denied"):
                logger.info("dropping an expired or invalid user token for session %s", session.session_id)
                session.user_token = None
                session.user_id = session.role = None
            else:
                logger.warning("could not resolve identity: %r", exc)

    # ---------------------------------------------------------------- health

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "agent-gateway", "redis": "connected" if app.state.redis_connected else "disconnected"}

    @app.get("/ready")
    async def ready():
        if not app.state.redis_connected:
            raise HTTPException(503, "Redis unavailable")
        if app.state.selftest.get("status") == "failed":
            raise HTTPException(503, f"Backend unreachable: {app.state.selftest.get('error')}")
        return {"ready": True, "redis": "ok", "backend": app.state.selftest.get("status")}

    @app.get("/health/models")
    async def health_models():
        """Report the current state of each model in the failover pool."""
        backend = app.state.model_backend
        if backend is None:
            return {"status": "not_started", "models": []}
        if hasattr(backend, "all_models") and hasattr(backend, "available_models"):
            return {
                "status": "ok" if backend.available_models else "all_dead",
                "all_models": backend.all_models,
                "available": backend.available_models,
                "active": backend.active_model,
            }
        return {"status": "ok", "active": getattr(backend, "model_name", "unknown")}

    # ---------------------------------------------------------------- chat

    @app.post("/sse")
    async def sse_stream(body: SseRequest):
        """Stream one agent turn to the browser via SSE."""
        user_token = normalize_token(body.user_token)  # accept 'Bearer x' and 'x'

        async def failed(message: str) -> AsyncIterator[str]:
            yield sse("error", {"error": message})

        try:
            sessions = get_session_store()
            session = await sessions.get_session(body.session_id) if body.session_id else None
            if session is None:
                session = await sessions.create_session(user_token=user_token)
                await resolve_identity(session)
            elif session.user_token != user_token:  # newest token wins; a missing token means signed out
                session.user_token = user_token
                await resolve_identity(session)
            # Web geolocation: the frontend asks the browser for permission and
            # sends the resolved city/area.  Store it in the session so external
            # store searches use it without asking again (rule 13: only from an
            # explicit user-permitted prompt or typed/shared location).
            if body.location and not session.search_location:
                session.search_location = body.location.strip()[:100]
            # Web image attachment: decode the data-URL into an inbound-media
            # descriptor (same shape as the WhatsApp adapter produces) so the
            # agent's vision tools can use it.  Bytes are kept in-memory only.
            if body.image:
                import base64 as _b64

                data_url = body.image.strip()
                if data_url.startswith("data:") and ";base64," in data_url:
                    header, _, b64part = data_url.partition(";base64,")
                    mime = header[5:] or "image/jpeg"
                    try:
                        raw = _b64.b64decode(b64part)
                    except Exception:
                        raw = b""
                    if raw:
                        # Cap web images at 10MB before they reach a model.
                        if len(raw) > 10 * 1024 * 1024:
                            return StreamingResponse(
                                failed("That image is too large (max 10MB)."),
                                media_type="text/event-stream",
                            )
                        session.inbound_media = {
                            "media_id": "",  # no provider id on web; bytes carried below
                            "mime_type": mime,
                            "kind": "image",
                            "filename": None,
                            "caption": "",
                            "_web_b64": _b64.b64encode(raw).decode("ascii"),
                            "_web_bytes_len": len(raw),
                        }
            agent = get_agent()
        except Exception:
            logger.exception("could not start a turn")
            return StreamingResponse(
                failed("The assistant is temporarily unavailable. Please try again in a moment."),
                media_type="text/event-stream",
            )

        return StreamingResponse(
            stream_turn(
                agent=agent,
                session=session,
                message=body.message,
                confirmed_token=body.confirmed_token,
                save_session=lambda: sessions.save_session(session),
                turn_timeout=config["turn_timeout"],
                heartbeat=config["heartbeat"],
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    @app.post("/sessions/{session_id}/cart/clear")
    async def clear_session_cart(session_id: str):
        """Clear the session cart — called by the frontend once an order and its
        payment mode are confirmed, so the cart does not resurrect old lines."""
        sessions = get_session_store()
        session = await sessions.get_session(session_id)
        if session is None:
            raise HTTPException(404, "Session not found")
        session.clear_cart()
        await sessions.save_session(session)
        return {"status": "ok", "item_count": 0}

    # ---------------------------------------------------------------- debug (guarded)

    @app.get("/debug/config")
    async def debug_config(x_debug_key: str | None = Header(None)):
        require_debug(x_debug_key)
        return {
            "backend_host": __import__("urllib.parse", fromlist=["urlparse"]).urlparse(config["backend_api_url"]).netloc,
            "backend_prefix": config["backend_api_prefix"],
            "redis_connected": app.state.redis_connected,
            "model_provider": config["model_provider"],
            "selftest": app.state.selftest,
            "kb": app.state.kb_status,
        }

    @app.get("/debug/search")
    async def debug_search(q: str = Query(...), x_debug_key: str | None = Header(None)):
        """Run the exact product search pipeline and show each step. The fastest way to see why a search is empty."""
        require_debug(x_debug_key)
        from .search_pipeline import search_catalog

        client = get_backend_client()
        calls: list[dict[str, Any]] = []

        async def fetch(params: dict[str, Any]):
            body = await client.call("GET", "/catalog/products", params=params)
            items = body.get("items", body) if isinstance(body, dict) else body
            calls.append({"params": params, "returned": len(items) if isinstance(items, list) else -1})
            return items if isinstance(items, list) else []

        outcome = await search_catalog(fetch, query=q, limit=10)
        return {
            "strategy": outcome.strategy,
            "total": outcome.total,
            "steps": outcome.attempts,
            "backend_calls": calls,
            "sample": [{"id": p.get("id"), "title": p.get("title") or p.get("name"), "status": p.get("status")} for p in outcome.items],
        }

    @app.get("/debug/sessions/{session_id}/trace")
    async def debug_trace(session_id: str, x_debug_key: str | None = Header(None)):
        require_debug(x_debug_key)
        tracer = get_debug_tracer()
        trace = tracer.get_trace(session_id) or await tracer.load_trace(session_id)
        return {"session_id": session_id, "events": trace}

    @app.get("/debug/sessions/{session_id}/events")
    async def debug_events(session_id: str, x_debug_key: str | None = Header(None)):
        require_debug(x_debug_key)
        tracer = get_debug_tracer()

        async def event_stream() -> AsyncIterator[str]:
            last_count = 0
            while True:
                events = tracer.get_trace(session_id)
                for event in events[last_count:]:
                    yield f"event: {event['event_type']}\ndata: {json.dumps(event)}\n\n"
                last_count = len(events)
                await asyncio.sleep(0.5)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # ---------------------------------------------------------------- whatsapp channel
    # In-process adapter (shares Redis, sessions, agent, backend client).
    # Registered only when WHATSAPP_ENABLED=1; the kill switch leaves web/agent
    # flows completely unaffected.
    #
    # IMPORTANT: app.state.redis / agent / etc. are only set during lifespan
    # startup, so the adapter itself is built there (see lifespan). Here we
    # only register thin route handlers that resolve the adapter lazily at
    # request time.
    if config.get("whatsapp_enabled"):
        from fastapi import APIRouter

        wa_router = APIRouter(tags=["whatsapp"])

        @wa_router.api_route("/webhooks/whatsapp", methods=["GET"], include_in_schema=False)
        async def wa_get_verify(request: FastAPIRequest):
            adapter = getattr(app.state, "whatsapp_adapter", None)
            if adapter is None:
                raise HTTPException(503, "WhatsApp channel not initialised")
            return await adapter.handle_get_verify(request)

        @wa_router.api_route("/webhooks/whatsapp", methods=["POST"], include_in_schema=False)
        async def wa_post_payload(request: FastAPIRequest):
            adapter = getattr(app.state, "whatsapp_adapter", None)
            if adapter is None:
                raise HTTPException(503, "WhatsApp channel not initialised")
            raw_body = await request.body()
            payload = await request.json()
            sig = request.headers.get("X-Hub-Signature-256")
            return await adapter.handle_post_payload(payload, raw_body, sig)

        # Internal endpoint for the backend notification worker to send a
        # WhatsApp message directly (e.g. order updates).  Guarded by the
        # X-Service-Key header so only the backend can call it.
        class _WaSendRequest(BaseModel):
            wa_id: str = Field(..., description="Recipient WhatsApp ID (E.164 digits, no +)")
            message: str = Field(..., description="Plain text message body")

        @wa_router.post("/internal/whatsapp/send", include_in_schema=False)
        async def wa_send(request: FastAPIRequest, body: _WaSendRequest):
            key = request.headers.get("X-Service-Key", "")
            if key != config.get("internal_service_key") or not key:
                raise HTTPException(401, "Invalid service key")
            adapter = getattr(app.state, "whatsapp_adapter", None)
            port = getattr(app.state, "whatsapp_port", None)
            if port is None:
                raise HTTPException(503, "WhatsApp channel not initialised")
            wa_id = body.wa_id.strip().lstrip("+")
            await port.send_text(to=wa_id, body=body.message[:4096])
            return {"status": "sent", "wa_id": wa_id}

        app.include_router(wa_router)
        logger.info("WhatsApp channel routes registered (provider=%s, echo=%s) — adapter built at startup", config["wa_provider"], config["whatsapp_echo_mode"])

    return app


if __name__ == "__main__":
    import uvicorn

    cfg = _load_config()
    uvicorn.run(create_app(), host=cfg["gateway_host"], port=cfg["gateway_port"])

