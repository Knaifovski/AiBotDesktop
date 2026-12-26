"""Клиент LLM: OpenAI-совместимый endpoint (DeepSeek по умолчанию), стриминг, обработка ошибок (FR-4)."""

from __future__ import annotations

import importlib
import logging
from typing import AsyncIterator, Callable, Literal

from .config import Config, LlmConfig, resolve_api_key

ErrorKind = Literal["auth", "rate_limit", "network", "other"]


class LlmError(Exception):
    def __init__(self, kind: ErrorKind, detail: str = "") -> None:
        super().__init__(detail or kind)
        self.kind: ErrorKind = kind
        self.detail = detail


def _http_module():
    """openai SDK 3.x работает через httpx2, более старые версии — через httpx."""
    for name in ("httpx2", "httpx"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("Не найден ни httpx2, ни httpx (нужны для openai SDK)")


def _transport_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = []
    for name in ("httpx2", "httpx"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        err = getattr(mod, "TransportError", None)
        if isinstance(err, type) and issubclass(err, BaseException):
            errors.append(err)
    return tuple(errors)


def _map_error(exc: Exception) -> LlmError:
    import openai

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return LlmError("auth", f"HTTP {getattr(exc, 'status_code', 401)}: {exc}")
    if isinstance(exc, openai.RateLimitError):
        return LlmError("rate_limit", f"HTTP 429: {exc}")
    network_errors: tuple[type[BaseException], ...] = (
        openai.APITimeoutError,
        openai.APIConnectionError,
        *_transport_errors(),
    )
    if isinstance(exc, network_errors):
        return LlmError("network", f"{type(exc).__name__}: {exc}")
    if isinstance(exc, openai.APIStatusError):
        return LlmError("other", f"HTTP {exc.status_code}: {exc.message}")
    return LlmError("other", f"{type(exc).__name__}: {exc}")


class LlmClient:
    """Потоковый клиент чата. Конфиг читается на каждый запрос — hot-reload работает без пересоздания."""

    def __init__(self, get_cfg: Callable[[], Config], logger: logging.Logger | None = None) -> None:
        self._get_cfg = get_cfg
        self._log = logger or logging.getLogger(__name__)
        self._client = None
        self._fingerprint: tuple | None = None

    def _get_client(self, cfg: LlmConfig, key: str):
        import openai

        fp = (cfg.base_url, key, cfg.timeout_s, cfg.connect_timeout_s, cfg.max_retries)
        if self._client is None or self._fingerprint != fp:
            timeout = _http_module().Timeout(cfg.timeout_s, connect=cfg.connect_timeout_s)
            self._client = openai.AsyncOpenAI(
                api_key=key,
                base_url=cfg.base_url,
                timeout=timeout,
                max_retries=cfg.max_retries,
            )
            self._fingerprint = fp
        return self._client

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        cfg = self._get_cfg().llm
        key = resolve_api_key(cfg)
        if not key:
            raise LlmError(
                "auth",
                f"API-ключ не задан: впишите llm.api_key в config.toml или задайте переменную окружения {cfg.api_key_env}",
            )
        client = self._get_client(cfg, key)
        try:
            stream = await client.chat.completions.create(
                model=cfg.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                stream=True,
            )
        except LlmError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _map_error(exc) from exc
        try:
            async for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                content = getattr(delta, "content", None) if delta is not None else None
                if content:
                    yield content
        except Exception as exc:  # noqa: BLE001
            raise _map_error(exc) from exc
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:  # noqa: BLE001
                    pass
