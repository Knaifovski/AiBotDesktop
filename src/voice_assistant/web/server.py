"""Веб-панель управления ассистентом: локальный HTTP API + статические файлы (FR-10).

Аутентификация: постоянный токен (файл web.token_file). Токен передаётся ссылкой
`/?token=…` (панель ставит http-only cookie) либо заголовком `X-VA-Token`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from .. import __version__
from ..audio.beep import make_beep
from ..audio.devices import (
    AudioDeviceError,
    list_devices,
    resolve_device,
)
from ..config import (
    SOFT_AUDIO_RESTART_PATHS,
    Config,
    ConfigError,
    ConfigWatcher,
    api_key_source,
    dump_config_toml,
    load_or_create_token,
    parse_config_toml,
    restart_required_changes,
    save_config_file,
    split_restart_changes,
    write_config_text,
)
from ..core.state import State, state_label
from ..llm import LlmError
from ..stt import SttError, is_silent_audio
from ..wake.factory import effective_wake_engine
from .audio_probe import compute_levels, play_on_device, probe_microphone, read_log_tail

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_FILES = {
    "app.js": "application/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
_TOKEN_COOKIE = "va_token"
_TOKEN_MAX_AGE = 365 * 24 * 3600
_TEST_PHRASE = "Привет! Я Саша. Проверка связи."
_TTS_TEST_PHRASE = "Привет! Я Саша. Так звучит мой голос."
_LLM_TEST_PROMPT = "Ответь одним коротким предложением: ты на связи?"
_BUSY_STATES = (State.LISTENING, State.FOLLOW_UP, State.PROCESSING, State.SPEAKING)

_UNAUTHORIZED_HTML = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Саша — доступ ограничен</title>
<style>body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:#0f172a;color:#e2e8f0;
display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0;padding:24px}
.card{max-width:520px;background:#1e293b;border-radius:16px;padding:28px 32px;line-height:1.55}
h1{font-size:20px;margin:0 0 12px}code{background:#0f172a;padding:2px 6px;border-radius:6px}</style></head>
<body><div class="card"><h1>Нужен токен доступа</h1>
<p>Панель управления ассистентом защищена токеном. Открой ссылку с токеном — она печатается в логе
при запуске ассистента (<code>Веб-интерфейс: http://…/?token=…</code>) и открывается из трея
пунктом «Открыть настройки».</p>
<p>После первого открытия по ссылке браузер запомнит доступ, и этой страницей можно будет
пользоваться по обычному адресу.</p></div></body></html>"""


class _ApiError(Exception):
    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        super().__init__(payload.get("message") or payload.get("error") or "error")
        self.status = status
        self.payload = payload


def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], value)
        else:
            dst[key] = value


def _validation_details(exc: ValidationError) -> list[str]:
    details: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "config"
        details.append(f"{loc}: {err.get('msg', 'ошибка')}")
    return details


class WebUI:
    """HTTP API и статика веб-панели. Все методы, меняющие состояние, работают в цикле контроллера."""

    def __init__(
        self,
        controller,  # noqa: ANN001 - Controller; протокол не нужен, тесты используют реальный контроллер с фейками
        config_path: str | Path,
        *,
        watcher: ConfigWatcher | None = None,
        on_restart: Callable[[], None] | None = None,
        token: str | None = None,
        clock: Callable[[], float] = time.time,
        probe_func: Callable[[str, int], Any] | None = None,
        play_on_device_func: Callable[[np.ndarray, int, str], Any] | None = None,
        list_devices_func: Callable[[], list[dict[str, Any]]] | None = None,
        resolve_device_func: Callable[[str, str], int | None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.controller = controller
        self.config_path = Path(config_path)
        self.watcher = watcher
        self.on_restart = on_restart
        self._log = logger or logging.getLogger("voice_assistant.web")
        self._probe_func = probe_func or probe_microphone
        self._play_on_device = play_on_device_func or play_on_device
        self._list_devices = list_devices_func or list_devices
        self._resolve_device = resolve_device_func or resolve_device
        self._probe_lock = asyncio.Lock()
        self._started_at = clock()
        self.token = token or load_or_create_token(controller.cfg.web.token_file)
        self.app = self._build_app()

    # --- адреса ---

    def launch_url(self, host: str | None = None, port: int | None = None) -> str:
        cfg_web = self.controller.cfg.web
        h = host or cfg_web.host
        p = int(port or cfg_web.port)
        shown = "127.0.0.1" if h in ("0.0.0.0", "::", "") else h
        return f"http://{shown}:{p}/?token={self.token}"

    # --- аутентификация ---

    def _is_authorized(self, request: Request) -> bool:
        supplied = request.headers.get("x-va-token") or request.cookies.get(_TOKEN_COOKIE)
        if supplied and secrets.compare_digest(str(supplied), self.token):
            return True
        q = request.query_params.get("token")
        return bool(q) and secrets.compare_digest(str(q), self.token)

    def _api(self, handler: Callable[[Request], Any]) -> Callable[[Request], Any]:
        async def wrapped(request: Request) -> Response:
            if not self._is_authorized(request):
                return JSONResponse(
                    {"ok": False, "error": "unauthorized", "message": "Нужен токен доступа к панели"},
                    status_code=401,
                )
            try:
                return await handler(request)
            except _ApiError as exc:
                return JSONResponse(exc.payload, status_code=exc.status)
            except Exception as exc:  # noqa: BLE001
                self._log.exception("Ошибка веб-API %s %s", request.method, request.url.path)
                return JSONResponse({"ok": False, "error": "internal", "message": str(exc)}, status_code=500)

        wrapped.__name__ = getattr(handler, "__name__", "wrapped")
        return wrapped

    async def _index(self, request: Request) -> Response:
        q = request.query_params.get("token")
        if q is not None and not secrets.compare_digest(str(q), self.token):
            return HTMLResponse(_UNAUTHORIZED_HTML, status_code=401)
        if not self._is_authorized(request):
            return HTMLResponse(_UNAUTHORIZED_HTML, status_code=401)
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        # no-cache: после обновления приложения панель не должна залипать со старым HTML/списком движков
        resp = HTMLResponse(html, headers={"Cache-Control": "no-cache"})
        if q is not None and request.cookies.get(_TOKEN_COOKIE) != self.token:
            resp.set_cookie(_TOKEN_COOKIE, self.token, max_age=_TOKEN_MAX_AGE, httponly=True, samesite="lax", path="/")
        return resp

    async def _static(self, request: Request) -> Response:
        name = request.path_params.get("name", "")
        media = _STATIC_FILES.get(name)
        path = _STATIC_DIR / name
        if media is None or not path.exists():
            return Response(status_code=404)
        return Response(path.read_text(encoding="utf-8"), media_type=media, headers={"Cache-Control": "no-cache"})

    async def _favicon(self, request: Request) -> Response:
        return Response(status_code=204)

    # --- состояние ---

    def _wake_models_status(self, cfg: Config) -> list[dict[str, Any]]:
        result = []
        base = Path(cfg.wake.model_dir)
        for w in cfg.wake.words:
            model_file = w.model or f"{w.phrase.lower()}.onnx"
            result.append(
                {
                    "phrase": w.phrase,
                    "model": model_file,
                    "threshold": w.threshold,
                    "primary": w.primary,
                    "exists": (base / model_file).exists(),
                }
            )
        return result

    @staticmethod
    def _api_key_info(cfg: Config) -> dict[str, Any]:
        source = api_key_source(cfg.llm)
        return {"set": source != "none", "source": source, "env_var": cfg.llm.api_key_env}

    async def _get_state(self, request: Request) -> Response:
        c = self.controller
        cfg = c.cfg
        session = c.sessions.current
        messages = session.messages if session is not None else []
        wake_effective = effective_wake_engine(cfg.wake)
        payload = {
            "ok": True,
            "state": c.state.value,
            "state_label": state_label(c.state),
            "busy": c.state in _BUSY_STATES,
            "session": {
                "id": session.id if session is not None else "",
                "messages": [
                    {"role": m.role, "content": m.content, "partial": m.partial} for m in messages[-30:]
                ],
            },
            "api_key": self._api_key_info(cfg),
            "wake_models_missing": [w["model"] for w in self._wake_models_status(cfg) if not w["exists"]],
            "wake_engine": wake_effective,  # фактический движок (с учётом авто-фолбэка openwakeword → stt)
            "wake_engine_configured": cfg.wake.engine,
            "wake_stt_fallback": cfg.wake.engine == "openwakeword" and wake_effective == "stt",
            "audio_devices": {"input": cfg.audio.input_device, "output": cfg.audio.output_device},
            "audio_error": getattr(c, "audio_error", None),
            "last_wake": getattr(c, "last_wake", None),
            "follow_up_ms": getattr(c, "follow_up_ms", None),
            "echo_mode": cfg.app.echo_mode,
            "stt_device": getattr(c.stt, "device_used", None),
            "last_turn": getattr(c, "last_turn", None),
            "hotkeys": {
                "enabled": cfg.hotkeys.enabled,
                "listen": cfg.hotkeys.listen,
                "toggle_mute": cfg.hotkeys.toggle_mute,
                "reset_session": cfg.hotkeys.reset_session,
                "abort": cfg.hotkeys.abort,
            },
            "version": __version__,
            "config_path": str(self.config_path),
            "uptime_s": round(max(0.0, time.time() - self._started_at), 1),
        }
        return JSONResponse(payload)

    # --- конфигурация ---

    def _config_payload(self, cfg: Config) -> dict[str, Any]:
        data = cfg.model_dump(mode="json")
        data["llm"]["api_key"] = ""  # ключ никогда не отдаём в API
        return {
            "ok": True,
            "config": data,
            "api_key": self._api_key_info(cfg),
            "wake_models": self._wake_models_status(cfg),
            "config_path": str(self.config_path),
            "soft_audio_paths": list(SOFT_AUDIO_RESTART_PATHS),
        }

    async def _get_config(self, request: Request) -> Response:
        return JSONResponse(self._config_payload(self.controller.cfg))

    def _validate_devices(self, old: Config, new: Config) -> str | None:
        checks = (
            ("input", old.audio.input_device, new.audio.input_device),
            ("output", old.audio.output_device, new.audio.output_device),
        )
        for kind, before, after in checks:
            if before == after:
                continue
            try:
                self._resolve_device(after, kind)
            except AudioDeviceError as exc:
                return str(exc)
            except Exception as exc:  # noqa: BLE001 - звуковая подсистема недоступна
                return f"Не удалось проверить устройство {after!r}: {exc}"
        return None

    def _persist_and_apply(self, old: Config, new: Config, *, raw_text: str | None = None) -> JSONResponse:
        try:
            if raw_text is not None:
                # пользовательский TOML сохраняем как есть (комментарии и форматирование)
                write_config_text(self.config_path, raw_text)
            else:
                save_config_file(self.config_path, new)
        except Exception as exc:  # noqa: BLE001
            raise _ApiError(500, {"ok": False, "error": "save", "message": f"Не удалось сохранить конфигурацию: {exc}"}) from exc
        changes = restart_required_changes(old, new)
        soft, hard = split_restart_changes(changes)
        self.controller.apply_config(new)
        if self.watcher is not None:
            self.watcher.sync_stamp()
        payload = self._config_payload(new)
        payload.update({"restart_required": hard, "audio_reinit": bool(soft), "changed": changes})
        return JSONResponse(payload)

    async def _put_config(self, request: Request) -> Response:
        body = await self._json_body(request)
        old = self.controller.cfg
        merged = old.model_dump(mode="json")
        _deep_merge(merged, body)
        # пустой api_key в запросе = «не менять» (GET /api/config всегда возвращает "")
        llm_body = body.get("llm")
        if isinstance(llm_body, dict) and not str(llm_body.get("api_key", "")).strip():
            merged["llm"]["api_key"] = old.llm.api_key
        try:
            new = Config.model_validate(merged)
        except ValidationError as exc:
            raise _ApiError(
                422, {"ok": False, "error": "validation", "details": _validation_details(exc)}
            ) from exc
        device_err = self._validate_devices(old, new)
        if device_err is not None:
            raise _ApiError(422, {"ok": False, "error": "device", "message": device_err})
        return self._persist_and_apply(old, new)

    async def _get_config_raw(self, request: Request) -> Response:
        if self.config_path.exists():
            try:
                text = self.config_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise _ApiError(500, {"ok": False, "error": "read", "message": str(exc)}) from exc
        else:
            text = dump_config_toml(self.controller.cfg)
        return JSONResponse({"ok": True, "text": text, "path": str(self.config_path)})

    async def _put_config_raw(self, request: Request) -> Response:
        body = await self._json_body(request)
        text = body.get("text")
        if not isinstance(text, str):
            raise _ApiError(400, {"ok": False, "error": "bad_request", "message": "Нужно поле text (строка TOML)"})
        try:
            new = parse_config_toml(text, source=str(self.config_path))
        except ConfigError as exc:
            raise _ApiError(422, {"ok": False, "error": "validation", "message": str(exc)}) from exc
        old = self.controller.cfg
        device_err = self._validate_devices(old, new)
        if device_err is not None:
            raise _ApiError(422, {"ok": False, "error": "device", "message": device_err})
        return self._persist_and_apply(old, new, raw_text=text)

    # --- устройства, логи ---

    async def _get_devices(self, request: Request) -> Response:
        cfg = self.controller.cfg
        try:
            devices = await asyncio.to_thread(self._list_devices)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(
                {
                    "ok": False,
                    "error": "devices",
                    "message": str(exc),
                    "input": [],
                    "output": [],
                    "current_input": cfg.audio.input_device,
                    "current_output": cfg.audio.output_device,
                }
            )
        inputs = [
            {"index": d["index"], "name": d["name"], "channels": d["max_input_channels"]}
            for d in devices
            if int(d.get("max_input_channels", 0)) > 0
        ]
        outputs = [
            {"index": d["index"], "name": d["name"], "channels": d["max_output_channels"]}
            for d in devices
            if int(d.get("max_output_channels", 0)) > 0
        ]
        return JSONResponse(
            {
                "ok": True,
                "input": inputs,
                "output": outputs,
                "current_input": cfg.audio.input_device,
                "current_output": cfg.audio.output_device,
            }
        )

    async def _get_logs(self, request: Request) -> Response:
        try:
            tail = int(request.query_params.get("tail", "200"))
        except ValueError:
            tail = 200
        tail = max(1, min(tail, 2000))
        log_file = self.controller.cfg.app.log_file
        lines = await asyncio.to_thread(read_log_tail, log_file, tail)
        return JSONResponse({"ok": True, "lines": lines, "log_file": log_file})

    # --- действия ---

    async def _post_actions(self, request: Request) -> Response:
        body = await self._json_body(request)
        action = str(body.get("action", ""))
        c = self.controller
        busy_msg = "Ассистент сейчас занят — дождись окончания ответа"
        if action == "toggle_mute":
            if c.state not in (State.IDLE, State.MUTED, State.FOLLOW_UP):
                raise _ApiError(409, {"ok": False, "error": "busy", "message": "Пауза доступна только в ожидании"})
            c.post_ui_event("toggle_mute")
        elif action == "abort":
            c.post_ui_event("abort")
        elif action == "listen":
            # FR-10.14: push-to-talk — начать запись команды (или завершить текущую досрочно)
            if c.state == State.MUTED:
                raise _ApiError(409, {"ok": False, "error": "muted", "message": "Прослушивание на паузе — сначала нажмите «Продолжить»"})
            if c.state not in (State.IDLE, State.LISTENING, State.FOLLOW_UP):
                raise _ApiError(409, {"ok": False, "error": "busy", "message": busy_msg})
            c.post_ui_event("listen")
        elif action == "new_session":
            if c.state not in (State.IDLE, State.MUTED, State.FOLLOW_UP):
                raise _ApiError(409, {"ok": False, "error": "busy", "message": busy_msg})
            c.post_ui_event("reset_session")
        elif action == "restart_audio":
            try:
                await c.restart_audio()
            except Exception as exc:  # noqa: BLE001
                raise _ApiError(422, {"ok": False, "error": "audio", "message": str(exc)}) from exc
        elif action == "restart_app":
            if self.on_restart is None:
                raise _ApiError(400, {"ok": False, "error": "not_supported", "message": "Перезапуск недоступен"})
            self._log.info("Перезапуск приложения по запросу из веб-интерфейса")
            self.on_restart()
            return JSONResponse({"ok": True, "restarting": True})
        else:
            raise _ApiError(400, {"ok": False, "error": "bad_request", "message": f"Неизвестное действие: {action}"})
        return JSONResponse({"ok": True, "action": action})

    # --- звук ---

    async def _post_mic_probe(self, request: Request) -> Response:
        body = await self._json_body(request, optional=True)
        c = self.controller
        if c.state in _BUSY_STATES:
            raise _ApiError(409, {"ok": False, "error": "busy", "message": "Ассистент сейчас занят — дождись окончания ответа"})
        if self._probe_lock.locked():
            raise _ApiError(409, {"ok": False, "error": "busy", "message": "Проверка микрофона уже идёт"})
        device_spec = str(body.get("device") or "default")
        try:
            duration_ms = int(body.get("duration_ms", 4000))
        except (TypeError, ValueError):
            duration_ms = 4000
        async with self._probe_lock:
            try:
                self._resolve_device(device_spec, "input")
            except AudioDeviceError as exc:
                raise _ApiError(422, {"ok": False, "error": "device", "message": str(exc)}) from exc
            audio = np.zeros(0, dtype=np.float32)
            try:
                await c.pause_capture()
                try:
                    audio = np.asarray(await self._probe_func(device_spec, duration_ms), dtype=np.float32).reshape(-1)
                finally:
                    with contextlib.suppress(Exception):
                        await c.resume_capture()
            except AudioDeviceError as exc:
                raise _ApiError(422, {"ok": False, "error": "device", "message": str(exc)}) from exc
            except Exception as exc:  # noqa: BLE001
                self._log.exception("Ошибка пробы микрофона")
                raise _ApiError(500, {"ok": False, "error": "probe", "message": str(exc)}) from exc
            rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if audio.size else 0.0
            # тишину в STT не гоняем: whisper на пустом звуке любит «галлюцинировать» фразы
            silent = audio.size < 1600 or is_silent_audio(audio, 0.001)
            text: str | None = None
            stt_error: str | None = None
            if not silent:
                try:
                    text = (await c.transcribe(audio) or "").strip()
                except SttError as exc:
                    stt_error = str(exc)
                except Exception as exc:  # noqa: BLE001
                    stt_error = str(exc)
            return JSONResponse(
                {
                    "ok": True,
                    "levels": compute_levels(audio),
                    "duration_s": round(audio.size / 16_000.0, 2),
                    "rms": round(rms, 4),
                    "silent": silent,
                    "text": text,
                    "stt_error": stt_error,
                }
            )

    async def _post_output_test(self, request: Request) -> Response:
        body = await self._json_body(request, optional=True)
        c = self.controller
        if c.state in _BUSY_STATES:
            raise _ApiError(409, {"ok": False, "error": "busy", "message": "Ассистент сейчас занят — дождись окончания ответа"})
        device_spec = str(body.get("device") or "default")
        try:
            self._resolve_device(device_spec, "output")
        except AudioDeviceError as exc:
            raise _ApiError(422, {"ok": False, "error": "device", "message": str(exc)}) from exc
        used_tts = True
        note = "Проверочная фраза проиграна"
        audio: np.ndarray
        sr = 48_000
        try:
            raw = await asyncio.to_thread(c.tts.synthesize, _TEST_PHRASE)
            audio, sr = np.asarray(raw[0], dtype=np.float32), int(raw[1])
        except Exception as exc:  # noqa: BLE001 - TTS недоступен → хотя бы блип
            used_tts = False
            note = f"Синтез речи недоступен ({exc}) — проигран только звуковой сигнал"
            audio = make_beep(880, 400, 0.3, 48_000)
        try:
            await self._play_on_device(audio, sr, device_spec)
        except AudioDeviceError as exc:
            raise _ApiError(422, {"ok": False, "error": "device", "message": str(exc)}) from exc
        except Exception as exc:  # noqa: BLE001
            raise _ApiError(500, {"ok": False, "error": "playback", "message": str(exc)}) from exc
        return JSONResponse({"ok": True, "used_tts": used_tts, "message": note})

    async def _post_tts_test(self, request: Request) -> Response:
        body = await self._json_body(request, optional=True)
        c = self.controller
        if c.state in _BUSY_STATES:
            raise _ApiError(409, {"ok": False, "error": "busy", "message": "Ассистент сейчас занят — дождись окончания ответа"})
        text = str(body.get("text") or _TTS_TEST_PHRASE).strip() or _TTS_TEST_PHRASE
        try:
            raw = await asyncio.to_thread(c.tts.synthesize, text)
            audio, sr = np.asarray(raw[0], dtype=np.float32), int(raw[1])
        except Exception as exc:  # noqa: BLE001
            raise _ApiError(422, {"ok": False, "error": "tts", "message": str(exc)}) from exc
        c.player.enqueue(audio, sr)
        return JSONResponse({"ok": True, "duration_s": round(audio.size / max(sr, 1), 2), "text": text})

    async def _post_llm_test(self, request: Request) -> Response:
        t0 = time.perf_counter()
        first: float | None = None
        parts: list[str] = []
        messages = [{"role": "user", "content": _LLM_TEST_PROMPT}]
        gen = self.controller.llm.stream(messages)
        try:
            async for delta in gen:
                if first is None:
                    first = time.perf_counter() - t0
                parts.append(delta)
                if sum(len(p) for p in parts) >= 300:
                    break
        except LlmError as exc:
            return JSONResponse({"ok": False, "error": "llm", "kind": exc.kind, "message": exc.detail or exc.kind})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": "llm", "kind": "other", "message": str(exc)})
        finally:
            aclose = getattr(gen, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()
        reply = "".join(parts).strip()
        return JSONResponse(
            {
                "ok": True,
                "reply": reply,
                "first_token_ms": round((first or 0.0) * 1000),
                "total_ms": round((time.perf_counter() - t0) * 1000),
            }
        )

    # --- служебное ---

    async def _json_body(self, request: Request, *, optional: bool = False) -> dict[str, Any]:
        try:
            data = await request.json()
        except Exception as exc:  # noqa: BLE001
            if optional:
                return {}
            raise _ApiError(400, {"ok": False, "error": "bad_request", "message": "Ожидался JSON"}) from exc
        if not isinstance(data, dict):
            raise _ApiError(400, {"ok": False, "error": "bad_request", "message": "Ожидался JSON-объект"})
        return data

    def _build_app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/", self._index, methods=["GET"]),
                Route("/static/{name}", self._static, methods=["GET"]),
                Route("/favicon.ico", self._favicon, methods=["GET"]),
                Route("/api/state", self._api(self._get_state), methods=["GET"]),
                Route("/api/config", self._api(self._get_config), methods=["GET"]),
                Route("/api/config", self._api(self._put_config), methods=["PUT"]),
                Route("/api/config/raw", self._api(self._get_config_raw), methods=["GET"]),
                Route("/api/config/raw", self._api(self._put_config_raw), methods=["PUT"]),
                Route("/api/devices", self._api(self._get_devices), methods=["GET"]),
                Route("/api/logs", self._api(self._get_logs), methods=["GET"]),
                Route("/api/actions", self._api(self._post_actions), methods=["POST"]),
                Route("/api/audio/mic-probe", self._api(self._post_mic_probe), methods=["POST"]),
                Route("/api/audio/output-test", self._api(self._post_output_test), methods=["POST"]),
                Route("/api/tts-test", self._api(self._post_tts_test), methods=["POST"]),
                Route("/api/llm-test", self._api(self._post_llm_test), methods=["POST"]),
            ]
        )
