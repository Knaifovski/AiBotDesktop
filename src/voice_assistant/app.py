"""Сборка приложения из компонентов и запуск основного цикла (+ веб-панель, трей, хоткеи)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import logging.handlers
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from .audio.capture import SoundDeviceSource, WavFrameSource
from .audio.player import AudioPlayer
from .commands import CommandMatcher
from .config import Config, ConfigError, ConfigWatcher, load_config, resolve_api_key
from .core.controller import Controller
from .llm import LlmClient
from .sessions import SessionManager
from .stt import FasterWhisperStt
from .tts import SileroTts
from .vad import create_vad
from .wake.factory import create_wake_engine

_NOISY_LOGGERS = ("httpx", "httpcore", "openai", "faster_whisper", "urllib3", "soxr", "uvicorn", "starlette")


def setup_logging(cfg: Config) -> None:
    root = logging.getLogger()
    root.setLevel(cfg.app.log_level)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        log_path = Path(cfg.app.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=cfg.app.log_max_bytes,
            backupCount=cfg.app.log_backup_count,
            encoding="utf-8",
        )
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        root.addHandler(fh)
    except OSError as exc:
        root.warning("Не удалось открыть лог-файл %s: %s", cfg.app.log_file, exc)
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def build_controller(cfg: Config, *, wav_path: str | None = None, logger: logging.Logger | None = None) -> Controller:
    log = logger or logging.getLogger("voice_assistant")
    holder: dict[str, Controller] = {}

    def get_cfg() -> Config:
        return holder["controller"].cfg

    if wav_path:
        frame_source = WavFrameSource(wav_path)
        frame_source_factory = None
    else:
        frame_source = SoundDeviceSource(get_cfg, log)

        def frame_source_factory():  # noqa: ANN202 - фабрика для переоткрытия захвата (FR-10.8)
            return SoundDeviceSource(get_cfg, log)

    wake = create_wake_engine(cfg.wake, log)
    vad = create_vad(cfg.vad, log)
    stt = FasterWhisperStt(cfg.stt, log)
    tts = SileroTts(get_cfg, log)
    player = AudioPlayer(get_cfg, log)
    llm = LlmClient(get_cfg, log)
    controller = Controller(
        cfg,
        frame_source=frame_source,
        wake=wake,
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        player=player,
        matcher=CommandMatcher(cfg.commands),
        sessions=SessionManager(cfg.session, logger=log),
        logger=log,
        # при воспроизведении WAV время должно идти по кадрам, а не по стенным часам
        clock=frame_source.clock if isinstance(frame_source, WavFrameSource) else time.monotonic,
        frame_source_factory=frame_source_factory,
    )
    holder["controller"] = controller
    return controller


def _port_is_busy(host: str, port: int) -> bool:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((probe_host, port), timeout=0.3):
            return True
    except OSError:
        return False


async def _serve_web(server) -> None:  # noqa: ANN001 - uvicorn.Server
    try:
        await server.serve()
    except SystemExit:
        pass  # uvicorn не смог занять порт — уже залогировано предупреждением выше


async def _open_browser_when_ready(server, url: str) -> None:  # noqa: ANN001
    for _ in range(50):
        if getattr(server, "started", False):
            break
        await asyncio.sleep(0.1)
    else:
        return
    with contextlib.suppress(Exception):
        await asyncio.to_thread(webbrowser.open, url)


def run_app(config_path: str | None, wav_path: str | None = None, *, no_web: bool = False) -> int:
    try:
        cfg = load_config(config_path)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    setup_logging(cfg)
    log = logging.getLogger("voice_assistant")
    log.info("Запуск voice-assistant (конфиг: %s)", config_path or "значения по умолчанию")
    if not resolve_api_key(cfg.llm):
        log.warning(
            "API-ключ LLM не задан (llm.api_key или переменная %s) — запросы к LLM работать не будут",
            cfg.llm.api_key_env,
        )
    try:
        controller = build_controller(cfg, wav_path=wav_path)
    except Exception as exc:  # noqa: BLE001
        log.error("Не удалось собрать приложение: %s", exc)
        return 1

    watcher: ConfigWatcher | None = None
    if cfg.app.config_reload and config_path and Path(config_path).exists():
        watcher = ConfigWatcher(
            config_path,
            cfg.app.config_poll_interval_s,
            on_reload=controller.apply_config,
            on_error=lambda msg: log.error("Конфигурация не перезагружена: %s", msg),
            logger=log,
        )
        watcher.start()

    restart_requested = {"flag": False}

    def _request_restart() -> None:
        restart_requested["flag"] = True
        controller.request_stop()

    web_ui = None
    if cfg.web.enabled and not no_web:
        try:
            from .web.server import WebUI

            web_ui = WebUI(
                controller,
                config_path or "config.toml",
                watcher=watcher,
                on_restart=_request_restart,
                logger=logging.getLogger("voice_assistant.web"),
            )
        except Exception as exc:  # noqa: BLE001 - без веб-панели ассистент работает
            log.warning("Веб-интерфейс недоступен: %s", exc)
            web_ui = None

    hotkeys = None
    if cfg.hotkeys.enabled:
        from .ui.hotkeys import HotkeyManager

        hotkeys = HotkeyManager(cfg.hotkeys, controller.post_ui_event, log)
        hotkeys.start()

    tray = None
    if cfg.ui.tray:
        from .ui.tray import TrayIcon

        open_settings = (
            (lambda: webbrowser.open(web_ui.launch_url(cfg.web.host, cfg.web.port))) if web_ui is not None else None
        )
        tray = TrayIcon(controller, log, open_settings=open_settings)
        if not tray.start():
            tray = None

    def _handle_signal(signum, frame) -> None:  # noqa: ANN001, ARG001
        controller.request_stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    async def _main() -> None:
        server = None
        web_task: asyncio.Task[None] | None = None
        if web_ui is not None:
            if _port_is_busy(cfg.web.host, cfg.web.port):
                log.warning(
                    "Веб-интерфейс не запущен: порт %s:%s уже занят (возможно, ассистент уже запущен — "
                    "открой http://127.0.0.1:%s/ или смени web.port в config.toml)",
                    cfg.web.host,
                    cfg.web.port,
                    cfg.web.port,
                )
            else:
                try:
                    import uvicorn

                    uv_config = uvicorn.Config(
                        web_ui.app,
                        host=cfg.web.host,
                        port=cfg.web.port,
                        log_level="warning",
                        access_log=False,
                    )
                    server = uvicorn.Server(uv_config)
                    server.install_signal_handlers = lambda: None  # noqa: E731 - сигналы остаются за нами
                    web_task = asyncio.create_task(_serve_web(server))
                    url = web_ui.launch_url(cfg.web.host, cfg.web.port)
                    log.info("Веб-интерфейс: %s", url)
                    if cfg.web.host not in ("127.0.0.1", "localhost", "::1"):
                        log.info(
                            "Веб-интерфейс доступен в сети (%s:%s) — ссылка выше содержит токен доступа",
                            cfg.web.host,
                            cfg.web.port,
                        )
                    if cfg.web.open_browser:
                        asyncio.create_task(_open_browser_when_ready(server, url))
                except Exception as exc:  # noqa: BLE001
                    log.warning("Не удалось запустить веб-интерфейс: %s", exc)
                    server = None
                    web_task = None
        try:
            await controller.run()
        finally:
            if server is not None and web_task is not None:
                server.should_exit = True
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(web_task, timeout=5.0)

    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        pass
    finally:
        if watcher is not None:
            watcher.stop()
        if hotkeys is not None:
            hotkeys.stop()
        if tray is not None:
            tray.stop()

    if restart_requested["flag"]:
        log.info("Перезапуск приложения…")
        try:
            subprocess.Popen([sys.executable, "-m", "voice_assistant", *sys.argv[1:]], close_fds=True)
        except Exception:  # noqa: BLE001
            log.exception("Не удалось перезапустить приложение")
    return 0
