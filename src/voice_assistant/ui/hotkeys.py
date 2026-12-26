"""Глобальные горячие клавиши (FR-9.4, FR-9.5, FR-2.4). Требует extras: ui (pynput)."""

from __future__ import annotations

import logging
from typing import Callable

from ..config import HotkeysConfig


class HotkeyManager:
    def __init__(
        self,
        cfg: HotkeysConfig,
        post_event: Callable[[str], None],
        logger: logging.Logger | None = None,
    ) -> None:
        self._cfg = cfg
        self._post = post_event
        self._log = logger or logging.getLogger("voice_assistant.hotkeys")
        self._listener = None

    def start(self) -> None:
        try:
            from pynput import keyboard  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            self._log.warning("Глобальные горячие клавиши недоступны (pynput не установлен: %s)", exc)
            return
        mapping: dict[str, Callable[[], None]] = {}
        if self._cfg.toggle_mute:
            mapping[self._cfg.toggle_mute] = lambda: self._post("toggle_mute")
        if self._cfg.reset_session and self._cfg.reset_session not in mapping:
            mapping[self._cfg.reset_session] = lambda: self._post("reset_session")
        if self._cfg.abort and self._cfg.abort not in mapping:
            mapping[self._cfg.abort] = lambda: self._post("abort")
        if self._cfg.listen and self._cfg.listen not in mapping:
            mapping[self._cfg.listen] = lambda: self._post("listen")
        if not mapping:
            return
        try:
            self._listener = keyboard.GlobalHotKeys(mapping)
            self._listener.daemon = True
            self._listener.start()
            self._log.info(
                "Горячие клавиши: сказать %s, пауза %s, сброс сессии %s, отбой %s",
                self._cfg.listen,
                self._cfg.toggle_mute,
                self._cfg.reset_session,
                self._cfg.abort,
            )
        except Exception as exc:  # noqa: BLE001
            self._log.warning("Не удалось зарегистрировать горячие клавиши: %s", exc)
            self._listener = None

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:  # noqa: BLE001
                pass
            self._listener = None
