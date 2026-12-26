"""Глобальные горячие клавиши (FR-9.4, FR-9.5, FR-2.4, FR-10.14). Требует extras: ui (pynput)."""

from __future__ import annotations

import logging
from typing import Callable

from ..config import HotkeysConfig


def normalize_hotkey(combo: str) -> str:
    """Приводит комбинацию к формату pynput: «<ctrl>+<alt>+space» → «<ctrl>+<alt>+<space>».

    pynput требует, чтобы специальные клавиши были в угловых скобках: «<space>», «<tab>», «<f5>».
    Голое слово длиннее одной буквы (например, «space» из старых конфигов) вызывает ValueError
    при разборе и отключает все горячие клавиши — поэтому нормализуем.
    """
    parts: list[str] = []
    for raw in combo.split("+"):
        part = raw.strip()
        if not part:
            continue
        low = part.lower()
        if part.startswith("<") and part.endswith(">") and len(part) > 2:
            parts.append(f"<{low[1:-1]}>")
        elif len(part) == 1:
            parts.append(low)
        else:
            parts.append(f"<{low}>")
    return "+".join(parts)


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
        combos = [
            (self._cfg.listen, "listen"),
            (self._cfg.toggle_mute, "toggle_mute"),
            (self._cfg.reset_session, "reset_session"),
            (self._cfg.abort, "abort"),
        ]
        mapping: dict[str, Callable[[], None]] = {}
        for raw, event in combos:
            if not raw or not raw.strip():
                continue
            combo = normalize_hotkey(raw)
            if combo in mapping:
                self._log.warning("Горячая клавиша %s указана дважды — второе действие %s пропущено", combo, event)
                continue
            mapping[combo] = lambda ev=event: self._post(ev)
        if not mapping:
            return
        try:
            self._listener = keyboard.GlobalHotKeys(mapping)
            self._listener.daemon = True
            self._listener.start()
            self._log.info(
                "Горячие клавиши: сказать %s, пауза %s, сброс сессии %s, отбой %s",
                normalize_hotkey(self._cfg.listen),
                normalize_hotkey(self._cfg.toggle_mute),
                normalize_hotkey(self._cfg.reset_session),
                normalize_hotkey(self._cfg.abort),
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
