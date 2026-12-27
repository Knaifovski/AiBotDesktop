"""Трей-иконка со состоянием ассистента (FR-9.6). Требует extras: ui (pystray, Pillow)."""

from __future__ import annotations

import logging
import sys
from typing import Callable

from ..core.state import State, state_label

_COLORS = {
    State.IDLE: (90, 110, 140),
    State.LISTENING: (46, 160, 67),
    State.FOLLOW_UP: (32, 148, 136),
    State.PROCESSING: (210, 150, 40),
    State.SPEAKING: (50, 120, 220),
    State.ABORTING: (200, 50, 50),
    State.MUTED: (110, 110, 110),
}


class TrayIcon:
    def __init__(
        self,
        controller,  # noqa: ANN001
        logger: logging.Logger | None = None,
        open_settings: Callable[[], None] | None = None,
    ) -> None:
        self._controller = controller
        self._log = logger or logging.getLogger("voice_assistant.tray")
        self._open_settings = open_settings
        self._icon = None
        self._pystray = None

    def _make_image(self, state: State):
        from PIL import Image, ImageDraw  # type: ignore[import-not-found]

        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((4, 4, 60, 60), fill=_COLORS.get(state, (90, 110, 140)))
        draw.ellipse((22, 22, 42, 42), fill=(255, 255, 255, 255))
        return img

    def _make_menu(self, pystray):  # noqa: ANN001
        c = self._controller
        MenuItem = pystray.MenuItem
        items = [MenuItem(lambda item: f"Состояние: {state_label(c.state)}", None, enabled=False)]
        if self._open_settings is not None:
            items.append(MenuItem("Открыть настройки", self._on_open_settings, default=True))
        items += [
            pystray.Menu.SEPARATOR,
            MenuItem("Пауза / продолжить прослушивание", lambda icon, item: c.post_ui_event("toggle_mute")),
            MenuItem("Сбросить сессию", lambda icon, item: c.post_ui_event("reset_session")),
            MenuItem("Отбой", lambda icon, item: c.post_ui_event("abort")),
            pystray.Menu.SEPARATOR,
            MenuItem("Выход", lambda icon, item: c.post_ui_event("quit")),
        ]
        return pystray.Menu(*items)

    def _on_open_settings(self, icon, item) -> None:  # noqa: ANN001, ARG002
        if self._open_settings is None:
            return
        try:
            self._open_settings()
        except Exception:  # noqa: BLE001
            self._log.exception("Не удалось открыть настройки")

    def start(self) -> bool:
        if sys.platform == "darwin":
            self._log.warning(
                "Трей-иконка на macOS требует главного потока и здесь не поддерживается — работаю без трея"
            )
            return False
        try:
            import pystray  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            self._log.warning("Трей недоступен (pystray/Pillow не установлены: %s) — работаю без иконки", exc)
            return False
        try:
            self._pystray = pystray
            state = self._controller.state
            self._icon = pystray.Icon(
                "voice-assistant",
                self._make_image(state),
                f"Voice Assistant — {state_label(state)}",
                menu=self._make_menu(pystray),
            )
            self._controller.states.add_listener(self._on_state)
            self._icon.run_detached()
        except Exception as exc:  # noqa: BLE001
            self._log.warning("Не удалось показать трей-иконку: %s", exc)
            self._icon = None
            return False
        return True

    def _on_state(self, old: State, new: State) -> None:
        icon = self._icon
        if icon is None:
            return
        try:
            icon.icon = self._make_image(new)
            icon.title = f"Voice Assistant — {state_label(new)}"
            icon.update_menu()
        except Exception:  # noqa: BLE001
            self._log.debug("Не удалось обновить трей-иконку", exc_info=True)

    def stop(self) -> None:
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:  # noqa: BLE001
                pass
            self._icon = None
