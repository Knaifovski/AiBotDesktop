"""Состояния ассистента и их отображение (FR-1.6, FR-9.6)."""

from __future__ import annotations

import logging
import threading
from enum import Enum
from typing import Callable


class State(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    FOLLOW_UP = "follow_up"  # окно продолжения после ответа (D-038)
    PROCESSING = "processing"
    SPEAKING = "speaking"
    ABORTING = "aborting"
    MUTED = "muted"


STATE_LABELS_RU: dict[State, str] = {
    State.IDLE: "ожидание",
    State.LISTENING: "слушаю",
    State.FOLLOW_UP: "жду продолжения",
    State.PROCESSING: "обработка",
    State.SPEAKING: "говорю",
    State.ABORTING: "отбой",
    State.MUTED: "пауза",
}


def state_label(state: State) -> str:
    return STATE_LABELS_RU[state]


class StateTracker:
    """Хранит текущее состояние, логирует переходы и уведомляет подписчиков (трей и т.п.)."""

    def __init__(self, logger: logging.Logger | None = None, initial: State = State.IDLE) -> None:
        self._state = initial
        self._log = logger or logging.getLogger(__name__)
        self._listeners: list[Callable[[State, State], None]] = []
        self._lock = threading.Lock()

    @property
    def state(self) -> State:
        return self._state

    def add_listener(self, fn: Callable[[State, State], None]) -> None:
        self._listeners.append(fn)

    def set(self, new: State) -> None:
        with self._lock:
            old = self._state
            if old == new:
                return
            self._state = new
        self._log.info("Состояние: %s → %s", state_label(old), state_label(new))
        for fn in list(self._listeners):
            try:
                fn(old, new)
            except Exception:  # noqa: BLE001 - слушатель не должен ломать FSM
                self._log.exception("Ошибка в слушателе состояния")
