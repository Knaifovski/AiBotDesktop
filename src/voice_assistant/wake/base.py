"""Интерфейс движка кодового слова. Движок можно заменить (openWakeWord → Porcupine) без правки контроллера."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..config import WakeWordConfig


@dataclass(frozen=True)
class WakeHit:
    phrase: str
    score: float


class WakeEngineError(Exception):
    pass


class WakeEngine(Protocol):
    def feed(self, frame: np.ndarray) -> list[WakeHit]: ...
    def apply_thresholds(self, words: list[WakeWordConfig]) -> None: ...
    def close(self) -> None: ...


class NullWakeEngine:
    """Заглушка: кодовое слово не детектируется (wake.engine = "none" или модели не найдены)."""

    def feed(self, frame: np.ndarray) -> list[WakeHit]:
        return []

    def apply_thresholds(self, words: list[WakeWordConfig]) -> None:
        return None

    def close(self) -> None:
        return None
