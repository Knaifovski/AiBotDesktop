"""Запись команды после активации: отбрасывание преролла, VAD-тишина, лимит длительности (FR-2.1–2.3, FR-1.10)."""

from __future__ import annotations

from enum import Enum

import numpy as np

from ..config import VadConfig
from ..vad import VadEngine


class RecorderEvent(str, Enum):
    CONTINUE = "continue"
    DONE = "done"
    NO_SPEECH = "no_speech"


class CommandRecorder:
    """Конечный автомат записи одной команды.

    start(now) → feed(frame, now) на каждом кадре (80 мс) → событие DONE/NO_SPEECH.
    После DONE аудио команды доступно в .audio (речь без ведущей и хвостовой тишины).
    """

    def __init__(self, vad: VadEngine, cfg: VadConfig, frame_ms: int = 80) -> None:
        self._vad = vad
        self._cfg = cfg
        self._frame_ms = frame_ms
        self._active = False
        self._started_at = 0.0
        self._buf: list[np.ndarray] = []
        self._speech_ms = 0
        self._speech_started = False
        self._first_speech_idx: int | None = None
        self._last_speech_idx: int | None = None
        self._last_speech_at: float | None = None
        self._result: np.ndarray | None = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def has_audio(self) -> bool:
        return self._result is not None and self._result.size > 0

    @property
    def audio(self) -> np.ndarray | None:
        return self._result

    @property
    def duration_s(self) -> float:
        if self._result is None:
            return 0.0
        return self._result.size / 16_000.0

    def start(self, now: float) -> None:
        self._vad.reset()
        self._active = True
        self._started_at = now
        self._buf = []
        self._speech_ms = 0
        self._speech_started = False
        self._first_speech_idx = None
        self._last_speech_idx = None
        self._last_speech_at = None
        self._result = None

    def cancel(self) -> None:
        self._active = False
        self._result = None

    def finish(self) -> np.ndarray | None:
        """Досрочно завершить запись (конец файла, ручное прерывание) и забрать аудио."""
        if self._active:
            self._finish(ok=self._speech_started)
        result, self._result = self._result, None
        self._active = False
        return result

    def feed(self, frame: np.ndarray, now: float) -> RecorderEvent:
        if not self._active:
            return RecorderEvent.CONTINUE

        elapsed_ms = (now - self._started_at) * 1000.0
        # FR-1.10: первые preroll_discard_ms после активации не попадают в запись (блип).
        if elapsed_ms + 1e-6 < self._cfg.preroll_discard_ms:
            return RecorderEvent.CONTINUE

        idx = len(self._buf)
        self._buf.append(np.asarray(frame, dtype=np.float32))
        prob = self._vad.speech_prob(frame)
        is_speech = prob >= self._cfg.threshold

        if is_speech:
            self._speech_ms += self._frame_ms
            if self._first_speech_idx is None:
                self._first_speech_idx = idx
            self._last_speech_idx = idx
            if not self._speech_started and self._speech_ms >= self._cfg.min_speech_ms:
                self._speech_started = True
            if self._speech_started:
                self._last_speech_at = now

        if self._speech_started and self._last_speech_at is not None:
            if (now - self._last_speech_at) * 1000.0 >= self._cfg.silence_ms:
                self._finish(ok=True)
                return RecorderEvent.DONE

        collected_ms = len(self._buf) * self._frame_ms
        if collected_ms >= self._cfg.max_record_s * 1000.0:
            if self._speech_started:
                self._finish(ok=True)
                return RecorderEvent.DONE
            self._finish(ok=False)
            return RecorderEvent.NO_SPEECH

        if not self._speech_started and elapsed_ms >= self._cfg.no_speech_timeout_ms:
            self._finish(ok=False)
            return RecorderEvent.NO_SPEECH

        return RecorderEvent.CONTINUE

    def _finish(self, ok: bool) -> None:
        self._active = False
        if ok and self._first_speech_idx is not None and self._last_speech_idx is not None:
            frames = self._buf[self._first_speech_idx : self._last_speech_idx + 1]
            self._result = np.concatenate(frames).astype(np.float32) if frames else None
        else:
            self._result = None
