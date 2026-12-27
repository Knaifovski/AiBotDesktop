"""Захват короткого окна речи в режиме ожидания для активации через STT (wake.engine = "stt", FR-1.12).

Работает как лёгкий VAD-детектор: в ожидании копит пре-ролл, при начале речи собирает фразу до тишины
(или до максимума), затем отдаёт аудио контроллеру — тот распознаёт его через Whisper и нечётко сравнивает
с кодовыми словами. Никаких обученных моделей KWS не нужно.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Callable

import numpy as np

from ..config import Config
from ..vad import VadEngine


class SttWakeCapture:
    """VAD → окно фразы активации (пре-ролл + речь + тишина)."""

    def __init__(
        self,
        vad: VadEngine,
        get_cfg: Callable[[], Config],
        frame_ms: int = 80,
        logger: logging.Logger | None = None,
    ) -> None:
        self._vad = vad
        self._get_cfg = get_cfg
        self._frame_ms = frame_ms
        self._log = logger or logging.getLogger(__name__)
        self._pre: deque[np.ndarray] = deque(maxlen=4)
        self._capturing = False
        self._buf: list[np.ndarray] = []
        self._speech_ms = 0
        self._silence_ms = 0
        self._window_ms = 0
        self.min_speech_ms = 160  # короче — считаем шумом/щелчком

    @property
    def capturing(self) -> bool:
        return self._capturing

    def reset(self) -> None:
        self._pre.clear()
        self._buf = []
        self._capturing = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._window_ms = 0
        self._vad.reset()

    def _drop_capture(self) -> None:
        self._buf = []
        self._capturing = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._window_ms = 0

    def feed(self, frame: np.ndarray, now: float) -> np.ndarray | None:  # noqa: ARG002 - now для симметрии с CommandRecorder
        """Скормить кадр 80 мс; вернуть готовое окно аудио (float32 16 кГц) или None."""
        cfg = self._get_cfg()
        threshold = cfg.vad.threshold
        silence_limit_ms = cfg.wake.stt_silence_ms
        max_window_ms = int(cfg.wake.stt_max_window_s * 1000)
        preroll_n = max(1, cfg.wake.stt_preroll_ms // self._frame_ms)
        if self._pre.maxlen != preroll_n:
            self._pre = deque(list(self._pre)[-preroll_n:], maxlen=preroll_n)

        prob = self._vad.speech_prob(frame)
        is_speech = prob >= threshold

        if not self._capturing:
            if not is_speech:
                self._pre.append(frame)
                return None
            # начало речи: окно = пре-ролл (кадры до начала речи) + текущий кадр
            self._capturing = True
            self._buf = [*self._pre, frame]
            self._pre.clear()
            self._window_ms = len(self._buf) * self._frame_ms
            self._speech_ms = self._frame_ms
            self._silence_ms = 0
            self._log.debug(
                "STT-активация: VAD поймал речь (prob %.2f, порог %.2f), коплю окно (пре-ролл %d мс)",
                prob,
                threshold,
                (len(self._buf) - 1) * self._frame_ms,
            )
            return None

        self._buf.append(frame)
        self._window_ms += self._frame_ms
        if is_speech:
            self._speech_ms += self._frame_ms
            self._silence_ms = 0
        else:
            self._silence_ms += self._frame_ms

        # слишком короткий звук (щелчок/кашель) — выбрасываем окно, не гоняем в STT
        if self._speech_ms < self.min_speech_ms and self._silence_ms >= silence_limit_ms:
            self._log.debug(
                "STT-активация: слишком короткий звук (речь %d мс) — пропускаю", self._speech_ms
            )
            self._drop_capture()
            self._vad.reset()
            return None

        done_by_silence = self._speech_ms >= self.min_speech_ms and self._silence_ms >= silence_limit_ms
        done_by_max = self._window_ms >= max_window_ms
        if not (done_by_silence or done_by_max):
            return None

        enough_speech = self._speech_ms >= self.min_speech_ms
        audio = np.concatenate(self._buf).astype(np.float32) if enough_speech else None
        self._log.debug(
            "STT-активация: окно закрыто (%s): %.2f с, речи %.2f с → в Whisper",
            "по тишине" if done_by_silence else "по лимиту",
            self._window_ms / 1000.0,
            self._speech_ms / 1000.0,
        )
        self._drop_capture()
        self._vad.reset()
        return audio
