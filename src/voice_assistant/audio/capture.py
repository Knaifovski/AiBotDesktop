"""Источники аудиокадров 16 кГц моно (80 мс): микрофон через sounddevice и WAV-файл для отладки."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Config
from .devices import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, AudioDeviceError, resolve_device
from .resample import resample
from .wav import read_wav


class SoundDeviceSource:
    """FR-1.1: непрерывный фоновый захват микрофона. Кадры складываются в asyncio.Queue."""

    def __init__(self, get_cfg: Callable[[], Config], logger: logging.Logger | None = None) -> None:
        self._get_cfg = get_cfg
        self._log = logger or logging.getLogger(__name__)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._q: asyncio.Queue[np.ndarray] | None = None
        self._stream = None

    async def start(self) -> None:
        try:
            import sounddevice as sd  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise AudioDeviceError(
                "sounddevice/PortAudio недоступна. Установите зависимости проекта (на Linux: apt install libportaudio2)."
            ) from exc
        self._loop = asyncio.get_running_loop()
        self._q = asyncio.Queue(maxsize=64)
        cfg = self._get_cfg()
        device = resolve_device(cfg.audio.input_device, "input")
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            device=device,
            callback=self._callback,
        )
        self._stream.start()
        self._log.info("Микрофон открыт: устройство #%s", self._stream.device)

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self._log.debug("Аудиозахват: %s", status)
        frame = np.array(indata[:, 0], dtype=np.float32, copy=True)
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._push, frame)
        except RuntimeError:
            pass  # цикл уже остановлен

    def _push(self, frame: np.ndarray) -> None:
        if self._q is None:
            return
        try:
            self._q.put_nowait(frame)
        except asyncio.QueueFull:
            try:
                self._q.get_nowait()
            except asyncio.QueueEmpty:
                pass
            self._q.put_nowait(frame)

    async def get(self, timeout: float) -> np.ndarray | None:
        if self._q is None:
            # источник остановлен (пауза захвата/переоткрытие устройства) — не крутим цикл вхолостую
            await asyncio.sleep(min(timeout, 0.05))
            return None
        try:
            return await asyncio.wait_for(self._q.get(), timeout)
        except asyncio.TimeoutError:
            return None

    async def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                self._log.exception("Ошибка закрытия микрофона")
            self._stream = None
        self._q = None


class WavFrameSource:
    """Воспроизведение заранее записанного WAV как потока кадров (отладка без микрофона).

    Кадры отдаются без пауз, поэтому у источника собственные часы: каждый отданный
    кадр сдвигает время на 80 мс. Их получает Controller (clock=source.clock), иначе
    VAD-таймауты считались бы по реальному времени и запись бы не завершалась.
    """

    def __init__(self, path: str | Path) -> None:
        audio, sr = read_wav(path)
        if sr != SAMPLE_RATE:
            audio = resample(audio, sr, SAMPLE_RATE)
        frames = []
        for i in range(0, len(audio), FRAME_SAMPLES):
            chunk = audio[i : i + FRAME_SAMPLES]
            if chunk.size < FRAME_SAMPLES:
                chunk = np.concatenate([chunk, np.zeros(FRAME_SAMPLES - chunk.size, dtype=np.float32)])
            frames.append(chunk.astype(np.float32))
        self._frames = frames
        self._pos = 0
        self._clock_t = 0.0

    def clock(self) -> float:
        return self._clock_t

    async def start(self) -> None:
        self._pos = 0
        self._clock_t = 0.0

    async def stop(self) -> None:
        return None

    async def get(self, timeout: float) -> np.ndarray | None:
        if self._pos < len(self._frames):
            frame = self._frames[self._pos]
            self._pos += 1
            self._clock_t += FRAME_MS / 1000.0
            return frame
        await asyncio.sleep(min(timeout, 0.05))
        return None
