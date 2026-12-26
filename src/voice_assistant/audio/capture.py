"""Источники аудиокадров 16 кГц моно (80 мс): микрофон через sounddevice и WAV-файл для отладки."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Config
from .devices import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, AudioDeviceError, input_sample_rates, resolve_device
from .resample import FrameResampler, resample
from .wav import read_wav


class SoundDeviceSource:
    """FR-1.1: непрерывный фоновый захват микрофона. Кадры 16 кГц/80 мс складываются в asyncio.Queue.

    Микрофон открывается на родной частоте устройства (на Windows 16 кГц часто не поддерживается —
    PortAudio «Invalid sample rate»), а в конвейер кадры приходят уже ресемплированными в 16 кГц.
    """

    def __init__(self, get_cfg: Callable[[], Config], logger: logging.Logger | None = None) -> None:
        self._get_cfg = get_cfg
        self._log = logger or logging.getLogger(__name__)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._q: asyncio.Queue[np.ndarray] | None = None
        self._stream = None
        self._framer: FrameResampler | None = None
        self.capture_sr: int | None = None  # фактическая частота открытого потока (для логов и тестов)

    @staticmethod
    def _open_stream(sd, device: int | None, callback) -> tuple[object, int]:  # noqa: ANN001
        """Открыть InputStream: сначала на родной частоте устройства, затем на стандартных."""
        errors: list[str] = []
        for sr in input_sample_rates(sd, device):
            blocksize = max(64, int(round(sr * FRAME_MS / 1000.0)))
            try:
                stream = sd.InputStream(
                    samplerate=sr,
                    channels=1,
                    dtype="float32",
                    blocksize=blocksize,
                    device=device,
                    callback=callback,
                )
                return stream, sr
            except Exception as exc:  # noqa: BLE001 - пробуем следующую частоту
                errors.append(f"{sr} Гц: {exc}")
        raise AudioDeviceError("Не удалось открыть микрофон ни на одной частоте. " + "; ".join(errors))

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
        stream, capture_sr = self._open_stream(sd, device, self._callback)
        self._stream = stream
        self.capture_sr = capture_sr
        self._framer = FrameResampler(capture_sr, SAMPLE_RATE, FRAME_SAMPLES)
        stream.start()
        if capture_sr == SAMPLE_RATE:
            self._log.info("Микрофон открыт: устройство #%s, %d Гц", stream.device, capture_sr)
        else:
            self._log.info(
                "Микрофон открыт: устройство #%s, %d Гц → %d Гц (ресемплинг)",
                stream.device,
                capture_sr,
                SAMPLE_RATE,
            )

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self._log.debug("Аудиозахват: %s", status)
        block = np.array(indata[:, 0], dtype=np.float32, copy=True)
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._on_block, block)
        except RuntimeError:
            pass  # цикл уже остановлен

    def _on_block(self, block: np.ndarray) -> None:
        """Блок с частоты устройства → кадры 16 кГц/80 мс в очередь (выполняется в потоке цикла)."""
        framer = self._framer
        if framer is None or self._q is None:
            return
        for frame in framer.feed(block):
            self._push(frame)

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
        self._framer = None
        self.capture_sr = None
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
