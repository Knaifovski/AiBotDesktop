"""Последовательное воспроизведение аудиочанков с мгновенной остановкой (FR-6.1, FR-5.5)."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from typing import Callable

import numpy as np

from ..config import Config
from .devices import OUTPUT_SAMPLE_RATE, AudioDeviceError, resolve_device
from .resample import resample

_BLOCK = 1024


class AudioPlayer:
    """Очередь аудио → звуковая карта. Работает в отдельном потоке.

    enqueue() можно звать из любого потока; stop() очищает очередь и немедленно
    прерывает текущий звук; wait_idle() — асинхронно ждёт, пока всё доиграет.
    """

    def __init__(self, get_cfg: Callable[[], Config], logger: logging.Logger | None = None) -> None:
        self._get_cfg = get_cfg
        self._log = logger or logging.getLogger(__name__)
        self._q: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue()
        self._stop_evt = threading.Event()
        self._stream = None
        self._stream_lock = threading.Lock()
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="audio-player", daemon=True)
        self._worker.start()

    # --- публичный API ---

    def enqueue(self, audio: np.ndarray, sample_rate: int) -> None:
        if self._closed:
            return
        self._q.put((np.asarray(audio, dtype=np.float32).reshape(-1), int(sample_rate)))

    def stop(self) -> None:
        """Прервать текущее воспроизведение и очистить очередь."""
        self._stop_evt.set()
        try:
            while True:
                self._q.get_nowait()
                self._q.task_done()
        except queue.Empty:
            pass
        # Забираем поток под замком и закрываем его здесь же: если воркер простаивает
        # между чанками, он сам поток не закроет, а переиспользовать aborted-поток нельзя.
        with self._stream_lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            for action in (stream.abort, stream.close):
                try:
                    action()
                except Exception:  # noqa: BLE001 - поток мог уже закрыться/упасть
                    pass

    async def wait_idle(self, poll_s: float = 0.02) -> None:
        while self._q.unfinished_tasks > 0:
            await asyncio.sleep(poll_s)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop()
        self._q.put(None)
        self._worker.join(timeout=2.0)

    # --- рабочий поток ---

    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                audio, sr = item
                self._stop_evt.clear()
                self._play(audio, sr)
            except Exception:  # noqa: BLE001 - плеер не должен умирать
                self._log.exception("Ошибка воспроизведения аудио")
            finally:
                self._q.task_done()

    def _play(self, audio: np.ndarray, sample_rate: int) -> None:
        if audio.size == 0:
            return
        cfg = self._get_cfg()
        stream = self._ensure_stream(cfg)
        if stream is None:
            return
        # поток открывается на родной частоте устройства вывода (не всегда 48 кГц) — ресемплим под неё
        out_sr = int(getattr(stream, "samplerate", 0) or OUTPUT_SAMPLE_RATE)
        if sample_rate != out_sr:
            audio = resample(audio, sample_rate, out_sr)
        volume = float(np.clip(cfg.audio.output_volume, 0.0, 2.0))
        if volume != 1.0:
            audio = audio * volume
        interrupted = False
        for i in range(0, audio.size, _BLOCK):
            if self._stop_evt.is_set():
                interrupted = True
                break
            block = np.ascontiguousarray(audio[i : i + _BLOCK], dtype=np.float32).reshape(-1, 1)
            try:
                stream.write(block)
            except Exception:  # noqa: BLE001
                if self._stop_evt.is_set():
                    interrupted = True
                else:
                    self._log.exception("Ошибка записи в аудиовыход")
                    self._close_stream()
                break
        if interrupted or self._stop_evt.is_set():
            self._close_stream()

    @staticmethod
    def _output_rates(sd, device: int | None) -> list[int]:
        """Кандидаты частот вывода: родная частота устройства, затем 48 и 44.1 кГц."""
        rates: list[int] = []
        try:
            info = sd.query_devices(device, "output") if device is not None else sd.query_devices(kind="output")
            native = int(round(float(info.get("default_samplerate", 0) or 0)))
            if native > 0:
                rates.append(native)
        except Exception:  # noqa: BLE001
            pass
        for rate in (OUTPUT_SAMPLE_RATE, 44_100):
            if rate not in rates:
                rates.append(rate)
        return rates

    def _ensure_stream(self, cfg: Config):
        with self._stream_lock:
            if self._stream is not None:
                return self._stream
        try:
            import sounddevice as sd  # type: ignore[import-not-found]

            device = resolve_device(cfg.audio.output_device, "output")
        except AudioDeviceError as exc:
            self._log.error("Аудиовыход недоступен: %s", exc)
            return None
        except Exception as exc:  # noqa: BLE001
            self._log.error("Не удалось открыть аудиовыход: %s", exc)
            return None
        stream = None
        errors: list[str] = []
        for sr in self._output_rates(sd, device):
            try:
                candidate = sd.OutputStream(
                    samplerate=sr,
                    channels=1,
                    dtype="float32",
                    blocksize=_BLOCK,
                    device=device,
                )
                candidate.start()
                stream = candidate
                break
            except Exception as exc:  # noqa: BLE001 - частота не подошла, пробуем следующую
                errors.append(f"{sr} Гц: {exc}")
        if stream is None:
            self._log.error("Не удалось открыть аудиовыход: %s", "; ".join(errors))
            return None
        with self._stream_lock:
            self._stream = stream
        return stream

    def _close_stream(self) -> None:
        with self._stream_lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
            except Exception:  # noqa: BLE001
                pass
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
