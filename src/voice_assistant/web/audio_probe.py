"""Звуковые операции веб-панели напрямую через sounddevice: проба микрофона, тест вывода, хвост лога."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from ..audio.devices import SAMPLE_RATE, AudioDeviceError, input_sample_rates, resolve_device
from ..audio.resample import resample

_BLOCK = 1280  # 80 мс при 16 кГц


async def probe_microphone(device_spec: str, duration_ms: int = 4000) -> np.ndarray:
    """Записать фрагмент с выбранного устройства ввода (16 кГц моно) и вернуть сэмплы float32."""
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise AudioDeviceError("sounddevice/PortAudio недоступна") from exc
    device = resolve_device(device_spec, "input")
    duration_s = max(0.5, min(duration_ms / 1000.0, 15.0))
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[np.ndarray] = asyncio.Queue()

    def _callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
        frame = np.array(indata[:, 0], dtype=np.float32, copy=True)
        try:
            loop.call_soon_threadsafe(q.put_nowait, frame)
        except RuntimeError:
            pass

    # устройство открываем на его родной частоте (на Windows 16 кГц часто не поддерживается),
    # а в 16 кГц для STT переводим уже записанный фрагмент
    stream = None
    capture_sr = 0
    errors: list[str] = []
    for candidate in input_sample_rates(sd, device):
        blocksize = max(64, int(round(candidate * 0.08)))
        try:
            stream = sd.InputStream(
                samplerate=candidate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                device=device,
                callback=_callback,
            )
            capture_sr = candidate
            break
        except Exception as exc:  # noqa: BLE001 - пробуем следующую частоту
            errors.append(f"{candidate} Гц: {exc}")
    if stream is None:
        raise AudioDeviceError("Не удалось открыть устройство ввода ни на одной частоте. " + "; ".join(errors))
    stream.start()
    frames: list[np.ndarray] = []
    try:
        deadline = loop.time() + duration_s
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                frames.append(await asyncio.wait_for(q.get(), min(remaining, 0.2)))
            except asyncio.TimeoutError:
                pass
    finally:
        try:
            stream.stop()
            stream.close()
        except Exception:  # noqa: BLE001
            pass
    audio = np.concatenate(frames).astype(np.float32) if frames else np.zeros(0, dtype=np.float32)
    if audio.size and capture_sr != SAMPLE_RATE:
        audio = resample(audio, capture_sr, SAMPLE_RATE)
    return audio


def compute_levels(audio: np.ndarray, chunk_ms: int = 100) -> list[float]:
    """RMS по окнам chunk_ms → список уровней 0..1 (для полосок уровня в UI)."""
    step = SAMPLE_RATE * chunk_ms // 1000
    if audio.size == 0:
        return []
    levels: list[float] = []
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    for i in range(0, x.size, step):
        chunk = x[i : i + step]
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))) if chunk.size else 0.0
        levels.append(round(min(1.0, rms * 4.0), 4))
    return levels


def _play_blocking(audio: np.ndarray, sample_rate: int, device_spec: str) -> None:
    import sounddevice as sd  # type: ignore[import-not-found]

    device = resolve_device(device_spec, "output")
    try:
        info = sd.query_devices(device, "output") if device is not None else sd.query_devices(kind="output")
        out_sr = int(round(float(info.get("default_samplerate", sample_rate))))
    except Exception:  # noqa: BLE001 - не смогли узнать частоту устройства — пробуем как есть
        out_sr = sample_rate
    data = np.asarray(audio, dtype=np.float32).reshape(-1)
    if out_sr != sample_rate:
        data = resample(data, sample_rate, out_sr)
    sd.play(data, out_sr, device=device)
    sd.wait()


async def play_on_device(audio: np.ndarray, sample_rate: int, device_spec: str) -> None:
    """Проиграть звук на конкретном устройстве вывода (не трогая основной AudioPlayer)."""
    await asyncio.to_thread(_play_blocking, np.asarray(audio, dtype=np.float32), int(sample_rate), device_spec)


def read_log_tail(path: str | Path, tail: int = 200, max_bytes: int = 256_000) -> list[str]:
    """Последние строки лог-файла (читаем только хвост файла)."""
    p = Path(path)
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
                f.readline()  # отбросить обрезанную строку
            data = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = data.splitlines()
    return lines[-tail:] if tail > 0 else []
