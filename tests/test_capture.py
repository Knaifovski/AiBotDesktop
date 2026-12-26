"""Тесты захвата с «родной» частотой устройства (эмуляция Windows-микрофона, не поддерживающего 16 кГц)."""

from __future__ import annotations

import asyncio
import sys

import numpy as np

from fakes import make_cfg

from voice_assistant.audio.capture import SoundDeviceSource
from voice_assistant.audio.resample import FrameResampler
from voice_assistant.web.audio_probe import probe_microphone


class FakeInputStream:
    """Эмулятор sd.InputStream: часть частот «не поддерживается» (как WASAPI на Windows)."""

    def __init__(self, sd: "FakeSD", samplerate: int, channels: int, dtype: str, blocksize: int, device, callback) -> None:
        if samplerate in sd.reject_rates:
            raise RuntimeError("Error opening InputStream: Invalid sample rate [PaErrorCode -9997]")
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.device = 0 if device is None else device
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False
        sd.streams.append(self)

    def start(self) -> None:
        self.started = True
        if self._sd_emit is not None:
            data = self._sd_emit.reshape(-1, 1)
            self.callback(data, data.shape[0], None, None)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class FakeSD:
    def __init__(self, default_samplerate: float = 48_000.0, reject_rates: set[int] | None = None) -> None:
        self.default_samplerate = default_samplerate
        self.reject_rates = reject_rates or set()
        self.streams: list[FakeInputStream] = []

    def query_devices(self, device=None, kind=None):  # noqa: ANN001, ARG002
        return {"name": "Fake Mic", "default_samplerate": self.default_samplerate, "max_input_channels": 1}

    def InputStream(self, *, samplerate, channels, dtype, blocksize, device, callback) -> FakeInputStream:  # noqa: N802
        stream = FakeInputStream(self, samplerate, channels, dtype, blocksize, device, callback)
        stream._sd_emit = getattr(self, "emit_on_start", None)  # noqa: SLF001
        return stream


async def test_source_opens_native_rate_and_resamples_to_16k(monkeypatch):
    fake = FakeSD(default_samplerate=48_000.0, reject_rates={16_000})
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    src = SoundDeviceSource(lambda: make_cfg())
    await src.start()
    try:
        assert src.capture_sr == 48_000
        stream = fake.streams[-1]
        assert stream.samplerate == 48_000
        assert stream.blocksize == 3_840  # 80 мс при 48 кГц
        assert stream.started

        n = stream.blocksize
        t = np.arange(n, dtype=np.float32) / 48_000.0
        block = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)
        for _ in range(10):
            stream.callback(block, n, None, None)
        await asyncio.sleep(0.02)  # даём циклу выполнить call_soon_threadsafe-колбэки

        frames = []
        while True:
            frame = await src.get(0.05)
            if frame is None:
                break
            frames.append(frame)
        assert 8 <= len(frames) <= 10  # ~10 блоков по 80 мс → ~10 кадров (с задержкой фильтра soxr)
        assert all(f.shape == (1280,) and f.dtype == np.float32 for f in frames)
        assert float(np.sqrt(np.mean(np.square(frames[0])))) > 0.05
    finally:
        await src.stop()
    assert src.capture_sr is None


async def test_source_falls_back_to_next_supported_rate(monkeypatch):
    # устройство «умеет» только 44.1 кГц: 96 кГц (родная), 48, 32, 16 — отвергаются
    fake = FakeSD(default_samplerate=96_000.0, reject_rates={96_000, 48_000, 32_000, 16_000})
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    src = SoundDeviceSource(lambda: make_cfg())
    await src.start()
    try:
        assert src.capture_sr == 44_100
        assert fake.streams[-1].samplerate == 44_100
    finally:
        await src.stop()


async def test_source_raises_clear_error_if_no_rate_works(monkeypatch):
    fake = FakeSD(default_samplerate=48_000.0, reject_rates={48_000, 44_100, 32_000, 16_000})
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    src = SoundDeviceSource(lambda: make_cfg())
    try:
        await src.start()
        raise AssertionError("ожидалось исключение")
    except Exception as exc:  # noqa: BLE001
        assert "ни на одной частоте" in str(exc)
        assert "Invalid sample rate" in str(exc)


def test_frame_resampler_48k_to_16k_produces_80ms_frames():
    framer = FrameResampler(48_000, 16_000, 1280)
    n = 3_840
    t = np.arange(n, dtype=np.float32) / 48_000.0
    block = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    frames = []
    for _ in range(30):
        frames.extend(framer.feed(block))
    assert all(f.shape == (1280,) for f in frames)
    assert 28 <= len(frames) <= 30
    total = sum(f.size for f in frames)
    assert 28 * 1280 <= total <= 30 * 1280
    assert float(np.sqrt(np.mean(np.square(np.concatenate(frames))))) > 0.1


def test_frame_resampler_same_rate_passthrough_and_flush():
    framer = FrameResampler(16_000, 16_000, 1280)
    frames = framer.feed(np.arange(1280, dtype=np.float32))
    frames += framer.feed(np.ones(100, dtype=np.float32))
    assert len(frames) == 1 and frames[0].shape == (1280,) and float(frames[0][0]) == 0.0
    rest = framer.flush()
    assert len(rest) == 1 and rest[0].shape == (100,)


async def test_probe_microphone_uses_native_rate_and_returns_16k(monkeypatch):
    fake = FakeSD(default_samplerate=48_000.0, reject_rates={16_000})
    t = np.arange(24_000, dtype=np.float32) / 48_000.0  # 0.5 с при 48 кГц
    fake.emit_on_start = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    audio = await probe_microphone("default", duration_ms=500)
    assert fake.streams[-1].samplerate == 48_000
    assert fake.streams[-1].closed
    assert abs(audio.size - 8_000) <= 10  # 0.5 с → 8000 сэмплов при 16 кГц
    assert float(np.sqrt(np.mean(np.square(audio)))) > 0.05
