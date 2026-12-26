"""Тесты AudioPlayer без звуковой карты: подменяем аудиопоток фейком."""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np

from voice_assistant.audio.player import AudioPlayer
from voice_assistant.config import Config


class FakeStream:
    samplerate = 48_000

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.aborted = False
        self.closed = False
        self.blocks = 0
        self._lock = threading.Lock()

    def write(self, block) -> None:
        with self._lock:
            if self.aborted:
                raise RuntimeError("stream aborted")
        time.sleep(0.002)
        with self._lock:
            if self.aborted:
                raise RuntimeError("stream aborted")
            self.blocks += 1

    def abort(self) -> None:
        with self._lock:
            self.aborted = True
        self.events.append("abort")

    def close(self) -> None:
        self.closed = True
        self.events.append("close")


def make_player():
    cfg = Config()
    player = AudioPlayer(lambda: cfg)
    streams: list[FakeStream] = []
    events: list[str] = []

    def fake_ensure_stream(_cfg) -> FakeStream:
        if player._stream is not None:
            return player._stream
        stream = FakeStream(events)
        streams.append(stream)
        player._stream = stream
        return stream

    player._ensure_stream = fake_ensure_stream  # type: ignore[method-assign]
    return player, streams, events


async def test_stop_interrupts_and_next_chunk_plays_on_fresh_stream():
    player, streams, events = make_player()
    long_tone = np.full(48_000 // 2, 0.1, dtype=np.float32)  # ~0.5 c = 23 блока
    short_tone = np.full(2048, 0.2, dtype=np.float32)  # 2 блока
    try:
        player.enqueue(long_tone, 48_000)
        deadline = time.time() + 2
        while not streams or streams[0].blocks < 2:
            assert time.time() < deadline
            await asyncio.sleep(0.005)

        player.stop()
        await asyncio.wait_for(player.wait_idle(), 2)
        assert events.count("abort") >= 1
        assert streams[0].closed

        # следующий звук после stop должен играть на новом потоке и целиком
        player.enqueue(short_tone, 48_000)
        await asyncio.wait_for(player.wait_idle(), 2)
        assert len(streams) == 2
        assert streams[1].blocks == 2
        assert not streams[1].aborted
    finally:
        player.close()


async def test_stop_clears_queue():
    player, streams, events = make_player()
    try:
        player.enqueue(np.full(48_000, 0.1, dtype=np.float32), 48_000)  # долгий звук
        player.enqueue(np.full(4096, 0.1, dtype=np.float32), 48_000)  # в очереди
        player.stop()
        await asyncio.wait_for(player.wait_idle(), 2)
        # после stop очередь пуста: wait_idle сразу завершён, второй чанк не играл
        assert player._q.unfinished_tasks == 0
        assert len(streams) <= 2
    finally:
        player.close()


async def test_output_resamples_to_stream_native_rate():
    # устройство вывода открылось на 44.1 кГц → чанк 16 кГц должен прийти ресемплированным под частоту потока
    cfg = Config()
    player = AudioPlayer(lambda: cfg)
    written: list[np.ndarray] = []

    class RecStream(FakeStream):
        samplerate = 44_100

        def write(self, block) -> None:  # noqa: ANN001
            written.append(np.asarray(block).copy())

    stream = RecStream([])
    player._ensure_stream = lambda _cfg: stream  # type: ignore[method-assign]
    try:
        player.enqueue(np.full(1600, 0.4, dtype=np.float32), 16_000)  # 0.1 c при 16 кГц
        await asyncio.wait_for(player.wait_idle(), 2)
        got = np.concatenate(written).ravel()
        assert abs(got.size - 4_410) <= 5  # 0.1 c при 44.1 кГц
        # края сглаживаются фильтром ресемплера — проверяем середину
        assert abs(float(got[500:-500].mean()) - 0.4) < 0.01
    finally:
        player.close()


async def test_volume_applied():
    cfg = Config()
    cfg.audio.output_volume = 0.5
    player = AudioPlayer(lambda: cfg)
    written: list[np.ndarray] = []

    class RecStream(FakeStream):
        def write(self, block) -> None:  # noqa: ANN001
            written.append(np.asarray(block).copy())

    stream = RecStream([])
    player._ensure_stream = lambda _cfg: stream  # type: ignore[method-assign]
    try:
        player.enqueue(np.full(2048, 0.4, dtype=np.float32), 48_000)
        await asyncio.wait_for(player.wait_idle(), 2)
        assert np.allclose(np.concatenate(written).ravel(), 0.2, atol=1e-5)
    finally:
        player.close()
