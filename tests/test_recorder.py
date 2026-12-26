from __future__ import annotations

import numpy as np

from voice_assistant.config import VadConfig
from voice_assistant.core.recorder import CommandRecorder, RecorderEvent

FRAME = 1280
SPEECH, SILENCE = 0.3, 0.0


class FakeVad:
    def __init__(self) -> None:
        self.resets = 0

    def speech_prob(self, frame: np.ndarray) -> float:
        return 0.0 if float(np.mean(frame)) < 0.1 else 0.9

    def reset(self) -> None:
        self.resets += 1


def mk(value: float) -> np.ndarray:
    return np.full(FRAME, value, dtype=np.float32)


def run(rec: CommandRecorder, values: list[float], start: float = 0.0, step: float = 0.08) -> tuple[RecorderEvent, int]:
    rec.start(start)
    event = RecorderEvent.CONTINUE
    t = start
    for i, v in enumerate(values):
        t += step
        event = rec.feed(mk(v), t)
        if event != RecorderEvent.CONTINUE:
            return event, i + 1
    return event, len(values)


def test_speech_then_silence_is_done_and_trimmed():
    cfg = VadConfig(preroll_discard_ms=160, silence_ms=240, min_speech_ms=160, max_record_s=10, no_speech_timeout_ms=2000)
    rec = CommandRecorder(FakeVad(), cfg)
    # 0.08 преролл (пропуск), 0.16–0.24 речь, 0.32–0.48 тишина → DONE на 0.48
    event, frames = run(rec, [SILENCE, SPEECH, SPEECH, SILENCE, SILENCE, SILENCE])
    assert event == RecorderEvent.DONE
    assert frames == 6
    assert rec.has_audio
    assert rec.audio is not None and rec.audio.size == 2 * FRAME  # только речь, без тишины
    assert rec.duration_s == 2 * FRAME / 16000


def test_no_speech_timeout():
    cfg = VadConfig(preroll_discard_ms=0, silence_ms=240, min_speech_ms=160, max_record_s=10, no_speech_timeout_ms=500)
    rec = CommandRecorder(FakeVad(), cfg)
    event, _ = run(rec, [SILENCE] * 20)
    assert event == RecorderEvent.NO_SPEECH
    assert not rec.has_audio


def test_max_duration_limit():
    cfg = VadConfig(preroll_discard_ms=0, silence_ms=240, min_speech_ms=160, max_record_s=1.0, no_speech_timeout_ms=5000)
    rec = CommandRecorder(FakeVad(), cfg)
    event, frames = run(rec, [SPEECH] * 20)
    assert event == RecorderEvent.DONE
    assert frames == 13  # 13 * 80 мс = 1040 мс >= 1000 мс
    assert rec.audio is not None and rec.audio.size == 13 * FRAME


def test_preroll_speech_is_ignored():
    cfg = VadConfig(preroll_discard_ms=160, silence_ms=240, min_speech_ms=160, max_record_s=10, no_speech_timeout_ms=600)
    rec = CommandRecorder(FakeVad(), cfg)
    event, _ = run(rec, [SPEECH, SPEECH] + [SILENCE] * 20)
    assert event == RecorderEvent.NO_SPEECH
    assert not rec.has_audio


def test_short_speech_below_min_speech_is_not_enough():
    cfg = VadConfig(preroll_discard_ms=0, silence_ms=160, min_speech_ms=240, max_record_s=10, no_speech_timeout_ms=600)
    rec = CommandRecorder(FakeVad(), cfg)
    # один кадр речи (80 мс) < min_speech_ms (240) → речь не засчитана → NO_SPEECH по таймауту
    event, _ = run(rec, [SPEECH] + [SILENCE] * 20)
    assert event == RecorderEvent.NO_SPEECH


def test_finish_returns_audio_early():
    cfg = VadConfig(preroll_discard_ms=0, silence_ms=500, min_speech_ms=160, max_record_s=10, no_speech_timeout_ms=5000)
    rec = CommandRecorder(FakeVad(), cfg)
    rec.start(0.0)
    for i, v in enumerate([SPEECH, SPEECH, SPEECH]):
        ev = rec.feed(mk(v), (i + 1) * 0.08)
        assert ev == RecorderEvent.CONTINUE
    audio = rec.finish()
    assert audio is not None and audio.size == 3 * FRAME
    assert rec.finish() is None  # повторно не отдаёт
