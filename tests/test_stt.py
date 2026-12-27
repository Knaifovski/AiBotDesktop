"""Мелкие тесты модуля STT (без загрузки моделей)."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from voice_assistant.config import SttConfig
from voice_assistant.stt import (
    FasterWhisperStt,
    collect_speech_text,
    is_hallucination_text,
    is_silent_audio,
    register_nvidia_dll_dirs,
    segment_is_speech,
)


def test_register_nvidia_dll_dirs_is_noop_on_non_windows():
    if sys.platform == "win32":
        return  # на Windows проверится на целевом ПК (см. docs/m0-checklist.md)
    before = dict(**__import__("os").environ)
    register_nvidia_dll_dirs()
    assert __import__("os").environ.get("PATH") == before.get("PATH")


# ---------- анти-галлюцинации ----------


def test_is_silent_audio_threshold():
    assert is_silent_audio(np.zeros(0, dtype=np.float32), 0.002)
    assert is_silent_audio(np.zeros(3200, dtype=np.float32), 0.002)
    assert is_silent_audio(np.full(3200, 0.0005, dtype=np.float32), 0.002)
    assert not is_silent_audio(np.full(3200, 0.3, dtype=np.float32), 0.002)
    # порог 0 отключает проверку (даже полная тишина уходит в STT)
    assert not is_silent_audio(np.zeros(100, dtype=np.float32), 0.0)


@pytest.mark.parametrize(
    "text",
    [
        "Субтитры сделал DimaTorzok",
        "Субтитры подготовил Иван",
        "Редактор субтитров А. Сидорова",
        "Корректор субтитров",
        "Продолжение следует...",
        "Спасибо за внимание!",
        "Спасибо за просмотр",
        "Подписывайтесь на канал",
        "Подпишись на канал!",
        "Ставьте лайк и подписывайтесь",
        "Не забудьте подписаться",
        "Смотрите продолжение",
        "DimaTorzok",
        "Thank you.",
        "Thanks for watching!",
        "музыка",
        "Аплодисменты",
        "Смех",
        "Тишина",
    ],
)
def test_hallucination_text_is_detected(text):
    assert is_hallucination_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Включи субтитры",
        "Включи музыку",
        "Какая погода?",
        "Спасибо, включи музыку",
        "Смех был громкий",
        "Расскажи про субтитры",
        "Привет!",
        "",
    ],
)
def test_normal_text_is_not_hallucination(text):
    assert not is_hallucination_text(text)


def _seg(text, no_speech=0.05, avg=-0.2, compression=1.1):
    return SimpleNamespace(text=text, no_speech_prob=no_speech, avg_logprob=avg, compression_ratio=compression)


def test_segment_is_speech_checks_metadata():
    assert segment_is_speech(_seg("Привет"))
    assert not segment_is_speech(_seg("Привет", no_speech=0.55))
    # даже при высоком avg_logprob сегмент с no_speech_prob >= 0.5 отбрасывается
    assert not segment_is_speech(_seg("Привет", no_speech=0.55, avg=-0.05))
    assert not segment_is_speech(_seg("Привет", avg=-1.0))
    assert not segment_is_speech(_seg("Привет", compression=2.5))


def test_collect_speech_text_drops_hallucinations_and_low_confidence_segments():
    segments = [
        _seg("Продолжение следует...", no_speech=0.9, avg=-0.1),
        _seg("Какая погода?", no_speech=0.1, avg=-0.2),
        _seg("Субтитры сделал DimaTorzok", no_speech=0.05, avg=-0.1),
        _seg("шум", no_speech=0.6, avg=-0.05),
    ]
    assert collect_speech_text(segments) == "Какая погода?"


def test_faster_whisper_transcribe_filters_hallucinated_segment():
    class _FakeModel:
        def transcribe(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return iter(
                [
                    _seg("Продолжение следует...", no_speech=0.95, avg=-0.05),
                    _seg("Какая погода?", no_speech=0.05, avg=-0.2),
                ]
            ), None

    stt = FasterWhisperStt(SttConfig(), logger=logging.getLogger("va.test.stt"))
    stt._model = _FakeModel()  # noqa: SLF001 - подменяем тяжёлую модель в тесте
    assert stt.transcribe(np.full(1600, 0.1, dtype=np.float32)) == "Какая погода?"


def test_faster_whisper_transcribe_only_hallucination_returns_empty():
    class _FakeModel:
        def transcribe(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return iter([_seg("Субтитры сделал DimaTorzok", no_speech=0.05, avg=-0.1)]), None

    stt = FasterWhisperStt(SttConfig(), logger=logging.getLogger("va.test.stt"))
    stt._model = _FakeModel()  # noqa: SLF001
    assert stt.transcribe(np.full(1600, 0.1, dtype=np.float32)) == ""
