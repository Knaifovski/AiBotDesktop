"""Активация через локальный STT (wake.engine = "stt", FR-1.12)."""

from __future__ import annotations

import numpy as np
import pytest

from fakes import SILENCE, SPEECH, Harness, make_cfg, mk

from voice_assistant.commands import wake_word_match
from voice_assistant.core.state import State
from voice_assistant.core.stt_wake import SttWakeCapture

WAKE_PHRASES = ["Саша", "Саня", "Сань", "Санек"]  # дефолт v0.6.0 + алиас «Сань»


# ---------- нечёткое сравнение «услышано ↔ кодовое слово» ----------


@pytest.mark.parametrize(
    ("text", "expected_phrase", "expected_rest"),
    [
        ("Саша, какая погода?", "Саша", "какая погода?"),
        ("Саня, который час?", "Саня", "который час?"),
        ("Санек, привет", "Санек", "привет"),
        ("Санёк, привет", "Санек", "привет"),  # normalize_text: ё→е
        ("Саш, включи свет", "Саша", "включи свет"),  # «саш» ↔ «саша» ≈ 0.86
        ("Сань, включи свет", "Сань", "включи свет"),  # алиас «Сань»
        ("Эй, Саша, расскажи анекдот", "Саша", "расскажи анекдот"),
        ("Саша", "Саша", ""),
        ("Саня", "Саня", ""),
        ("Санек", "Санек", ""),
        ("Эй, Саня", "Саня", ""),
    ],
)
def test_wake_word_match_found(text, expected_phrase, expected_rest):
    phrase, rest = wake_word_match(text, WAKE_PHRASES)
    assert phrase == expected_phrase
    assert rest == expected_rest


@pytest.mark.parametrize(
    "text",
    [
        "какая погода?",
        "каша на завтрак",
        "Маша пришла",
        "Таня дома",
        "санки во дворе",  # раньше ложно срабатывало на «Санек» по согласному скелету «снк»
        "сани стоят",
        "Расскажи про Сашу",  # имя не в начале фразы (и не после вводного)
        "Расскажи про Саню",
        "Александр, привет",
        "",
    ],
)
def test_wake_word_match_not_found(text):
    phrase, rest = wake_word_match(text, WAKE_PHRASES)
    assert phrase is None
    assert rest == text


@pytest.mark.parametrize(
    ("text", "expected_phrase", "expected_rest"),
    [
        # длинные/выдуманные слова по-прежнему матчатся нечётко через согласный скелет (≥4 согласных)
        ("Нейросаня, какая погода?", "Нейросаня", "какая погода?"),
        ("Нера, Саня, какая погода?", "Нейросаня", "какая погода?"),
        ("Нейра, Саня, какая погода?", "Нейросаня", "какая погода?"),
        ("Нейро Саня, какая погода?", "Нейросаня", "какая погода?"),
        ("Неросаня какая погода", "Нейросаня", "какая погода"),
        ("Нейросань, включи свет", "Нейросаня", "включи свет"),
        ("Ниросания, какая погода?", "Нейросаня", "какая погода?"),  # реальный вывод faster-whisper tiny
        ("Нырасаня, какая погода?", "Нейросаня", "какая погода?"),
        ("Нейросаня", "Нейросаня", ""),
        ("Нера, Саня", "Нейросаня", ""),
        ("Эй, Нейросаня, расскажи анекдот", "Нейросаня", "расскажи анекдот"),
    ],
)
def test_wake_word_match_fuzzy_long_word_uses_consonant_skeleton(text, expected_phrase, expected_rest):
    phrase, rest = wake_word_match(text, ["Нейросаня"])
    assert phrase == expected_phrase
    assert rest == expected_rest


def test_wake_word_match_threshold_respected():
    # «Саш» ↔ «Саша» ≈ 0.86: при высоком пороге 0.9 не срабатывает, точное слово — срабатывает
    assert wake_word_match("Саш, какая погода?", WAKE_PHRASES, threshold=0.9)[0] is None
    assert wake_word_match("Саша, какая погода?", WAKE_PHRASES, threshold=0.99)[0] == "Саша"
    # «Нейра, Саня» ≈ 0.89, «Нера, Саня» ≈ 0.94: при пороге 0.95 не срабатывает
    assert wake_word_match("Нера, Саня", ["Нейросаня"], threshold=0.95)[0] is None
    assert wake_word_match("Нейросаня", ["Нейросаня"], threshold=0.99)[0] == "Нейросаня"


# ---------- захват окна фразы (VAD) ----------


def _stt_cfg(**wake):
    base = {"engine": "stt", "stt_preroll_ms": 160, "stt_silence_ms": 240, "stt_max_window_s": 5.0}
    base.update(wake)
    return make_cfg(wake=base)


class _FakeVad:
    def speech_prob(self, frame: np.ndarray) -> float:
        return 0.9 if float(np.mean(frame)) >= 0.1 else 0.0

    def reset(self) -> None:
        return None


def _feed_sequence(cap: SttWakeCapture, values: list[float]) -> tuple[np.ndarray | None, int]:
    result = None
    t = 0.0
    for i, v in enumerate(values):
        t += 0.08
        out = cap.feed(mk(v), t)
        if out is not None:
            result = out
            return result, i + 1
    return result, len(values)


def test_capture_returns_window_with_preroll_and_silence():
    cfg = _stt_cfg()
    cap = SttWakeCapture(_FakeVad(), lambda: cfg)
    # 2 тишины (пре-ролл 160 мс), 4 речи (старт + 3), 3 тишины (240 мс) → окно закрыто
    audio, consumed = _feed_sequence(cap, [SILENCE] * 2 + [SPEECH] * 4 + [SILENCE] * 3)
    assert audio is not None
    assert consumed == 9
    # окно: 2 пре-ролла + 1 стартовый кадр речи + 3 речи + 3 тишины = 9 кадров
    assert audio.size == 9 * 1280
    assert audio.dtype == np.float32
    assert not cap.capturing
    # после выдачи окна захват снова готов
    assert cap.feed(mk(SILENCE), 10.0) is None
    assert not cap.capturing


def test_capture_discards_short_noise():
    cfg = _stt_cfg()
    cap = SttWakeCapture(_FakeVad(), lambda: cfg)
    # один кадр «речи» (80 мс < 160) и тишина: это шум, окно не отдаётся и капчер сбрасывается
    audio, _ = _feed_sequence(cap, [SILENCE] * 2 + [SPEECH] + [SILENCE] * 4)
    assert audio is None
    assert not cap.capturing


def test_capture_stops_at_max_window():
    cfg = _stt_cfg(stt_max_window_s=0.64)  # 8 кадров
    cap = SttWakeCapture(_FakeVad(), lambda: cfg)
    # 2 пре-ролла + непрерывная речь: окно (2 пре-ролла + 1 старт + 5 речи = 8 кадров) закроется по лимиту
    frames = [SILENCE] * 2 + [SPEECH] * 12
    audio, consumed = _feed_sequence(cap, frames)
    assert audio is not None
    assert consumed == 8
    assert audio.size == 8 * 1280


# ---------- контроллер: активация через STT ----------


def _stt_wake_cfg():
    return make_cfg(wake={"engine": "stt", "stt_preroll_ms": 160, "stt_silence_ms": 240, "stt_max_window_s": 5.0})


def _wake_window_frames() -> list[float]:
    return [SILENCE] * 2 + [SPEECH] * 5 + [SILENCE] * 4


async def test_stt_wake_phrase_with_command_goes_straight_to_llm():
    # «Саша, какая погода?» одной фразой: STT один раз, команда сразу в LLM, без LISTENING
    h = Harness(cfg=_stt_wake_cfg(), null_wake=True, stt_script=["Саша, какая погода?"], llm_script=["Солнечно."])
    async with h:
        h.push(*_wake_window_frames())
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.sessions.current.messages) == 2,
            msg="answer after stt wake",
        )
        assert [(m.role, m.content) for m in h.sessions.current.messages] == [
            ("user", "какая погода?"),
            ("assistant", "Солнечно."),
        ]
        assert State.LISTENING not in h.states_log
        assert len(h.stt.calls) == 1
        assert len(h.llm.calls) == 1
        assert h.llm.calls[0][-1]["content"] == "какая погода?"


async def test_stt_wake_word_only_then_command():
    # «Саня» → блип и обычная запись команды → второй STT → ответ
    h = Harness(cfg=_stt_wake_cfg(), null_wake=True, stt_script=["Саня", "какая погода?"], llm_script=["Солнечно."])
    async with h:
        h.push(*_wake_window_frames())
        await h.wait_for(lambda: h.controller.state == State.LISTENING, msg="listening after wake only")
        h.push(SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SILENCE, SILENCE, SILENCE, SILENCE)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.sessions.current.messages) == 2,
            msg="answer after wake+command",
        )
        assert [(m.role, m.content) for m in h.sessions.current.messages] == [
            ("user", "какая погода?"),
            ("assistant", "Солнечно."),
        ]
        assert State.LISTENING in h.states_log
        assert len(h.stt.calls) == 2


async def test_stt_wake_ignores_speech_without_wake_word():
    h = Harness(cfg=_stt_wake_cfg(), null_wake=True, stt_script=["просто разговор ни о чём"], llm_script=["не должно"])
    async with h:
        h.push(*_wake_window_frames())
        await h.wait_for(lambda: len(h.stt.calls) == 1, msg="stt evaluated")
        await h.settle(40)
        assert h.controller.state == State.IDLE
        assert h.sessions.current.messages == []
        assert h.llm.calls == []
        assert State.LISTENING not in h.states_log
        # диагностика для панели: что услышали и что не совпало
        lw = h.controller.last_wake
        assert lw is not None
        assert lw["ok"] is False and lw["matched"] is None
        assert lw["text"] == "просто разговор ни о чём"
        assert lw["error"] is None
        # после «не-активации» ожидание продолжает работать: следующая фраза с кодовым словом срабатывает
        h.push(*_wake_window_frames())
        await h.wait_for(lambda: len(h.stt.calls) == 2, msg="second evaluation")


def _fallback_cfg():
    # как в старом config.toml: движок openwakeword, а моделей нет → должен включиться STT-режим
    return make_cfg(wake={"engine": "openwakeword", "stt_preroll_ms": 160, "stt_silence_ms": 240, "stt_max_window_s": 5.0})


async def test_openwakeword_without_models_falls_back_to_stt():
    h = Harness(cfg=_fallback_cfg(), null_wake=True, stt_script=["Санёк, какая погода?"], llm_script=["Солнечно."])
    async with h:
        assert h.controller._stt_wake is not None  # noqa: SLF001 - фолбэк включил STT-активацию
        h.push(*_wake_window_frames())
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.sessions.current.messages) == 2,
            msg="answer via stt fallback",
        )
        assert h.sessions.current.messages[0].content == "какая погода?"
        lw = h.controller.last_wake
        assert lw is not None and lw["ok"] is True
        assert lw["matched"] == "Санек" and lw["canonical"] == "Санек"
        assert lw["text"] == "Санёк, какая погода?"
        assert lw["remainder"] == "какая погода?"
        assert lw["error"] is None


async def test_stt_wake_alias_maps_to_canonical_phrase():
    cfg = make_cfg(
        wake={
            "engine": "stt",
            "stt_preroll_ms": 160,
            "stt_silence_ms": 240,
            "stt_max_window_s": 5.0,
            "words": [
                {
                    "phrase": "Саша",
                    "model": "sasha.onnx",
                    "threshold": 0.5,
                    "primary": True,
                    "aliases": ["Санечка", "Сашка"],
                }
            ],
        }
    )
    h = Harness(cfg=cfg, null_wake=True, stt_script=["Санечка, какая погода?"], llm_script=["Солнечно."])
    async with h:
        h.push(*_wake_window_frames())
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.sessions.current.messages) == 2,
            msg="alias activation",
        )
        assert h.sessions.current.messages[0].content == "какая погода?"
        lw = h.controller.last_wake
        assert lw is not None and lw["ok"] is True
        assert lw["matched"] == "Санечка"  # совпал алиас
        assert lw["canonical"] == "Саша"  # в логе/диагностике — основное слово
        assert h.llm.calls[0][-1]["content"] == "какая погода?"


async def test_stt_wake_abort_by_stop_word_during_speaking():
    # в режиме stt отбой тоже через VAD → окно → STT → «стоп» прерывает ответ
    h = Harness(
        cfg=_stt_wake_cfg(),
        null_wake=True,
        stt_script=["Саша, какая погода?", "стоп"],
        llm_script=["Солнечно. ", "Плюс двадцать."],
        block_player=True,
    )
    async with h:
        h.push(*_wake_window_frames())
        await h.wait_for(
            lambda: h.controller.state == State.SPEAKING and len(h.player.enqueued) >= 3,
            msg="speaking",
        )
        # речь во время ответа: первое окно проверки отбоя — 640 мс = 8 кадров (настройка make_cfg)
        h.push(*([SPEECH] * 8))
        await h.wait_for(
            lambda: State.ABORTING in h.states_log and h.controller.state == State.IDLE,
            msg="aborted by stop word",
        )
        assert h.player.stop_calls >= 1
        assert h.sessions.current.messages[-1].role == "assistant"
        assert h.sessions.current.messages[-1].partial is True


async def test_stt_wake_hallucination_is_ignored():
    h = Harness(
        cfg=_stt_wake_cfg(),
        null_wake=True,
        stt_script=["Продолжение следует..."],
        llm_script=["не должно"],
    )
    async with h:
        h.push(*_wake_window_frames())
        await h.wait_for(lambda: len(h.stt.calls) == 1, msg="stt evaluated")
        await h.settle(40)
        assert h.controller.state == State.IDLE
        assert h.llm.calls == []
        assert h.sessions.current.messages == []
        assert State.LISTENING not in h.states_log
        # галлюцинация не попадает в «Услышано» панели
        lw = h.controller.last_wake
        assert lw is not None
        assert lw["ok"] is False and lw["matched"] is None
        assert lw["text"] is None


async def test_abort_check_hallucination_does_not_interrupt():
    # галлюцинация в окне проверки отбоя не должна выглядеть как стоп-слово
    h = Harness(
        cfg=_stt_wake_cfg(),
        null_wake=True,
        stt_script=["Саша, какая погода?", "Субтитры сделал DimaTorzok"],
        llm_script=["Солнечно. ", "Плюс двадцать."],
        block_player=True,
    )
    async with h:
        h.push(*_wake_window_frames())
        await h.wait_for(
            lambda: h.controller.state == State.SPEAKING and len(h.player.enqueued) >= 3,
            msg="speaking",
        )
        h.push(*([SPEECH] * 8))
        await h.wait_for(lambda: len(h.stt.calls) == 2, msg="abort check finished")
        await h.settle(30)
        assert h.controller.state == State.SPEAKING
        assert State.ABORTING not in h.states_log
        h.player.unblock()
