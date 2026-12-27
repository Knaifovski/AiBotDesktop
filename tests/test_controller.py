"""Интеграционные сценарии контроллера с фейковыми движками (без звуковой карты и моделей)."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from fakes import CMD_FRAMES, FRAME, SILENCE, SPEECH, WAKE, FakeClock, Harness, ScriptedSource, make_cfg

from voice_assistant.core.state import State
from voice_assistant.llm import LlmError
from voice_assistant.stt import SttError
from voice_assistant.tts import TtsError

# --- сценарии ---


async def test_happy_path_full_voice_cycle():
    h = Harness(stt_script=["Какая сегодня погода?"], llm_script=["Сегодня ", "солнечно, ", "плюс двадцать. ", "Бери очки."])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.sessions.current.messages) == 2,
            msg="answer stored",
        )
        assert h.states_log == [State.LISTENING, State.PROCESSING, State.SPEAKING, State.IDLE]
        assert [(m.role, m.content) for m in h.sessions.current.messages] == [
            ("user", "Какая сегодня погода?"),
            ("assistant", "Сегодня солнечно, плюс двадцать. Бери очки."),
        ]
        assert h.tts.texts == ["Сегодня солнечно, плюс двадцать.", "Бери очки."]
        assert len(h.llm.calls) == 1
        assert h.llm.calls[0][0]["role"] == "system"
        assert h.llm.calls[0][-1] == {"role": "user", "content": "Какая сегодня погода?"}
        # блип активации (48 кГц) + два сегмента TTS
        assert len(h.player.enqueued) == 3
        assert h.player.enqueued[0][1] == 48_000
        assert [sr for _, sr in h.player.enqueued[1:]] == [16_000, 16_000]
        assert h.player.stop_calls == 0
    assert h.source.started and h.source.stopped


async def test_abort_phrase_without_wake_word_in_command_aborts():
    # «Саня стой» — в списке отбоя, хотя «Саня» не кодовое слово: команда всё равно отменяется
    h = Harness(stt_script=["Саня стой"])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: State.ABORTING in h.states_log and h.controller.state == State.IDLE,
            msg="abort by phrase",
        )
        assert h.llm.calls == []
        assert h.sessions.current.messages == []


async def test_stt_error_is_announced():
    h = Harness(stt_fail=SttError("broken model"))
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and h.tts.texts == [h.cfg.errors.stt],
            msg="stt error spoken",
        )
        assert h.llm.calls == []
        assert State.ABORTING not in h.states_log


async def test_wake_word_is_stripped_from_command():
    h = Harness(stt_script=["Саша, какая погода?"], llm_script=["Солнечно."])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(lambda: len(h.sessions.current.messages) == 2, msg="answer")
        assert h.sessions.current.messages[0].content == "какая погода?"
        assert h.llm.calls[0][-1]["content"] == "какая погода?"


async def test_abort_during_speaking_by_stop_word():
    h = Harness(
        stt_script=["Какая погода?", "стоп"],
        llm_script=["Солнечно. ", "Плюс двадцать."],
        block_player=True,
    )
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.SPEAKING and len(h.player.enqueued) >= 3,
            msg="speaking",
        )
        # «Саша» + окно проверки отбоя (640 мс = 8 кадров, первый — кадр кодового слова)
        h.push(WAKE, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH)
        await h.wait_for(
            lambda: State.ABORTING in h.states_log and h.controller.state == State.IDLE,
            msg="aborted",
        )
        assert h.player.stop_calls >= 1
        assert h.states_log[-2:] == [State.ABORTING, State.IDLE]
        # ответ уже был получен целиком — сохраняется в историю как частичный
        assert [(m.role, m.content) for m in h.sessions.current.messages] == [
            ("user", "Какая погода?"),
            ("assistant", "Солнечно. Плюс двадцать."),
        ]
        assert h.sessions.current.messages[-1].partial is True


async def test_wake_word_without_stop_does_not_interrupt():
    h = Harness(
        stt_script=["Какая погода?", "расскажи анекдот"],
        llm_script=["Солнечно."],
        block_player=True,
    )
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(lambda: h.controller.state == State.SPEAKING, msg="speaking")
        h.push(WAKE, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH)
        await h.wait_for(lambda: len(h.stt.calls) == 2, msg="abort check finished")
        await h.settle(30)
        assert h.controller.state == State.SPEAKING
        assert State.ABORTING not in h.states_log
        h.player.unblock()
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="finished")
        assert h.sessions.current.messages[-1].content == "Солнечно."
        assert h.sessions.current.messages[-1].partial is False


async def test_hotkey_abort_during_processing_rolls_back_turn():
    gate = asyncio.Event()
    h = Harness(stt_script=["расскажи историю"], llm_gate=gate)
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: len(h.llm.calls) == 1 and h.controller.state == State.PROCESSING,
            msg="llm started",
        )
        h.controller.post_ui_event("abort")
        h.push(SILENCE)
        await h.wait_for(
            lambda: State.ABORTING in h.states_log and h.controller.state == State.IDLE,
            msg="aborted",
        )
        assert h.sessions.current.messages == []
        assert h.player.stop_calls >= 1
        gate.set()


async def test_voice_new_session_command():
    h = Harness(stt_script=["Новый разговор"])
    async with h:
        h.sessions.add_user("старый вопрос")
        h.sessions.add_assistant("старый ответ")
        old_id = h.sessions.current.id
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and h.tts.texts == ["Начинаем новый разговор."],
            msg="new session confirmed",
        )
        assert h.sessions.current.id != old_id
        assert h.sessions.current.messages == []
        assert h.llm.calls == []


async def test_wake_word_only_aborts_with_beep():
    h = Harness(stt_script=["Саша"])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: State.ABORTING in h.states_log and h.controller.state == State.IDLE,
            msg="abort",
        )
        assert h.llm.calls == []
        assert h.sessions.current.messages == []
        assert len(h.player.enqueued) == 2  # блип активации + блип отбоя
        assert len(h.player.enqueued[0][0]) != len(h.player.enqueued[1][0])


async def test_llm_auth_error_is_announced_and_turn_rolled_back():
    h = Harness(stt_script=["привет"], llm_error=LlmError("auth", "HTTP 401"))
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and h.tts.texts == [h.cfg.errors.auth],
            msg="error spoken",
        )
        assert h.sessions.current.messages == []
        assert State.SPEAKING in h.states_log  # озвучка сообщения об ошибке


async def test_echo_mode_skips_llm():
    h = Harness(cfg=make_cfg(app={"echo_mode": True}), stt_script=["Какая погода?"])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: len(h.stt.calls) == 1 and h.controller.state == State.IDLE,
            msg="echo processed",
        )
        assert h.llm.calls == []
        assert h.tts.texts == []
        assert h.sessions.current.messages == []
        assert len(h.player.enqueued) == 1  # только блип активации


async def test_mute_toggle_ignores_wake_word():
    h = Harness(stt_script=["привет"], llm_script=["Привет!"])
    async with h:
        h.controller.post_ui_event("toggle_mute")
        h.push(SILENCE)
        await h.wait_for(lambda: h.controller.state == State.MUTED, msg="muted")
        h.push(WAKE, SPEECH, SPEECH, SPEECH, SPEECH)
        await h.settle(40)
        assert State.LISTENING not in h.states_log

        h.controller.post_ui_event("toggle_mute")
        h.push(SILENCE)
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="unmuted")
        h.push(*CMD_FRAMES)
        await h.wait_for(lambda: len(h.sessions.current.messages) == 2, msg="processed after unmute")
        assert h.sessions.current.messages[1].content == "Привет!"


async def test_tts_failure_does_not_hang():
    h = Harness(stt_script=["привет"], llm_script=["Привет!"], tts_fail=TtsError("boom"))
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.sessions.current.messages) == 2,
            msg="tts failure handled",
        )
        assert h.sessions.current.messages[-1].content == "Привет!"
        assert len(h.player.enqueued) == 2  # блип активации + сигнал ошибки синтеза


async def test_no_speech_returns_to_idle():
    h = Harness()
    async with h:
        h.push(WAKE)
        h.push(*([SILENCE] * 20))
        await h.wait_for(
            lambda: State.LISTENING in h.states_log and h.controller.state == State.IDLE,
            msg="listening then idle",
        )
        assert h.stt.calls == []
        assert h.llm.calls == []


async def test_repeat_wake_word_finishes_recording_early():
    h = Harness(stt_script=["какая погода"])
    async with h:
        h.push(WAKE, SPEECH, SPEECH, SPEECH, SPEECH, WAKE)
        await h.wait_for(
            lambda: len(h.stt.calls) == 1 and h.controller.state == State.IDLE,
            msg="processed after repeat wake word",
        )
        # в STT ушли только кадры речи (без преролла, тишины и кадра с кодовым словом)
        assert h.stt.calls[0].size == 3 * FRAME
        assert h.llm.calls[0][-1]["content"] == "какая погода"


async def test_microphone_start_failure_keeps_controller_alive():
    # если микрофон не открылся (занят/нет устройства), приложение не должно умирать:
    # панель остаётся живой, ошибка видна в audio_error, UI-события обрабатываются
    h = Harness(source_fail=RuntimeError("microphone busy"))
    async with h:
        await h.settle(30)
        assert h.controller.audio_error == "microphone busy"
        assert h.controller.state == State.IDLE
        assert h.source.started is False
        h.controller.post_ui_event("toggle_mute")
        await h.wait_for(lambda: h.controller.state == State.MUTED, msg="ui events processed")
        h.controller.post_ui_event("toggle_mute")
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="unmuted")


async def test_restart_audio_failure_sets_audio_error():
    bad = ScriptedSource(FakeClock())
    bad.fail_start_with = RuntimeError("no such device")
    h = Harness(source_factory=lambda: bad)
    async with h:
        with pytest.raises(RuntimeError):
            await h.controller.restart_audio()
        assert h.controller.audio_error == "no such device"


async def test_session_idle_timeout_resets_context():
    h = Harness(stt_script=["новый вопрос"], llm_script=["Ответ."])
    async with h:
        h.sessions.add_user("старый вопрос")
        h.sessions.add_assistant("старый ответ")
        old_id = h.sessions.current.id
        # состарим сессию: last_activity в прошлом
        h.sessions.current.last_activity -= 25 * 60
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and any(m.content == "Ответ." for m in h.sessions.current.messages),
            msg="answered",
        )
        assert h.sessions.current.id != old_id
        assert [m.content for m in h.sessions.current.messages] == ["новый вопрос", "Ответ."]
        # старый контекст не ушёл в LLM
        contents = [m["content"] for m in h.llm.calls[0]]
        assert "старый вопрос" not in contents
        assert contents[-1] == "новый вопрос"


# --- анти-галлюцинации: пустой/отфильтрованный STT не должен озвучиваться и идти в LLM ---


@pytest.mark.parametrize("stt_text", ["", "Продолжение следует...", "Субтитры сделал DimaTorzok"])
async def test_empty_or_hallucinated_stt_is_ignored_silently(stt_text):
    h = Harness(stt_script=[stt_text])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: len(h.stt.calls) == 1 and h.controller.state == State.IDLE,
            msg="stt result ignored",
        )
        await h.settle(30)
        assert h.llm.calls == []
        assert h.sessions.current.messages == []
        assert State.ABORTING not in h.states_log
        # только блип активации, без блипа отбоя и без TTS
        assert len(h.player.enqueued) == 1
        assert h.tts.texts == []


async def test_silent_audio_is_not_sent_to_stt():
    h = Harness(stt_script=["галлюцинация"])
    async with h:
        # тишина и очень тихий шум ниже vad.min_rms (0.002) — Whisper не вызывается
        assert await h.controller.transcribe(np.zeros(3200, dtype=np.float32)) == ""
        assert await h.controller.transcribe(np.full(3200, 0.0005, dtype=np.float32)) == ""
        assert h.stt.calls == []
        # обычная речь уходит в STT
        assert await h.controller.transcribe(np.full(3200, 0.3, dtype=np.float32)) == "галлюцинация"
        assert len(h.stt.calls) == 1
