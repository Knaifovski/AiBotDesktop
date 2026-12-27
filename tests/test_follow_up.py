"""Окно продолжения после ответа (session.follow_up_s, FR-4.15, D-038)."""

from __future__ import annotations

from fakes import CMD_FRAMES, SILENCE, SPEECH, WAKE, Harness, make_cfg

from voice_assistant.config import Config
from voice_assistant.core.state import State, state_label
from voice_assistant.llm import LlmError


def _cfg(**session) -> Config:
    base = {"follow_up_s": 4.0}
    base.update(session)
    return make_cfg(session=base)


async def _answer_first(h: Harness, first_text: str = "Какая погода?", first_reply: str = "Солнечно.") -> None:
    h.push(*CMD_FRAMES)
    await h.wait_for(
        lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 2,
        msg="first answer in follow-up",
    )


async def test_follow_up_opens_after_answer_and_times_out():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?"], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        assert state_label(State.FOLLOW_UP) == "жду продолжения"
        assert h.states_log[-2:] == [State.SPEAKING, State.FOLLOW_UP]
        left = h.controller.follow_up_ms
        assert left is not None and 0 < left <= 4000
        # 49 кадров тишины = 3.92 с < 4 с — окно ещё открыто
        h.push(*([SILENCE] * 49))
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and (h.controller.follow_up_ms or 0) < 200,
            msg="almost timeout",
        )
        assert h.controller.follow_up_ms is not None and h.controller.follow_up_ms > 0
        # ещё 2 кадра — 4.08 с → окно истекло, тихий возврат в ожидание
        h.push(SILENCE, SILENCE)
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="follow-up timeout")
        assert h.states_log[-1] == State.IDLE
        assert h.controller.follow_up_ms is None
        assert len(h.sessions.current.messages) == 2
        assert len(h.stt.calls) == 1 and len(h.llm.calls) == 1
        assert h.tts.texts == ["Солнечно."]


async def test_follow_up_question_continues_session_without_wake_word():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?", "А завтра?"], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        session_id = h.sessions.current.id
        h.llm.script = ["Дождь."]  # ответ LLM на второй вопрос
        # обычная речь без кодового слова в окне продолжения
        h.push(*([SPEECH] * 5 + [SILENCE] * 4))
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 4,
            msg="second answer in follow-up",
        )
        assert h.sessions.current.id == session_id
        assert [(m.role, m.content) for m in h.sessions.current.messages] == [
            ("user", "Какая погода?"),
            ("assistant", "Солнечно."),
            ("user", "А завтра?"),
            ("assistant", "Дождь."),
        ]
        assert len(h.llm.calls) == 2
        assert h.llm.calls[1][-1]["content"] == "А завтра?"
        assert h.states_log.count(State.FOLLOW_UP) == 2
        assert h.states_log.count(State.LISTENING) == 1  # кодовое слово/«Сказать» не использовались
        assert len(h.stt.calls) == 2


async def test_follow_up_speech_started_late_is_not_cut_by_window():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?", "А завтра?"], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        h.llm.script = ["Дождь."]
        h.push(*([SILENCE] * 45))  # 3.6 с тишины
        await h.settle(30)
        assert h.controller.state == State.FOLLOW_UP
        # начал говорить на 3.6 с — окно больше не режет запись, команда доходит до LLM
        h.push(*([SPEECH] * 5 + [SILENCE] * 4))
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 4,
            msg="late speech in follow-up",
        )
        assert h.llm.calls[1][-1]["content"] == "А завтра?"


async def test_follow_up_disabled_returns_to_idle():
    h = Harness(cfg=_cfg(follow_up_s=0.0), stt_script=["Какая погода?"], llm_script=["Солнечно."])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.sessions.current.messages) == 2,
            msg="answer idle",
        )
        assert State.FOLLOW_UP not in h.states_log
        assert h.controller.follow_up_ms is None


async def test_no_follow_up_after_llm_error():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?"], llm_error=LlmError("auth", "HTTP 401"))
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and h.tts.texts == [h.cfg.errors.auth],
            msg="error spoken",
        )
        assert State.FOLLOW_UP not in h.states_log


async def test_no_follow_up_after_new_session_message():
    h = Harness(cfg=_cfg(), stt_script=["Новый разговор"])
    async with h:
        h.sessions.add_user("старый вопрос")
        h.sessions.add_assistant("старый ответ")
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and h.tts.texts == ["Начинаем новый разговор."],
            msg="new session spoken",
        )
        assert State.FOLLOW_UP not in h.states_log
        assert h.sessions.current.messages == []


async def test_no_follow_up_in_echo_mode():
    cfg = make_cfg(session={"follow_up_s": 4.0}, app={"echo_mode": True})
    h = Harness(cfg=cfg, stt_script=["Какая погода?"])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.stt.calls) == 1,
            msg="echo processed",
        )
        await h.settle(30)
        assert State.FOLLOW_UP not in h.states_log
        assert h.llm.calls == []


async def test_no_follow_up_after_abort_during_speaking():
    h = Harness(
        cfg=_cfg(),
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
        # кодовое слово + окно проверки отбоя (640 мс = 8 кадров, первый — кадр кодового слова)
        h.push(WAKE, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH)
        await h.wait_for(
            lambda: State.ABORTING in h.states_log and h.controller.state == State.IDLE,
            msg="aborted",
        )
        assert State.FOLLOW_UP not in h.states_log


async def test_listen_action_in_follow_up_finishes_recording_early():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?", "А завтра?"], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        h.llm.script = ["Дождь."]
        h.push(*([SPEECH] * 5))
        await h.settle(30)
        assert h.controller.state == State.FOLLOW_UP
        h.controller.post_ui_event("listen")
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 4,
            msg="manual finish in follow-up",
        )
        assert h.sessions.current.messages[-2].content == "А завтра?"


async def test_mute_cancels_follow_up():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?"], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        h.controller.post_ui_event("toggle_mute")
        await h.wait_for(lambda: h.controller.state == State.MUTED, msg="muted from follow-up")
        assert h.states_log[-1] == State.MUTED
        assert h.controller.follow_up_ms is None
        h.controller.post_ui_event("toggle_mute")
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="unmuted to idle")
        assert h.states_log[-1] == State.IDLE


async def test_reset_session_cancels_follow_up():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?"], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        old_id = h.sessions.current.id
        h.controller.post_ui_event("reset_session")
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and h.sessions.current.id != old_id,
            msg="reset from follow-up",
        )
        assert h.sessions.current.messages == []


async def test_hotkey_abort_in_follow_up():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?"], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        h.controller.post_ui_event("abort")
        await h.wait_for(
            lambda: State.ABORTING in h.states_log and h.controller.state == State.IDLE,
            msg="abort from follow-up",
        )
        assert h.states_log[-2:] == [State.ABORTING, State.IDLE]


async def test_wake_word_in_follow_up_does_not_finish_recording_early():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?", "А завтра?"], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        h.llm.script = ["Дождь."]
        # «Саша, а завтра?»: кадр с кодовым словом (FakeWake сработает), затем речь и тишина
        h.push(WAKE, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SILENCE, SILENCE, SILENCE, SILENCE)
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 4,
            msg="follow-up with wake word",
        )
        assert h.llm.calls[1][-1]["content"] == "А завтра?"
        assert h.states_log.count(State.LISTENING) == 1
        assert h.sessions.current.messages[-2].content == "А завтра?"


async def test_stt_wake_mode_then_follow_up_without_wake_word():
    cfg = make_cfg(
        wake={"engine": "stt", "stt_preroll_ms": 160, "stt_silence_ms": 240, "stt_max_window_s": 5.0},
        session={"follow_up_s": 4.0},
    )
    h = Harness(
        cfg=cfg,
        null_wake=True,
        stt_script=["Саша, какая погода?", "А завтра?"],
        llm_script=["Солнечно."],
    )
    async with h:
        h.push(*([SILENCE] * 2 + [SPEECH] * 5 + [SILENCE] * 4))
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 2,
            msg="stt wake answer",
        )
        h.llm.script = ["Дождь."]
        h.push(*([SPEECH] * 5 + [SILENCE] * 4))
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 4,
            msg="follow-up answer in stt mode",
        )
        assert h.llm.calls[1][-1]["content"] == "А завтра?"
        assert State.LISTENING not in h.states_log  # в STT-режиме окно продолжения — не LISTENING
        # после таймаута — снова ожидание, и активация по кодовому слову снова работает
        h.push(*([SILENCE] * 55))
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="stt follow-up timeout")
        h.stt.script.append("Саша, который час?")
        h.llm.script = ["Полдень."]
        h.push(*([SILENCE] * 2 + [SPEECH] * 5 + [SILENCE] * 4))
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 6,
            msg="stt wake again",
        )
        assert h.sessions.current.messages[-2].content == "который час?"


async def test_follow_up_hallucination_is_ignored_and_closes_window():
    # в тишине окна продолжения VAD поймал шум, Whisper выдал «Продолжение следует...»:
    # бот не отвечает, сессия не растёт, блипа отбоя нет, окно не переоткрывается
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?", "Продолжение следует..."], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        h.push(*([SPEECH] * 5 + [SILENCE] * 4))
        await h.wait_for(
            lambda: len(h.stt.calls) == 2 and h.controller.state == State.IDLE,
            msg="hallucination ignored",
        )
        await h.settle(30)
        assert len(h.llm.calls) == 1  # только первый (настоящий) вопрос
        assert len(h.sessions.current.messages) == 2
        assert State.ABORTING not in h.states_log
        assert h.states_log.count(State.FOLLOW_UP) == 1  # окно не открылось заново
        # только блип активации + TTS первого ответа, без блипа отбоя
        assert len(h.player.enqueued) == 2


async def test_follow_up_empty_stt_is_ignored_and_closes_window():
    h = Harness(cfg=_cfg(), stt_script=["Какая погода?", ""], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        h.push(*([SPEECH] * 5 + [SILENCE] * 4))
        await h.wait_for(
            lambda: len(h.stt.calls) == 2 and h.controller.state == State.IDLE,
            msg="empty stt ignored",
        )
        assert len(h.llm.calls) == 1
        assert len(h.sessions.current.messages) == 2
        assert State.ABORTING not in h.states_log
        assert len(h.player.enqueued) == 2


async def test_follow_up_quiet_noise_does_not_reach_stt():
    # шум в окне продолжения ниже vad.min_rms: VAD его счёл «речью», но в Whisper он не уходит
    cfg = make_cfg(session={"follow_up_s": 4.0}, vad={"min_rms": 0.2})
    h = Harness(cfg=cfg, stt_script=["Какая погода?", "Продолжение следует..."], llm_script=["Солнечно."])
    async with h:
        await _answer_first(h)
        assert len(h.stt.calls) == 1
        # 0.1 достаточно для FakeVad (порог 0.1), но RMS 0.074 < 0.2 → STT пропущен
        h.push(*([0.1] * 5 + [SILENCE] * 4))
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="quiet noise ignored")
        await h.settle(20)
        assert len(h.stt.calls) == 1
        assert len(h.llm.calls) == 1
        assert len(h.sessions.current.messages) == 2
        assert State.ABORTING not in h.states_log


async def test_follow_up_guard_delays_window_after_answer():
    cfg = make_cfg(session={"follow_up_s": 4.0, "follow_up_guard_ms": 200})
    h = Harness(cfg=cfg, stt_script=["Какая погода?"], llm_script=["Солнечно."])
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(lambda: len(h.sessions.current.messages) == 2, msg="answer stored")
        # пауза-«guard»: ответ уже в истории, но окно продолжения ещё не открыто
        assert h.controller.state == State.SPEAKING
        assert State.FOLLOW_UP not in h.states_log
        await h.wait_for(lambda: h.controller.state == State.FOLLOW_UP, msg="follow-up after guard")
        assert h.states_log[-1] == State.FOLLOW_UP
