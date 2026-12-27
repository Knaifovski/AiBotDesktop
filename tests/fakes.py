"""Фейковые движки и тестовый стенд для интеграционных тестов контроллера и веб-API."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

import numpy as np

from voice_assistant.commands import CommandMatcher
from voice_assistant.config import Config
from voice_assistant.core.controller import Controller
from voice_assistant.core.state import State
from voice_assistant.sessions import NullSessionStore, SessionManager
from voice_assistant.wake.base import NullWakeEngine, WakeHit

FRAME = 1280
WAKE, SPEECH, SILENCE = 0.95, 0.3, 0.0
CMD_FRAMES = [WAKE, SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SILENCE, SILENCE, SILENCE, SILENCE]


def mk(value: float) -> np.ndarray:
    return np.full(FRAME, value, dtype=np.float32)


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class ScriptedSource:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.q: asyncio.Queue[tuple[np.ndarray, float]] = asyncio.Queue()
        self._t = 0.0
        self.started = False
        self.stopped = False
        self.start_calls = 0
        self.stop_calls = 0
        self.fail_start_with: Exception | None = None

    async def start(self) -> None:
        self.start_calls += 1
        if self.fail_start_with is not None:
            raise self.fail_start_with
        self.started = True

    async def stop(self) -> None:
        self.stopped = True
        self.stop_calls += 1

    async def get(self, timeout: float) -> np.ndarray | None:
        try:
            frame, t = await asyncio.wait_for(self.q.get(), timeout)
        except asyncio.TimeoutError:
            return None
        self.clock.t = t
        return frame

    def push(self, value: float, dt: float = 0.08) -> None:
        self._t += dt
        self.q.put_nowait((mk(value), self._t))


class FakeVad:
    def speech_prob(self, frame: np.ndarray) -> float:
        return 0.0 if float(np.mean(frame)) < 0.1 else 0.9

    def reset(self) -> None:
        return None


class FakeWake:
    def feed(self, frame: np.ndarray) -> list[WakeHit]:
        if frame.size and float(np.max(frame)) >= 0.85:
            return [WakeHit("Саша", 0.99)]
        return []

    def apply_thresholds(self, words: list[Any]) -> None:
        return None

    def close(self) -> None:
        return None


class FakeStt:
    def __init__(self, script: list[str], fail_with: Exception | None = None) -> None:
        self.script = list(script)
        self.fail_with = fail_with
        self.calls: list[np.ndarray] = []

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000) -> str:
        self.calls.append(np.asarray(audio, dtype=np.float32).copy())
        if self.fail_with is not None:
            raise self.fail_with
        return self.script.pop(0) if self.script else ""


class FakeLlm:
    def __init__(self, script: list[str], error: Exception | None = None, gate: asyncio.Event | None = None) -> None:
        self.script = list(script)
        self.error = error
        self.gate = gate
        self.calls: list[list[dict[str, str]]] = []

    async def stream(self, messages: list[dict[str, str]]):
        self.calls.append(messages)
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        for delta in self.script:
            yield delta


class FakeTts:
    def __init__(self, fail_with: Exception | None = None) -> None:
        self.texts: list[str] = []
        self.fail_with = fail_with

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        self.texts.append(text)
        if self.fail_with is not None:
            raise self.fail_with
        return np.full(1600, 0.1, dtype=np.float32), 16_000


class FakePlayer:
    def __init__(self) -> None:
        self.enqueued: list[tuple[np.ndarray, int]] = []
        self.stop_calls = 0
        self.blocked = False
        self._release = asyncio.Event()

    def enqueue(self, audio: np.ndarray, sample_rate: int) -> None:
        self.enqueued.append((np.asarray(audio, dtype=np.float32).copy(), int(sample_rate)))

    def stop(self) -> None:
        self.stop_calls += 1
        self._release.set()

    async def wait_idle(self) -> None:
        if self.blocked and not self._release.is_set():
            await self._release.wait()

    def unblock(self) -> None:
        self.blocked = False
        self._release.set()


def make_cfg(**sections: dict[str, Any]) -> Config:
    data: dict[str, Any] = {
        "app": {"config_reload": False, "log_level": "WARNING", "save_audio_debug": False},
        "vad": {
            "preroll_discard_ms": 160,
            "silence_ms": 240,
            "min_speech_ms": 160,
            "max_record_s": 5.0,
            "no_speech_timeout_ms": 1000,
            "threshold": 0.5,
        },
        "wake": {"engine": "none", "abort_check_window_ms": 640, "hit_cooldown_s": 0.0},
        "tts": {"min_chunk_chars": 15, "max_chunk_chars": 120},
        "session": {"persist_history": False, "restore_last_session": False, "follow_up_s": 0.0, "follow_up_guard_ms": 0},
        "hotkeys": {"enabled": False},
        "ui": {"tray": False},
        "web": {"enabled": False, "token_file": "logs/web_token.txt"},
    }
    for key, value in sections.items():
        data.setdefault(key, {}).update(value)
    return Config.model_validate(data)


class Harness:
    def __init__(
        self,
        cfg: Config | None = None,
        *,
        stt_script: list[str] | None = None,
        llm_script: list[str] | None = None,
        llm_error: Exception | None = None,
        llm_gate: asyncio.Event | None = None,
        tts_fail: Exception | None = None,
        stt_fail: Exception | None = None,
        block_player: bool = False,
        source_factory: Callable[[], ScriptedSource] | None = None,
        source_fail: Exception | None = None,
        null_wake: bool = False,
    ) -> None:
        self.cfg = cfg or make_cfg()
        self.clock = FakeClock()
        self.source = ScriptedSource(self.clock)
        self.source.fail_start_with = source_fail
        self.wake = NullWakeEngine() if null_wake else FakeWake()
        self.vad = FakeVad()
        self.stt = FakeStt(stt_script or [], fail_with=stt_fail)
        self.llm = FakeLlm(llm_script or [], error=llm_error, gate=llm_gate)
        self.tts = FakeTts(fail_with=tts_fail)
        self.player = FakePlayer()
        self.player.blocked = block_player
        self.log = logging.getLogger(f"va.test.{id(self)}")
        self.log.setLevel(logging.DEBUG)
        self.log.propagate = False
        self.log.addHandler(logging.NullHandler())
        self.sessions = SessionManager(self.cfg.session, logger=self.log, store=NullSessionStore())
        self.states_log: list[State] = []
        self.created_sources: list[ScriptedSource] = [self.source]
        if source_factory is None:
            factory: Callable[[], ScriptedSource] | None = None
        else:
            def factory() -> ScriptedSource:
                src = source_factory()
                self.created_sources.append(src)
                return src
        self.controller = Controller(
            self.cfg,
            frame_source=self.source,
            wake=self.wake,
            vad=self.vad,
            stt=self.stt,
            llm=self.llm,
            tts=self.tts,
            player=self.player,
            matcher=CommandMatcher(self.cfg.commands),
            sessions=self.sessions,
            logger=self.log,
            clock=self.clock,
            frame_source_factory=factory,
        )
        self.controller.states.add_listener(lambda old, new: self.states_log.append(new))
        self._task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "Harness":
        self._task = asyncio.create_task(self.controller.run())
        await self.settle()
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.controller.request_stop()
        assert self._task is not None
        try:
            await asyncio.wait_for(self._task, 3.0)
        except asyncio.TimeoutError:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def push(self, *values: float) -> None:
        for v in values:
            self.source.push(v)

    async def settle(self, n: int = 10) -> None:
        for _ in range(n):
            await asyncio.sleep(0)

    async def wait_for(self, pred, timeout: float = 3.0, msg: str = "condition") -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not pred():
            if loop.time() > deadline:
                raise AssertionError(
                    f"timeout waiting for {msg}; state={self.controller.state}, states={[s.value for s in self.states_log]}"
                )
            await asyncio.sleep(0.005)
