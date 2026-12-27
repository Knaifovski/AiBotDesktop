"""Контроллер ассистента: конечный автомат, обработка кадров, оркестрация STT → LLM → TTS → плеер.

Единственный потребитель аудиокадров — этот класс (в одном asyncio-цикле). Тяжёлые
синхронные операции (STT, TTS) уходят в пул потоков, воспроизведение — в отдельный поток плеера.
Пока идёт обработка/ответ, цикл продолжает читать кадры и слушает кодовое слово для отбоя.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Protocol

import numpy as np

from ..audio.beep import load_sound
from ..audio.devices import FRAME_MS, SAMPLE_RATE
from ..audio.wav import write_wav
from ..chunker import SentenceChunker
from ..commands import CommandMatcher, clean_command_text, wake_word_match
from ..config import Config, ConfigBox, restart_required_changes, split_restart_changes
from ..llm import LlmError
from ..sessions import SessionManager
from ..stt import SttError, is_hallucination_text, is_silent_audio
from ..textnorm import normalize_for_tts
from ..wake.factory import effective_wake_engine, expand_wake_phrases, wake_alias_map
from .recorder import CommandRecorder, RecorderEvent
from .state import State, StateTracker, state_label
from .stt_wake import SttWakeCapture


class FrameSource(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def get(self, timeout: float) -> np.ndarray | None: ...


class Player(Protocol):
    def enqueue(self, audio: np.ndarray, sample_rate: int) -> None: ...
    def stop(self) -> None: ...
    async def wait_idle(self) -> None: ...


class SttLike(Protocol):
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000) -> str: ...


class TtsLike(Protocol):
    def synthesize(self, text: str) -> tuple[np.ndarray, int]: ...


class LlmLike(Protocol):
    def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]: ...


class WakeLike(Protocol):
    def feed(self, frame: np.ndarray) -> list[Any]: ...
    def apply_thresholds(self, words: list[Any]) -> None: ...
    def close(self) -> None: ...


class VadLike(Protocol):
    def speech_prob(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


@dataclass
class _AbortCheck:
    wake_triggered: bool
    needed: int
    frames: list[np.ndarray] = field(default_factory=list)


class Controller:
    def __init__(
        self,
        cfg: Config,
        *,
        frame_source: FrameSource,
        wake: WakeLike,
        vad: VadLike,
        stt: SttLike,
        llm: LlmLike,
        tts: TtsLike,
        player: Player,
        matcher: CommandMatcher | None = None,
        sessions: SessionManager | None = None,
        logger: logging.Logger | None = None,
        clock: Callable[[], float] | None = None,
        frame_source_factory: Callable[[], FrameSource] | None = None,
    ) -> None:
        self._box = ConfigBox(cfg)
        self._log = logger or logging.getLogger("voice_assistant")
        self._frame_source = frame_source
        # фабрика нужна, чтобы переоткрыть захват на новом устройстве без перезапуска (FR-10.8)
        self._frame_source_factory = frame_source_factory
        self._wake = wake
        self._vad = vad
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._player = player
        self._matcher = matcher or CommandMatcher(cfg.commands)
        self._sessions = sessions or SessionManager(cfg.session, logger=self._log)
        self._clock = clock or time.monotonic
        self.states = StateTracker(self._log)
        self._wake_engine = effective_wake_engine(cfg.wake)
        self._wake_phrases = expand_wake_phrases(cfg.wake)
        self._wake_alias_map = wake_alias_map(cfg.wake)

        self._ui_events: asyncio.Queue[str] = asyncio.Queue()
        self._stop_event = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[None] | None = None
        self._aux_tasks: set[asyncio.Task[Any]] = set()
        self._recorder: CommandRecorder | None = None
        self._abort_check: _AbortCheck | None = None
        self._abort_eval_running = False
        self._stt_lock = asyncio.Lock()
        self._audio_lock = asyncio.Lock()
        # сводка таймингов последнего ответа (для веб-панели): мс по этапам или None
        self.last_turn: dict[str, int | None] | None = None
        # ошибка открытия/переоткрытия микрофона (показывается в панели, не роняет приложение)
        self.audio_error: str | None = None
        # FR-1.12: активация через локальный STT — захват окна фразы в ожидании.
        # Движок фактический: openwakeword без моделей автоматически превращается в stt (D-035).
        self._stt_wake: SttWakeCapture | None = (
            SttWakeCapture(vad, self._box.get, frame_ms=FRAME_MS, logger=self._log)
            if self._wake_engine == "stt"
            else None
        )
        self._stt_wake_busy = False
        # последняя попытка STT-активации (для диагностики в панели): что услышали, совпало ли
        self.last_wake: dict[str, Any] | None = None
        # FR-4.15 (D-038): окно продолжения после ответа — флаг для _finish_command_task и старт окна
        self._follow_up_pending = False
        self._follow_up_started_at: float | None = None

    # --- доступ к состоянию ---

    @property
    def cfg(self) -> Config:
        return self._box.cfg

    @property
    def state(self) -> State:
        return self.states.state

    @property
    def sessions(self) -> SessionManager:
        return self._sessions

    @property
    def stt(self) -> SttLike:
        return self._stt

    @property
    def llm(self) -> LlmLike:
        return self._llm

    @property
    def tts(self) -> TtsLike:
        return self._tts

    @property
    def player(self) -> Player:
        return self._player

    @property
    def follow_up_ms(self) -> int | None:
        """Сколько миллисекунд осталось в окне продолжения после ответа (для панели), или None."""
        if self.state != State.FOLLOW_UP or self._follow_up_started_at is None:
            return None
        window_ms = self.cfg.session.follow_up_s * 1000.0
        left = window_ms - (self._clock() - self._follow_up_started_at) * 1000.0
        return max(0, int(round(left)))

    # --- внешние события (можно звать из любых потоков: хоткеи, трей, сигналы) ---

    def post_ui_event(self, name: str) -> None:
        loop = self._loop
        if loop is None:
            return

        def _put() -> None:
            self._ui_events.put_nowait(name)

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass

    def request_stop(self) -> None:
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._stop_event.set)
        except RuntimeError:
            pass

    # --- конфигурация (hot-reload) ---

    def apply_config(self, new_cfg: Config) -> None:
        old = self._box.cfg
        self._box.set(new_cfg)
        self._matcher.update(new_cfg.commands)
        self._wake.apply_thresholds(new_cfg.wake.words)
        self._wake_phrases = expand_wake_phrases(new_cfg.wake)
        self._wake_alias_map = wake_alias_map(new_cfg.wake)
        self._sessions.update_config(new_cfg.session)
        logging.getLogger().setLevel(new_cfg.app.log_level)
        soft, hard = split_restart_changes(restart_required_changes(old, new_cfg))
        if soft:
            self._schedule_audio_restart()
        if hard:
            self._log.warning(
                "Конфигурация перезагружена; для применения %s нужен перезапуск приложения",
                ", ".join(hard),
            )
        elif soft:
            self._log.info("Конфигурация перезагружена; аудиоустройства применяю на лету")
        else:
            self._log.info("Конфигурация перезагружена и применена на лету")

    # --- аудиоустройства без перезапуска процесса (FR-10.8) ---

    def _schedule_audio_restart(self) -> None:
        loop = self._loop
        if loop is None or self._frame_source_factory is None:
            return

        def _start() -> None:
            self._spawn(self._restart_audio_logged())

        try:
            loop.call_soon_threadsafe(_start)
        except RuntimeError:
            pass

    async def _restart_audio_logged(self) -> None:
        try:
            await self.restart_audio()
        except Exception as exc:  # noqa: BLE001
            self._log.error("Не удалось применить аудиоустройства: %s", exc)

    async def restart_audio(self) -> None:
        """Переоткрыть захват микрофона и звуковой поток плеера на устройствах из текущей конфигурации."""
        factory = self._frame_source_factory
        if factory is None:
            return
        async with self._audio_lock:
            if self.state in (State.LISTENING, State.FOLLOW_UP, State.PROCESSING, State.SPEAKING):
                await self._abort("смена аудиоустройства", beep=False)
            old = self._frame_source
            with contextlib.suppress(Exception):
                await old.stop()
            new = factory()
            try:
                await new.start()
            except Exception as exc:  # noqa: BLE001 - микрофон мог не открыться: панель должна остаться живой
                self.audio_error = str(exc)
                self._log.error("Не удалось переоткрыть микрофон: %s", exc)
                raise
            self._frame_source = new
            self.audio_error = None
            with contextlib.suppress(Exception):
                # закрывает текущий поток вывода; следующий звук откроется на новом устройстве
                self._player.stop()
            cfg = self.cfg
            self._log.info(
                "Аудиоустройства применены: вход=%r, выход=%r",
                cfg.audio.input_device,
                cfg.audio.output_device,
            )

    async def pause_capture(self) -> None:
        """Временно остановить захват (на время пробы микрофона из веб-интерфейса)."""
        async with self._audio_lock:
            await self._frame_source.stop()

    async def resume_capture(self) -> None:
        """Возобновить захват после pause_capture()."""
        async with self._audio_lock:
            try:
                await self._frame_source.start()
                self.audio_error = None
            except Exception as exc:  # noqa: BLE001
                self.audio_error = str(exc)
                self._log.error("Не удалось возобновить захват микрофона: %s", exc)

    async def transcribe(self, audio: np.ndarray) -> str:
        """Распознать фрагмент 16 кГц моно — общая точка для команд, отбоя и пробы микрофона.

        Тишина/тихий шум не отправляются в Whisper, а типовые «субтитровые» галлюцинации
        на выходе отбрасываются (иначе бот отвечает на «Продолжение следует…» в тишине).
        """
        min_rms = self.cfg.vad.min_rms
        if is_silent_audio(audio, min_rms):
            self._log.info("STT пропущен: слишком тихо (RMS ниже %.4f)", min_rms)
            return ""
        async with self._stt_lock:
            text = await asyncio.to_thread(self._stt.transcribe, audio)
        text = (text or "").strip()
        if is_hallucination_text(text):
            self._log.info("STT: отфильтрована галлюцинация: «%s»", text)
            return ""
        return text

    # --- основной цикл ---

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        try:
            await self._frame_source.start()
            self.audio_error = None
        except Exception as exc:  # noqa: BLE001 - микрофон не открылся: не роняем приложение, панель должна жить
            self.audio_error = str(exc)
            self._log.error(
                "Не удалось открыть микрофон: %s. Веб-панель остаётся доступной — выбери другое устройство "
                "ввода на вкладке «Звук» или проверь, не занят ли микрофон другим приложением.",
                exc,
            )
        self._log.info("Ассистент запущен, состояние: %s", state_label(self.state))
        try:
            while not self._stop_event.is_set():
                self._drain_ui_events()
                if self._stop_event.is_set():
                    break
                frame = await self._frame_source.get(0.05)
                if frame is not None:
                    try:
                        self._on_frame(np.asarray(frame, dtype=np.float32).reshape(-1))
                    except Exception:  # noqa: BLE001 - ошибка одного кадра не должна останавливать ассистента
                        self._log.exception("Ошибка обработки аудиокадра")
                await asyncio.sleep(0)
        finally:
            await self._shutdown()

    async def _shutdown(self) -> None:
        self._log.info("Остановка ассистента…")
        self._abort_check = None
        self._recorder = None
        task, self._task = self._task, None
        tasks: list[asyncio.Task[Any]] = []
        if task is not None and not task.done():
            task.cancel()
            tasks.append(task)
        for t in list(self._aux_tasks):
            if not t.done():
                t.cancel()
            tasks.append(t)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            self._player.stop()
        close = getattr(self._player, "close", None)
        if close is not None:
            with contextlib.suppress(Exception):
                close()
        with contextlib.suppress(Exception):
            await self._frame_source.stop()
        with contextlib.suppress(Exception):
            self._wake.close()
        self._log.info("Ассистент остановлен")

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._aux_tasks.add(task)
        task.add_done_callback(self._aux_tasks.discard)
        return task

    # --- UI-события ---

    def _drain_ui_events(self) -> None:
        while True:
            try:
                ev = self._ui_events.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._on_ui_event(ev)

    def _on_ui_event(self, ev: str) -> None:
        self._log.info("Событие: %s", ev)
        if ev == "quit":
            self._stop_event.set()
        elif ev == "abort":
            if self.state in (State.PROCESSING, State.SPEAKING, State.LISTENING, State.FOLLOW_UP):
                self._spawn(self._abort("горячая клавиша"))
        elif ev == "toggle_mute":
            self._toggle_mute()
        elif ev == "listen":
            # FR-10.14: push-to-talk — кнопка «Сказать» в панели или горячая клавиша.
            # Работает без кодового слова (полезно, пока модели KWS не обучены).
            if self.state == State.IDLE:
                self._log.info("Команда «Сказать»: начинаю запись")
                self._start_listening(self._clock())
            elif self.state in (State.LISTENING, State.FOLLOW_UP):
                self._log.info("Команда «Сказать»: завершаю запись досрочно")
                self._finish_recording("manual")
            elif self.state == State.MUTED:
                self._log.info("Прослушивание на паузе — сначала снимите паузу")
            else:
                self._log.info("Ассистент занят — «Сказать» сейчас недоступно")
        elif ev == "reset_session":
            if self.state == State.FOLLOW_UP:
                self._recorder = None
                self._set_state(State.IDLE)
                self._sessions.start_new("горячая клавиша")
                self._log.info("Сессия сброшена горячей клавишей (окно продолжения отменено)")
            elif self.state in (State.IDLE, State.MUTED):
                self._sessions.start_new("горячая клавиша")
                self._log.info("Сессия сброшена горячей клавишей")
            else:
                self._log.info("Сброс сессии доступен только в ожидании")

    def _toggle_mute(self) -> None:
        if self.state in (State.IDLE, State.FOLLOW_UP):
            if self.state == State.FOLLOW_UP:
                self._recorder = None
                self._follow_up_pending = False
            self._set_state(State.MUTED)
        elif self.state == State.MUTED:
            self._set_state(State.IDLE)
        else:
            self._log.info("Пауза доступна только в состоянии ожидания")

    # --- обработка кадров ---

    def _on_frame(self, frame: np.ndarray) -> None:
        state = self.state
        if state in (State.MUTED, State.ABORTING):
            return
        now = self._clock()
        hits = self._wake.feed(frame)
        # В окне продолжения кодовое слово не обязательно и не завершает запись досрочно (D-038):
        # если пользователь по привычке скажет «Саша, а завтра?» — слово просто вырежется из команды.
        if hits and state != State.FOLLOW_UP:
            for h in hits:
                self._log.info("Кодовое слово: «%s» (score %.2f)", h.phrase, h.score)
            self._handle_wake_hit(hits[0], now)
            state = self.state
        if state in (State.LISTENING, State.FOLLOW_UP):
            self._feed_recorder(frame, now)
        elif state in (State.PROCESSING, State.SPEAKING):
            self._feed_abort_detection(frame)
        elif state == State.IDLE and self._stt_wake is not None and not self._stt_wake_busy:
            window = self._stt_wake.feed(frame, now)
            if window is not None:
                self._spawn(self._evaluate_stt_wake(window))

    def _handle_wake_hit(self, hit: Any, now: float) -> None:
        state = self.state
        if state == State.FOLLOW_UP:
            return
        if state == State.IDLE:
            self._start_listening(now)
        elif state == State.LISTENING:
            self._log.info("Повторное кодовое слово во время записи — завершаю запись досрочно")
            self._finish_recording("wake_repeat")
        elif state in (State.PROCESSING, State.SPEAKING):
            if self._abort_check is None and not self._abort_eval_running:
                self._log.debug("Кодовое слово во время %s — проверяю команду отбоя", state_label(state))
                self._start_abort_check(wake_triggered=True)

    # --- запись команды ---

    def _start_listening(self, now: float) -> None:
        self._follow_up_pending = False
        self._abort_check = None
        self._recorder = CommandRecorder(self._vad, self.cfg.vad, frame_ms=FRAME_MS)
        self._recorder.start(now)
        self._set_state(State.LISTENING)
        self._play_beep("activation")

    def _start_follow_up(self) -> None:
        """FR-4.15 (D-038): окно продолжения после ответа — слушаем без кодового слова."""
        window_s = self.cfg.session.follow_up_s
        window_ms = int(round(window_s * 1000))
        if window_ms <= 0:
            self._set_state(State.IDLE)
            return
        now = self._clock()
        # Блипа активации нет, поэтому не выбрасываем начало фразы (preroll_discard_ms=0);
        # таймаут «не начал говорить» = окно продолжения, дальше запись как обычно.
        follow_vad = self.cfg.vad.model_copy(
            update={"no_speech_timeout_ms": window_ms, "preroll_discard_ms": 0}
        )
        self._abort_check = None
        self._recorder = CommandRecorder(self._vad, follow_vad, frame_ms=FRAME_MS)
        self._recorder.start(now)
        self._follow_up_started_at = now
        self._log.info("Окно продолжения: %.1f с — можно задать вопрос без кодового слова", window_s)
        self._set_state(State.FOLLOW_UP)

    def _feed_recorder(self, frame: np.ndarray, now: float) -> None:
        rec = self._recorder
        if rec is None:
            return
        event = rec.feed(frame, now)
        if event == RecorderEvent.DONE:
            self._finish_recording("done")
        elif event == RecorderEvent.NO_SPEECH:
            self._finish_recording("follow_up_timeout" if self.state == State.FOLLOW_UP else "no_speech")

    def _finish_recording(self, reason: str) -> None:
        rec, self._recorder = self._recorder, None
        if rec is None:
            return
        self._follow_up_pending = False
        # досрочное завершение (повторное кодовое слово) — забираем то, что успели записать
        audio = rec.finish() if rec.active else rec.audio
        if reason in ("no_speech", "follow_up_timeout") or audio is None or audio.size == 0:
            if reason == "follow_up_timeout":
                self._log.info("Окно продолжения истекло — возврат в ожидание")
            else:
                self._log.info("Запись команды завершена без речи (%s) — возврат в ожидание", reason)
            self._set_state(State.IDLE)
            return
        self._log.info("Запись команды завершена (%s): %.2f с", reason, audio.size / SAMPLE_RATE)
        if self.cfg.app.save_audio_debug:
            self._spawn(self._save_debug_audio(audio))
        self.last_turn = None
        self._set_state(State.PROCESSING)
        self._task = asyncio.create_task(self._process_command(audio, reason))

    async def _save_debug_audio(self, audio: np.ndarray) -> None:
        def _write() -> Path:
            ts = time.strftime("%Y%m%d-%H%M%S")
            path = Path(self.cfg.app.debug_audio_dir) / f"{ts}-command.wav"
            write_wav(path, audio, SAMPLE_RATE)
            return path

        try:
            path = await asyncio.to_thread(_write)
            self._log.info("Отладочная запись сохранена: %s", path)
        except Exception:  # noqa: BLE001
            self._log.exception("Не удалось сохранить отладочную запись")

    # --- обнаружение отбоя/прерывания во время обработки и воспроизведения ---

    def _start_abort_check(self, wake_triggered: bool) -> None:
        needed = max(1, math.ceil(self.cfg.wake.abort_check_window_ms / FRAME_MS))
        self._abort_check = _AbortCheck(wake_triggered=wake_triggered, needed=needed)

    def _feed_abort_detection(self, frame: np.ndarray) -> None:
        check = self._abort_check
        if check is not None:
            check.frames.append(frame)
            if len(check.frames) >= check.needed:
                self._abort_check = None
                audio = np.concatenate(check.frames).astype(np.float32)
                self._spawn(self._evaluate_abort_check(audio, check.wake_triggered))
            return
        # В режиме STT-активации (FR-1.12) кодовое слово ловит не KWS, поэтому отбой во время
        # обработки/ответа ловим так же, как allow_bare_stop: VAD → короткое окно → STT → матч отбоя.
        stt_mode = self._stt_wake is not None
        bare_stop = self.state == State.SPEAKING and self.cfg.commands.allow_bare_stop
        if self._abort_check is None and not self._abort_eval_running and (stt_mode or bare_stop):
            prob = self._vad.speech_prob(frame)
            if prob >= self.cfg.vad.threshold:
                self._log.debug(
                    "Речь во время %s (%s) — проверяю команду отбоя", state_label(self.state),
                    "STT-активация" if stt_mode else "allow_bare_stop",
                )
                self._vad.reset()
                self._start_abort_check(wake_triggered=stt_mode)
                assert self._abort_check is not None
                self._abort_check.frames.append(frame)

    async def _evaluate_abort_check(self, audio: np.ndarray, wake_triggered: bool) -> None:
        self._abort_eval_running = True
        try:
            text = await self.transcribe(audio)
            text = (text or "").strip()
            self._log.info("Проверка отбоя: «%s»", text)
            if not text:
                return
            cleaned = clean_command_text(text, self._wake_phrases) or text
            phrase = self._matcher.match_abort(text, wake_triggered=wake_triggered) or self._matcher.match_abort(
                cleaned, wake_triggered=wake_triggered
            )
            if phrase:
                await self._abort(f"отбой: «{phrase}»")
            else:
                self._log.info("Это не команда отбоя — продолжаю")
        except SttError as exc:
            self._log.warning("Не удалось проверить команду отбоя: %s", exc)
        except asyncio.CancelledError:
            raise
        finally:
            self._abort_eval_running = False

    async def _abort(self, reason: str, *, beep: bool = True) -> None:
        """Единая точка отбоя/прерывания (FR-2.6–2.8, FR-5.5, FR-6.5–6.7)."""
        if self.state == State.ABORTING:
            return
        self._log.info("ОТБОЙ: %s", reason)
        current = asyncio.current_task()
        task, self._task = self._task, None
        if task is not None and task is not current and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._recorder = None
        self._abort_check = None
        self._follow_up_pending = False
        self._set_state(State.ABORTING)
        with contextlib.suppress(Exception):
            self._player.stop()
        if beep and self.cfg.audio.beep.enabled:
            self._play_beep("abort")
            with contextlib.suppress(Exception):
                await self._player.wait_idle()
        if self.state == State.ABORTING:
            self._set_state(State.IDLE)

    # --- сигналы ---

    def _set_state(self, state: State) -> None:
        if state != State.FOLLOW_UP:
            self._follow_up_started_at = None
        self.states.set(state)
        if state != State.IDLE and self._stt_wake is not None:
            self._stt_wake.reset()

    def _play_beep(self, kind: str) -> None:
        b = self.cfg.audio.beep
        if not b.enabled:
            return
        try:
            if kind == "activation":
                audio, sr = load_sound(
                    b.activation_file, b.activation_frequency_hz, b.activation_duration_ms, b.volume
                )
            else:
                audio, sr = load_sound(b.abort_file, b.abort_frequency_hz, b.abort_duration_ms, b.volume)
            self._player.enqueue(audio, sr)
        except Exception:  # noqa: BLE001
            self._log.exception("Не удалось воспроизвести звуковой сигнал")

    # --- обработка команды: STT → (echo | LLM → TTS → плеер) ---

    async def _evaluate_stt_wake(self, audio: np.ndarray) -> None:
        """FR-1.12: окно из ожидания → STT → нечёткий поиск кодового слова → активация или сразу команда."""
        self._stt_wake_busy = True
        record: dict[str, Any] = {
            "at": time.time(),
            "text": None,
            "matched": None,
            "canonical": None,
            "remainder": "",
            "ok": False,
            "error": None,
        }
        self.last_wake = record
        try:
            try:
                text = (await self.transcribe(audio) or "").strip()
            except SttError as exc:
                record["error"] = str(exc)
                self._log.warning("STT-активация: ошибка распознавания: %s", exc)
                return
            record["text"] = text or None
            if not text:
                return
            self._log.info("STT-активация: услышал «%s»", text)
            cfg = self.cfg
            phrase, remainder = wake_word_match(text, self._wake_phrases, cfg.wake.stt_match_threshold)
            if phrase is None:
                self._log.debug("STT-активация: кодового слова нет — игнорирую")
                return
            if self.state != State.IDLE:
                return
            canonical = self._wake_alias_map.get(phrase, phrase)
            record.update({"matched": phrase, "canonical": canonical, "remainder": remainder, "ok": True})
            self._log.info("Кодовое слово (STT): «%s» ← «%s»", canonical, text)
            rest = remainder.strip(" ,.!?:;-—–…")
            if rest:
                self._log.info("Команда вместе с кодовым словом: «%s»", remainder)
                self._play_beep("activation")
                self.last_turn = None
                self._set_state(State.PROCESSING)
                self._task = asyncio.create_task(
                    self._process_recognized_text(remainder, {"t_speech_end": self._clock()})
                )
            else:
                self._start_listening(self._clock())
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            self._log.exception("Ошибка STT-активации")
        finally:
            self._stt_wake_busy = False

    async def _process_command(self, audio: np.ndarray, stop_reason: str) -> None:
        timings: dict[str, float] = {"t_speech_end": self._clock()}
        try:
            t0 = self._clock()
            text = await self.transcribe(audio)
            t_stt = self._clock()
            timings["t_stt_done"] = t_stt
            text = (text or "").strip()
            self._log.info("STT (%.2f с): «%s»", t_stt - t0, text)
            if not text:
                # тишина/шум/отфильтрованная галлюцинация: молча возвращаемся в ожидание,
                # без блипа отбоя, без сообщения в сессию и без вызова LLM (и без окна продолжения)
                self._log.info("STT не распознал речь — возвращаюсь в ожидание")
                return
            await self._apply_command_text(text, timings)
        except asyncio.CancelledError:
            self._log.info("Обработка команды отменена")
            raise
        except SttError as exc:
            self._log.error("Ошибка STT: %s", exc)
            await self._speak_error(self.cfg.errors.stt)
        except LlmError as exc:
            self._log.error("Ошибка LLM (%s): %s", exc.kind, exc.detail)
            self._sessions.rollback_last_user()
            await self._speak_error(self._error_message(exc.kind))
        except Exception:  # noqa: BLE001
            self._log.exception("Непредвиденная ошибка обработки команды")
            self._sessions.rollback_last_user()
            await self._speak_error(self.cfg.errors.llm)
        finally:
            self._finish_command_task()

    async def _process_recognized_text(self, text: str, timings: dict[str, float]) -> None:
        """Команда уже распознана заранее (STT-активация: «Саша, какая погода?» одной фразой)."""
        try:
            self._log.info("Команда из STT-активации: «%s»", text)
            await self._apply_command_text(text, timings)
        except asyncio.CancelledError:
            self._log.info("Обработка команды отменена")
            raise
        except LlmError as exc:
            self._log.error("Ошибка LLM (%s): %s", exc.kind, exc.detail)
            self._sessions.rollback_last_user()
            await self._speak_error(self._error_message(exc.kind))
        except Exception:  # noqa: BLE001
            self._log.exception("Непредвиденная ошибка обработки команды")
            self._sessions.rollback_last_user()
            await self._speak_error(self.cfg.errors.llm)
        finally:
            self._finish_command_task()

    def _finish_command_task(self) -> None:
        if self._task is asyncio.current_task():
            self._task = None
            follow_up = self._follow_up_pending
            self._follow_up_pending = False
            if follow_up and self.state == State.SPEAKING and self.cfg.session.follow_up_s > 0:
                self._start_follow_up()
            elif self.state in (State.PROCESSING, State.SPEAKING):
                self._set_state(State.IDLE)

    async def _apply_command_text(self, text: str, timings: dict[str, float]) -> None:
        cleaned = clean_command_text(text, self._wake_phrases)
        if not cleaned:
            self._log.info("Команда пустая или состоит только из кодового слова — отбой")
            await self._abort("пустая команда")
            return
        # отбой ищем и в очищенном тексте, и в исходном: «Саня стой» после
        # вырезания кодового слова превратилось бы в «стой» и потеряло смысл
        abort_phrase = self._matcher.match_abort(cleaned, wake_triggered=True) or self._matcher.match_abort(
            text, wake_triggered=True
        )
        if abort_phrase:
            await self._abort(f"команда отбоя: «{abort_phrase}»")
            return
        if self._matcher.match_new_session(cleaned):
            self._sessions.start_new("голосовая команда")
            self._log.info("Сессия сброшена голосовой командой")
            await self._speak_plain(self.cfg.errors.new_session)
            return
        if self.cfg.app.echo_mode:
            self._log.info("[echo] %s", cleaned)
            return

        self._sessions.check_idle_timeout()
        self._sessions.add_user(cleaned)
        messages = self._sessions.build_messages(self.cfg.llm.system_prompt)
        await self._run_llm_and_speak(messages, timings)

    def _error_message(self, kind: str) -> str:
        e = self.cfg.errors
        return {"auth": e.auth, "rate_limit": e.rate_limit, "network": e.network}.get(kind, e.llm)

    async def _speak_error(self, message: str) -> None:
        self._log.info("Сообщение пользователю: %s", message)
        await self._speak_plain(message)

    async def _speak_plain(self, text: str) -> None:
        if not text.strip():
            return
        try:
            audio, sr = await asyncio.to_thread(self._tts.synthesize, text)
        except Exception as exc:  # noqa: BLE001
            self._log.error("Не удалось озвучить сообщение «%s»: %s", text, exc)
            return
        if self.state == State.PROCESSING:
            self._set_state(State.SPEAKING)
        self._player.enqueue(audio, sr)
        with contextlib.suppress(Exception):
            await self._player.wait_idle()

    async def _run_llm_and_speak(self, messages: list[dict[str, str]], timings: dict[str, float]) -> None:
        cfg = self.cfg
        chunker = SentenceChunker(cfg.tts.min_chunk_chars, cfg.tts.max_chunk_chars)
        text_q: asyncio.Queue[str | None] = asyncio.Queue()
        raw_parts: list[str] = []
        first_token: float | None = None
        spoken_any = False
        tts_failed = False

        async def synth_worker() -> None:
            nonlocal spoken_any, tts_failed
            while True:
                piece = await text_q.get()
                if piece is None:
                    break
                speak_text = normalize_for_tts(piece)
                if not speak_text:
                    continue
                try:
                    audio, sr = await asyncio.to_thread(self._tts.synthesize, speak_text)
                except Exception as exc:  # noqa: BLE001
                    self._log.error("Ошибка синтеза речи: %s", exc)
                    if not spoken_any:
                        tts_failed = True
                        break
                    continue
                if audio is None or len(audio) == 0:
                    continue
                if not spoken_any:
                    spoken_any = True
                    timings["t_first_audio"] = self._clock()
                    if self.state == State.PROCESSING:
                        self._set_state(State.SPEAKING)
                self._player.enqueue(audio, sr)

        synth_task = asyncio.create_task(synth_worker())
        try:
            async for delta in self._llm.stream(messages):
                if first_token is None:
                    first_token = self._clock()
                raw_parts.append(delta)
                for piece in chunker.feed(delta):
                    text_q.put_nowait(piece)
            for piece in chunker.flush():
                text_q.put_nowait(piece)
            text_q.put_nowait(None)
            await synth_task

            if tts_failed:
                answer = "".join(raw_parts).strip()
                self._log.error("Синтез речи недоступен — ответ не озвучен. Текст ответа: %s", answer)
                self._player.stop()
                if cfg.audio.beep.enabled:
                    self._play_beep("abort")
                if answer:
                    self._sessions.add_assistant(answer)
                return

            await self._player.wait_idle()
            answer = "".join(raw_parts).strip()
            if answer:
                self._sessions.add_assistant(answer)
            timings["t_done"] = self._clock()
            self._log_latency(timings, first_token)
        except asyncio.CancelledError:
            synth_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await synth_task
            partial = "".join(raw_parts).strip()
            if partial:
                self._sessions.add_assistant(partial, partial=True)
                self._log.info("Ответ прерван; частичный текст (%d симв.) сохранён в историю", len(partial))
            else:
                self._sessions.rollback_last_user()
            raise
        except Exception:
            synth_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await synth_task
            raise
        # FR-4.15: после озвученного ответа откроем окно продолжения (см. _finish_command_task).
        # Небольшая пауза-«guard»: wait_idle() возвращается, когда последний блок уже записан в поток,
        # но звук ещё доигрывает в буфере/комнате — иначе микрофон ловит хвост ответа как «вопрос».
        if spoken_any:
            guard_ms = self.cfg.session.follow_up_guard_ms
            if self.cfg.session.follow_up_s > 0 and guard_ms > 0:
                await asyncio.sleep(guard_ms / 1000.0)
            self._follow_up_pending = True

    def _log_latency(self, timings: dict[str, float], t_first_token: float | None) -> None:
        te = timings.get("t_speech_end")
        ts = timings.get("t_stt_done")
        ta = timings.get("t_first_audio")
        td = timings.get("t_done")

        def _ms(a: float | None, b: float | None) -> int | None:
            return round(1000 * (b - a)) if a is not None and b is not None else None

        summary: dict[str, int | None] = {
            "stt_ms": _ms(te, ts),
            "first_token_ms": _ms(ts, t_first_token),
            "tts_first_audio_ms": _ms(t_first_token, ta),
            "first_audio_ms": _ms(te, ta),
            "total_ms": _ms(te, td),
        }
        self.last_turn = summary
        parts: list[str] = []
        if te is not None and ts is not None:
            parts.append(f"STT {1000 * (ts - te):.0f} мс")
        if ts is not None and t_first_token is not None:
            parts.append(f"первый токен LLM {1000 * (t_first_token - ts):.0f} мс")
        if t_first_token is not None and ta is not None:
            parts.append(f"TTS до первого звука {1000 * (ta - t_first_token):.0f} мс")
        if te is not None and ta is not None:
            parts.append(f"ИТОГО до первого звука {1000 * (ta - te):.0f} мс")
        if te is not None and td is not None:
            parts.append(f"вся реплика {1000 * (td - te):.0f} мс")
        self._log.info("Латентность: %s", ", ".join(parts) if parts else "нет данных")
