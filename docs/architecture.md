# Архитектура

## Общая схема

```
                 ┌──────────────────────────── один asyncio-цикл ────────────────────────────┐
 микрофон ──► SoundDeviceSource ──► asyncio.Queue кадров (16 кГц моно, 80 мс = 1280 сэмплов)
 (PortAudio)         или WavFrameSource (отладка)                                              │
                                         │                                                     │
                                         ▼                                                     │
                              Controller._on_frame(frame)                                     │
                    ┌────────────────────┼──────────────────────────┐                         │
                    ▼                    ▼                          ▼                         │
              WakeEngine.feed      CommandRecorder            Abort-проверка                │
              (openWakeWord)       (VAD: silero/energy)       (окно 1 с → STT → матч)        │
                    │                    │                          │                         │
                    │ хит                │ DONE                     │ совпало                 │
                    ▼                    ▼                          ▼                         │
              LISTENING ──(тишина)──► PROCESSING ──► SPEAKING ──(доиграло)──► IDLE           │
                    │                    │              │                                        │
                    └──── _abort() ◄─────┴──────────────┘ (слово отбоя / хоткей / пустая команда)
                                         │
                        ❯ asyncio.to_thread(STT.transcribe)         faster-whisper (CUDA→CPU)
                        ❯ LLM.stream() (async, OpenAI SDK)          DeepSeek / OpenAI-compatible
                        ❯ SentenceChunker → queue текста
                        ❯ asyncio.to_thread(TTS.synthesize)         Silero (torch.hub, CPU)
                        ❯ AudioPlayer.enqueue() (поток плеера)      sounddevice OutputStream
```

Тяжёлые синхронные операции (STT, TTS) выполняются в пуле потоков через `asyncio.to_thread`; воспроизведение —
в отдельном потоке `AudioPlayer`. Единственный потребитель кадров — `Controller`, поэтому состояние и тайминги
не требуют блокировок.

## Модули

| Модуль | Ответственность |
|---|---|
| `config.py` | pydantic-схема `Config` (дефолты, ограничения, `extra="forbid"`), `load_config`/`parse_config_toml`/`dump_config_toml`/`save_config_file`, `ConfigError`, `ConfigBox`, `ConfigWatcher` (+`sync_stamp`), `restart_required_changes`/`split_restart_changes`, `load_or_create_token`, `api_key_source` |
| `audio/devices.py` | список устройств, `resolve_device(spec, kind)` (default / индекс / подстрока имени), константы формата (16 кГц вход, 48 кГц выход, кадр 80 мс) |
| `audio/capture.py` | `SoundDeviceSource`: InputStream открывается на родной частоте устройства (кандидаты `input_sample_rates`: native → 48000 → 44100 → 32000 → 16000 — на Windows 16 кГц часто не поддерживается), callback → `_on_block` в цикле → `FrameResampler` (soxr.ResampleStream) → кадры 16 кГц/80 мс в asyncio.Queue (при переполнении выкидывается старейший); `WavFrameSource` (реплей WAV, собственные покадровые часы) |
| `audio/player.py` | `AudioPlayer`: очередь чанков, поток-воркер, `OutputStream` на родной частоте устройства вывода (кандидаты native → 48000 → 44100) с ресемплингом под неё, громкость, `stop()` (очистка очереди + `abort()`+`close()` потока), `wait_idle()`, `close()` |
| `audio/beep.py` | `make_beep` (синус с фейдами), `load_sound` (WAV из конфига или синтез) |
| `audio/resample.py` | `resample` (soxr, запасной — линейная интерполяция), `change_speed` |
| `audio/wav.py` | чтение/запись WAV 16-бит PCM |
| `vad.py` | `SileroVad` (onnxruntime, окна 512 сэмплов), `EnergyVad`, `create_vad` с деградацией |
| `core/recorder.py` | `CommandRecorder`: преролл, min_speech, тишина → DONE, лимит длительности, no-speech таймаут; обрезка ведущей/хвостовой тишины |
| `core/stt_wake.py` | `SttWakeCapture` для `wake.engine = "stt"` и авто-фолбэка `openwakeword` → `stt` (FR-1.12, D-035): VAD копит пре-ролл, собирает окно фразы (тишина `stt_silence_ms` / максимум `stt_max_window_s`), отбрасывает слишком короткий шум, логирует окно на DEBUG; контроллер распознаёт окно через `transcribe()` и ищет кодовое слово `wake_word_match` (нечёткое сравнение; согласный скелет — только при ≥4 согласных, D-037; алиасы `wake.words[].aliases`) |
| `core/state.py` | `State` (idle/listening/processing/speaking/aborting/muted), русские подписи, `StateTracker` с логом и слушателями |
| `core/controller.py` | FSM и оркестрация: обработка кадров, отбой, запись, STT/LLM/TTS-конвейер, историей через `SessionManager`, латентность, UI-события, hot-reload |
| `wake/base.py` | `WakeHit`, `WakeEngine` (протокол), `NullWakeEngine` |
| `wake/openwakeword_engine.py` | `OpenWakeWordEngine`: ONNX-модели из `wake.model_dir`, порог на слово, кулдаун, `apply_thresholds` |
| `wake/factory.py` | выбор движка (`effective_wake_engine`): `openwakeword` без единой модели кодовых слов → `stt` (авто-фолбэк, D-035, предупреждение в лог); `missing_wake_models`, `expand_wake_phrases`/`wake_alias_map` (алиасы слов); безопасная деградация до `NullWakeEngine` |
| `stt.py` | `FasterWhisperStt` (ленивая загрузка, auto cuda→cpu, `SttError`) |
| `llm.py` | `LlmClient` (AsyncOpenAI, стриминг, ретраи, маппинг ошибок в `LlmError(kind)`) |
| `sessions.py` | `SessionManager`, `Session`, `Message`, `JsonlSessionStore`, `NullSessionStore`, обрезка контекста, таймаут |
| `tts.py` | `SileroTts` (torch.hub, по умолчанию `v5_6_ru`, поддерживается `v4_ru`; ленивая загрузка и перезагрузка весов при смене `tts.model` на лету, скорость ресемплингом, авто-восстановление битого чекпоинта, `TtsError`) |
| `textnorm.py` | `normalize_for_tts`, `int_to_words_ru` |
| `chunker.py` | `SentenceChunker` |
| `commands.py` | `normalize_text`, `phrase_similarity`, `clean_command_text`, `CommandMatcher` (отбой, новая сессия) |
| `app.py` | `setup_logging`, `build_controller`, `run_app`: watcher, хоткеи, трей, сигналы |
| `ui/tray.py`, `ui/hotkeys.py` | опциональные pystray/pynput-обёртки; действия → `controller.post_ui_event`; в трее пункт «Открыть настройки» |
| `web/server.py` | `WebUI`: Starlette-приложение — статика панели, JSON API, токен-аутентификация, сохранение конфига, проба микрофона/тест звука, действия, перезапуск |
| `web/audio_probe.py` | `probe_microphone` (запись 16 кГц через sounddevice), `compute_levels` (RMS по 100 мс), `play_on_device`, `read_log_tail` |
| `web/static/*` | `index.html`, `app.js`, `style.css` — SPA без сборки (vanilla JS, опрос состояния) |
| `__main__.py` | CLI: `run [--wav] [--no-web]`, `check-config`, `list-devices`, `transcribe`, `say`, `chat` |

## Конечный автомат

```
                 кодовое слово
      ┌──────┐ ───────────────► ┌───────────┐  тишина / лимит / повтор слова   ┌────────────┐
      │ IDLE │                  │ LISTENING │ ───────────────────────────────► │ PROCESSING │
      └──────┘ ◄─────────────── └───────────┘                                  └────────────┘
        ▲  ▲   нет речи (5 с)       │                                               │
        │  │                       │ отбой                                         │ первый аудиосегмент
        │  │                       ▼                                               ▼
        │  │                  ┌──────────┐   блип отбоя, возврат              ┌──────────┐
        │  └──── ABORTING ◄───│  любое из: LISTENING / PROCESSING / SPEAKING  │ SPEAKING │
        │        (отбой)      └──────────┘                                   └──────────┘
        │                                                                         │
        │  ◄────────────────────── ответ доиграл / ошибка ─────────────────────────┘
        │
   toggle_mute (из IDLE) ⇄ MUTED (кадры игнорируются)
```

Состояния и подписи (FR-1.6, FR-9.6): `IDLE` «ожидание», `LISTENING` «слушаю», `FOLLOW_UP` «жду продолжения»
(UI «Можно ответить…», v0.7.0, D-038), `PROCESSING` «обработка», `SPEAKING` «говорю», `ABORTING` «отбой»
(короткое, на время блипа), `MUTED` «пауза».

Переходы и кто их инициирует:

| Событие | Условие | Действие |
|---|---|---|
| хит KWS | `IDLE` | `_start_listening`: recorder.start, `LISTENING`, блип активации |
| `wake.engine = "stt"`: VAD-окно в `IDLE` → STT → `wake_word_match` совпал | `IDLE` | если в окне уже есть команда — блип, `PROCESSING` и обработка текста без повторного STT; если только кодовое слово — `_start_listening`. Пока идёт распознавание (`_stt_wake_busy`), кадры не копятся |
| UI-событие `listen` (кнопка «Сказать», `POST /api/actions {listen}`, хоткей `hotkeys.listen`) | `IDLE` | то же `_start_listening` — запись без кодового слова (FR-10.14) |
| UI-событие `listen` | `LISTENING` | `_finish_recording("manual")` — досрочно закончить запись |
| хит KWS | `LISTENING` | досрочное завершение записи (`wake_repeat`) → `PROCESSING` |
| хит KWS | `PROCESSING` / `SPEAKING` | старт окна проверки отбоя (`wake_triggered=True`) |
| `RecorderEvent.DONE` | `LISTENING` | `PROCESSING`, запуск `_process_command` |
| `RecorderEvent.NO_SPEECH` | `LISTENING` | `IDLE` |
| окно отбоя → STT → фраза отбоя | `PROCESSING`/`SPEAKING`/`LISTENING` | `_abort` |
| хоткей `abort` | `LISTENING`/`FOLLOW_UP`/`PROCESSING`/`SPEAKING` | `_abort` |
| `_abort` | — | отмена задачи, `player.stop()`, `ABORTING`, блип отбоя, `IDLE` |
| первый сегмент в плеере | `PROCESSING` | `SPEAKING` |
| задача завершилась/ошибка | `PROCESSING`/`SPEAKING` | `IDLE`; после успешного озвученного ответа и `session.follow_up_s > 0` → `_start_follow_up` (`FOLLOW_UP`, без блипа) |
| окно продолжения: `RecorderEvent.DONE` | `FOLLOW_UP` | `PROCESSING`, вопрос продолжает ту же сессию (без кодового слова) |
| окно продолжения: `RecorderEvent.NO_SPEECH` | `FOLLOW_UP` | `IDLE` (тихо, «Окно продолжения истекло»), STT-активация снова активна |
| хит KWS / `listen` / `toggle_mute` / `reset_session` в окне | `FOLLOW_UP` | хит KWS игнорируется (слово вырежется из команды); `listen` → `_finish_recording("manual")`; `toggle_mute` → `MUTED`; `reset_session` → новая сессия и `IDLE` |
| `toggle_mute` | `IDLE`/`MUTED`/`FOLLOW_UP` | `MUTED` ⇄ `IDLE` |
| `reset_session` | `IDLE`/`MUTED`/`FOLLOW_UP` | новая сессия (лог) |
| `quit`, SIGINT/SIGTERM | любое | остановка цикла, `_shutdown` |

## Обработка команды (`_process_command`)

1. STT (`asyncio.to_thread`, под `_stt_lock`). Ошибка → голосом `errors.stt` → `IDLE`.
2. `clean_command_text` — удаление кодовых слов (fuzzy, алиасы; включая «Саша» в окне продолжения). Пусто → отбой с блипом.
3. Проверка отбоя по очищенному и исходному тексту (`wake_triggered=True`) → `_abort`.
4. Проверка команды новой сессии (`commands.new_session`) → `sessions.start_new("голосовая команда")`,
   голосом `errors.new_session` → `IDLE` (LLM не вызывается).
5. `echo_mode` → текст в лог `[echo] …` → `IDLE`.
6. `check_idle_timeout()` → при превышении новая сессия (лог); `add_user(cleaned)`;
   `build_messages(system_prompt)`.
7. `_run_llm_and_speak`: стрим LLM → `chunker.feed` → очередь текста → воркер синтеза (`normalize_for_tts` →
   `to_thread(tts.synthesize)` → `player.enqueue`). Первый сегмент → `SPEAKING`.
   LLM-ошибка → `rollback_last_user`, голосом шаблон по `kind`; TTS-ошибка первого сегмента → блип отбоя + лог;
   отмена → частичный текст в историю (`partial=True`) или откат сообщения пользователя; успех → `add_assistant`,
   лог латентности.

## Ключевые тайминги

- `t_speech_end` — момент завершения записи (кадр, на котором recorder вернул DONE).
- `t_stt_done` — после `transcribe`.
- `t_first_token` — первая дельта LLM.
- `t_first_audio` — первый сегмент, поставленный в плеер (переход в `SPEAKING`).
- `t_done` — плеер доиграл; лог: `Латентность: STT …, первый токен LLM …, TTS до первого звука …, ИТОГО до первого звука …, вся реплика …`.

## Отбой

`_abort(reason)` — единственная точка (D-003):

1. Если отбой инициирован извне текущей задачи — `task.cancel()` и ожидание её завершения (частичный
   ответ сохраняется/откатывается в `_run_llm_and_speak`).
2. Очистка `_recorder`, `_abort_check`; состояние `ABORTING`.
3. `player.stop()` — очистка очереди и немедленное закрытие аудиопотока (следующий звук, в т.ч. блип отбоя,
   пойдёт на новом потоке).
4. Блип отбоя (если `audio.beep.enabled`), ожидание его окончания, состояние `IDLE`.

Во время `PROCESSING`/`SPEAKING` цикл кадров продолжает работать: `_feed_abort_detection` копит окно
(`abort_check_window_ms` = 1 с = 13 кадров) после хита KWS (или после начала речи по VAD, если включён
`allow_bare_stop`), затем `_evaluate_abort_check` делает STT и fuzzy-матч по `commands.abort` + стоп-словам.
В режиме `wake.engine = "stt"` KWS нет, поэтому отбой ловится как `allow_bare_stop` (VAD → окно → STT →
`match_abort(wake_triggered=True)`) и в `PROCESSING`, и в `SPEAKING`.

## Hot-reload конфигурации

```
config.toml (mtime_ns, size) ──► ConfigWatcher (поток, опрос раз в N с)
        │ изменён
        ▼
   load_config() ── ошибка ──► лог «Конфигурация не перезагружена: …», старая остаётся
        │ ok
        ▼
Controller.apply_config(new):
   ConfigBox.set(new)            ← все компоненты читают get_cfg() на каждом использовании
   matcher.update(commands)
   wake.apply_thresholds(words)  ← пороги на лету
   sessions.update_config(session)
   logging.getLogger().setLevel(new.app.log_level)
   split_restart_changes(restart_required_changes(old, new))
      ├─ audio.input_device / audio.output_device → _schedule_audio_restart() (мягкий, FR-10.8)
      └─ остальные «холодные» → предупреждение со списком в лог
```

«Горячие» параметры: `wake.words[].threshold`, `commands.*`, `llm.*` (промпт, модель, лимиты, таймауты,
base_url, ключ — клиент пересоздаётся по отпечатку), `session.*`, `tts.model/speaker/speed/put_accent/put_yo/
min_chunk_chars/max_chunk_chars`, `vad.*` (читается при старте новой записи), `audio.output_volume`,
`audio.beep.*`, `errors.*`, `app.log_level`, `app.echo_mode`, `app.save_audio_debug`.
«Мягкие» (без перезапуска процесса, переоткрытием аудио): `audio.input_device`, `audio.output_device`.
«Холодные» (нужен перезапуск процесса): `wake.engine/model_dir/words[].model`, `stt.*`,
`tts.engine/sample_rate` (`tts.model` — горячий: `SileroTts` перезагружает веса сам, D-036), `hotkeys.*`, `ui.tray`, `web.*`, `app.log_file/log_max_bytes/
log_backup_count/config_reload/config_poll_interval_s`.

`Controller.restart_audio()`: если ассистент занят (`LISTENING`/`PROCESSING`/`SPEAKING`) — сначала `_abort`;
затем под `_audio_lock` останавливает старый `FrameSource`, создаёт новый через `frame_source_factory`
(в боевом режиме — `SoundDeviceSource(get_cfg)`), запускает и подменяет; `player.stop()` закрывает поток
вывода, чтобы следующий звук открылся на новом устройстве.

## Веб-панель (FR-10)

```
браузер (localhost:8765)
   │  GET /?token=… → cookie va_token (http-only) → index.html + app.js + style.css
   │  fetch /api/* (cookie) ─ 401 без токена
   ▼
Starlette-приложение WebUI (тот же asyncio-цикл, что и Controller; uvicorn без своих signal-хендлеров)
   ├─ GET  /api/state              состояние FSM, подписи, сессия (последние 30 сообщений), api_key, модели KWS
   ├─ GET  /api/config             конфиг (api_key всегда ""), статус ключа, статусы моделей, soft_audio_paths
   ├─ PUT  /api/config             частичный JSON → deep merge → pydantic → проверка устройств → запись + apply
   ├─ GET  /api/config/raw         текст config.toml (или dump текущего конфига)
   ├─ PUT  /api/config/raw         TOML-текст → parse_config_toml → запись как есть + apply
   ├─ GET  /api/devices            входы/выходы (audio.devices.list_devices)
   ├─ GET  /api/logs?tail=N        хвост лог-файла
   ├─ POST /api/actions            toggle_mute | abort | new_session | listen | restart_audio | restart_app
   ├─ POST /api/audio/mic-probe    пауза захвата → запись 4 с на устройстве → уровни + STT (кроме тишины) → resume
   ├─ POST /api/audio/output-test  тестовая фраза (TTS) или блип на выбранном устройстве (в обход плеера)
   ├─ POST /api/tts-test           синтез текущим голосом → player.enqueue
   └─ POST /api/llm-test           короткий стрим через LlmClient → ответ / вид ошибки
```

- **Аутентификация.** Токен — `secrets.token_urlsafe(24)` в `web.token_file` (постоянный между запусками).
  Проверяется cookie `va_token` (ставится при `GET /?token=…`, `HttpOnly; SameSite=Lax`), заголовок
  `X-VA-Token` или query-параметр `token`. Без токена: `/` → HTML-страница 401 с подсказкой, `/api/*` → JSON 401.
  Статика (`/static/app.js`, `/static/style.css`) секретов не содержит и отдаётся без токена.
- **Опрос состояния.** `app.js` раз в 800 мс дергает `/api/state` и перерисовывает главную, баннеры, мастер
  настройки и чат; SSE/WebSocket не используются (D-027). Вкладка «Логи» опрашивает `/api/logs` раз в 1.5 с.
  В ответе `/api/state`, кроме состояния и сессии: `api_key`, `wake_models_missing`, `wake_engine` (фактический
  движок с учётом авто-фолбэка), `wake_engine_configured`, `wake_stt_fallback`, `last_wake` (последняя попытка
  STT-активации: `text`, `matched`, `canonical`, `remainder`, `ok`, `error`, `at`), `follow_up_ms` (остаток окна
  продолжения в мс или `null`), `audio_devices`, `stt_device`, `last_turn` (мс: `stt_ms`, `first_token_ms`,
  `tts_first_audio_ms`, `first_audio_ms`, `total_ms`), `hotkeys`.
  `index.html` отдаётся с `Cache-Control: no-cache`, чтобы панель не залипала после обновления.
- **Фронтенд (v0.3.0, D-029).** Вкладки: Главная (статус-орб, кнопки «Сказать»/«Пауза»/«Отбой»/«Новый
  разговор», чипы латентности, мастер «Быстрая настройка», чат, шпаргалка), Звук, Голос, ИИ-модель, Команды,
  Настройки, Логи, Для продвинутых (TOML). Технические параметры свёрнуты в `<details>`; тема — светлая/тёмная
  по системе или вручную (localStorage); несохранённые изменения вкладки показываются точкой в меню и меткой
  на кнопке «Сохранить» (снапшот значений полей, подтверждение при уходе); вкладка отражается в адресе
  (`#sound`, `#llm`…), иконки — inline SVG-спрайт.
- **Сохранение настроек.** `PUT /api/config` (частичный патч) и `PUT /api/config/raw` (полный TOML) →
  валидация → проверка новых аудиоустройств через `resolve_device` (при ошибке 422, файл не меняется) →
  атомарная запись (`tmp` + `os.replace`) → `controller.apply_config(new)` → `watcher.sync_stamp()`
  (чтобы watcher не применил файл повторно). Ответ: конфиг, `restart_required` (холодные), `audio_reinit`,
  `changed`. Пустой `llm.api_key` в патче = «не менять»; в ответах ключ всегда `""`.
- **Перезапуск.** `POST /api/actions {restart_app}` → `on_restart` → `controller.request_stop()`; после
  остановки цикла и веб-сервера `run_app` делает `subprocess.Popen([sys.executable, "-m", "voice_assistant",
  *sys.argv[1:]])` и выходит. Токен тот же (файл), панель после переподключения продолжает работать.
- **Проба микрофона.** Проверяется занятость (`LISTENING/FOLLOW_UP/PROCESSING/SPEAKING` → 409) и `_probe_lock`;
  `controller.pause_capture()` → `probe_microphone(device, 4000)` → `resume_capture()` в `finally`;
  `compute_levels` даёт RMS по 100 мс (40 полосок в UI); если RMS < 0.001 — STT не вызывается (`silent: true`);
  иначе `controller.transcribe(audio)` → текст или `stt_error`.
- **Тест вывода.** `play_on_device` приводит звук к частоте устройства и играет через `sd.play(device=…)`
  в отдельном потоке — не трогает основной `AudioPlayer`. Если TTS недоступен — играется блип 880 Гц.
- **Занятость.** Действия/тесты, конфликтующие с текущим ответом, возвращают 409 с сообщением для тоста.
  `listen` запрещён в `PROCESSING`/`SPEAKING`/`MUTED` (409), в `IDLE` начинает запись, в `LISTENING` завершает её.
- **Порт занят.** Перед запуском `_port_is_busy()`; если занят — предупреждение в лог, ассистент работает без панели.

## Потоки и синхронизация

| Поток | Что делает |
|---|---|
| главный (asyncio loop) | `Controller.run`: кадры, FSM, LLM-стрим, вызовы `to_thread`; параллельно — задача `uvicorn.Server.serve()` (веб-панель) |
| PortAudio callback (InputStream) | копирует кадр → `loop.call_soon_threadsafe(queue.put_nowait)` (очередь ≤ 64 кадров, старейший выкидывается) |
| `ThreadPoolExecutor` (asyncio) | `stt.transcribe`, `tts.synthesize`, запись отладочного WAV |
| `audio-player` | читает очередь, ресемплит, пишет блоки в `OutputStream`; `stop()` зовёт `abort()`/`close()` из другого потока |
| `config-watcher` | опрос mtime конфига |
| `pynput` listener | глобальные хоткеи → `controller.post_ui_event` |
| `pystray` (Windows/Linux) | иконка трея, пункты меню → `controller.post_ui_event` |

`post_ui_event`/`request_stop` потокобезопасны (`loop.call_soon_threadsafe`). `_stt_lock` исключает
параллельные вызовы одной модели faster-whisper (команды, проверка отбоя, проба микрофона), `_audio_lock` —
переоткрытие захвата и паузу на пробу микрофона. `SessionManager` и `StateTracker` работают в основном цикле
(слушатель `StateTracker` для трея лишь обновляет иконку). Веб-панель обслуживается в том же цикле; блокирующие
операции (список устройств, чтение лога, TTS, запись WAV) уходят в `to_thread`, `probe_microphone` —
асинхронный (callback → `asyncio.Queue`).

## Сессии и персистенция

- Файл сессии: `sessions/<YYYYMMDD-HHMMSS>.jsonl` (при совпадении секунды — суффикс `-2`, `-3`).
- Записи: `{"ts":…,"session_id":…,"event":"session_start","reason":"startup|timeout|голосовая команда|горячая клавиша"}`
  и сообщения `{"role":"user|assistant","content":…,"partial":true?}`; событие `rollback_user`, `session_restored`.
- Контекст в LLM: `system` + последние сообщения (≤ `max_turns`, ≤ `max_chars`), окно начинается с `user`.
- Таймаут бездействия: `idle_timeout_min` от `last_activity`; проверяется перед новой командой.

## Обработка ошибок и деградация

| Ситуация | Поведение |
|---|---|
| нет API-ключа | предупреждение при старте; при первом запросе `LlmError("auth")` → голосом `errors.auth` |
| 401/403 | `errors.auth` |
| 429 (после ретраев SDK) | `errors.rate_limit` |
| сеть/таймаут | `errors.network` |
| прочие ошибки LLM | `errors.llm` |
| ошибка STT | `errors.stt` |
| ошибка TTS (первый сегмент) | блип отбоя + лог + текст в историю |
| нет моделей KWS / пакета | если `wake.engine = "openwakeword"` и нет ни одной модели — авто-фолбэк на активацию через STT (предупреждение в лог); иначе `NullWakeEngine`, ошибка в лог, приложение работает |
| нет Silero VAD / torch | energy VAD с предупреждением |
| нет sounddevice/PortAudio | ошибка при старте с подсказкой |
| нет pystray/pynput | предупреждение, headless-режим |
| битый/неизвестный ключ конфига | `ConfigError` с путём и причиной, код выхода 2; при hot-reload — старая конфигурация |
| порт веб-панели занят / веб-зависимости недоступны | предупреждение в лог, ассистент работает без панели |
| нет/неверный токен панели | 401 (HTML для `/`, JSON для `/api/*`) |

## Запуск и завершение

`run_app`: `load_config` → `setup_logging` (консоль + ротация файла) → `build_controller` → `ConfigWatcher` →
`WebUI` (если `web.enabled` и не `--no-web`) → `HotkeyManager` → `TrayIcon` (пункт «Открыть настройки» ведёт на
`launch_url()` с токеном) → обработчики SIGINT/SIGTERM (`controller.request_stop`). В `asyncio.run(_main())`
параллельно работают `controller.run()` и `uvicorn.Server.serve()` (с отключёнными собственными signal-хендлерами
uvicorn; браузер открывается после `server.started`). При остановке контроллера сервер получает `should_exit`,
дожидается завершения. После `asyncio.run`: watcher/hotkeys/tray останавливаются; если запрошен перезапуск из
панели — `subprocess.Popen` нового процесса и выход.
`_shutdown`: отмена текущей задачи и aux-задач, `player.stop()` + `player.close()`, `frame_source.stop()`
(закрытие InputStream), `wake.close()`, лог. Трей: «Выход» → `post_ui_event("quit")`.
