# Статус реализации

Версия 0.7.0. Легенда: ✅ реализовано и покрыто тестами/проверкой; 🟡 реализовано, но требует проверки на целевом
оборудовании (Windows + RTX 4070, живой микрофон); ⏳ отложено (см. [deferred.md](deferred.md));
❌ не сделано.

## Сводка

- 202 автотеста (`uv run pytest`, ~7 с), без звуковой карты, GPU и API-ключа (из них 24 — веб-API/панель).
- Реально (на macOS arm64) проверены: openWakeWord с настоящей моделью, Silero VAD (ONNX), faster-whisper
  (`tiny`, CPU), Silero TTS (`v5_6_ru` и `v4_ru`, `xenia`), сквозной прогон `run --wav` в echo-режиме, открытие микрофона
  и корректное завершение по SIGINT, OpenAI-совместимый стриминг против локального мок-сервера.
- Веб-панель проверена вживую на macOS: запуск встроенного сервера, токен/cookie/401, статика, реальный
  список устройств (`/api/devices`), сохранение и горячее применение конфига, ошибка валидации 422,
  пауза/возобновление через API, хвост логов, реальная проба микрофона, перезапуск приложения из панели.
- Веб-панель v0.3.0 (редизайн) проверена в headless Chromium (Playwright): скриншоты всех 8 вкладок в
  светлой и тёмной теме, мобильная раскладка 420px; интерактивные сценарии — кнопка «Сказать»
  (`Ожидание → Слушаю… → Готово → Ожидание` на живом сервере), индикатор несохранённых изменений и модалка
  подтверждения, сохранение настроек, проба микрофона из UI, проверка LLM с заведомо неверным ключом
  (реальный 401 DeepSeek показан в панели), ошибка TOML в тосте, hash-навигация; ошибок в консоли браузера нет.
- Не проверено (нужен целевой ПК): CUDA-путь faster-whisper и авто-подключение DLL nvidia-* на Windows,
  модели кодовых слов «Саша/Саня/Санек», задержки и RAM (NFR-1/2/6), живой микрофон+наушники, реальный
  DeepSeek API с валидным ключом, трей и хоткеи на Windows (включая `Ctrl+Alt+Space`), `start.bat`.
  Чек-лист — [m0-checklist.md](m0-checklist.md).

## Трассировка требований

### FR-1. Захват аудио и кодовое слово

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-1.1 | ✅ / 🟡 Windows | `audio/capture.py` (`SoundDeviceSource`: родная частота устройства → `FrameResampler` → кадры 16 кГц/80 мс), `core/controller.py` | smoke на macOS: `Микрофон открыт: устройство #3, 48000 Гц → 16000 Гц (ресемплинг)`; `tests/test_capture.py` (эмуляция Windows-устройства, отвергающего 16 кГц: открытие на 48 кГц, fallback на 44.1 кГц, понятная ошибка); реальный Windows — M0 |
| FR-1.2 | 🟡 | `wake/openwakeword_engine.py`, `config.py` (`wake.words`: «Саша»/`sasha.onnx` 0.5 primary, «Саня»/`sanya.onnx` 0.8 алиас «Сань», «Санек»/`sanek.onnx` 0.8; D-037) | движок проверен на реальной модели openWakeWord; модели «Саша/Саня/Санек» — M0; дефолты — `test_config.py::test_defaults_when_file_missing` |
| FR-1.3 | ✅ | `wake/openwakeword_engine.py` | ONNX локально; сеть не используется |
| FR-1.4 | ✅ | `Config.wake.words[].threshold`, `apply_thresholds` | `test_config`, hot-reload порогов |
| FR-1.5 | ✅ | `audio/devices.py` (`resolve_device`, `list_devices`) | CLI `list-devices`; выбор по имени/индексу |
| FR-1.6 | ✅ | `core/state.py` (`IDLE/LISTENING/FOLLOW_UP/PROCESSING/SPEAKING/ABORTING/MUTED`), лог переходов, трей (цвет `FOLLOW_UP`), UI «Можно ответить…» с обратным отсчётом | `test_controller` (последовательность состояний), `tests/test_follow_up.py` |
| FR-1.7 | ✅ | захват команды только в `LISTENING`; KWS-поток всегда | `test_controller` (во время `SPEAKING` команда не пишется) |
| FR-1.8 | ✅ | `_feed_abort_detection`, KWS во всех состояниях | `test_abort_during_speaking_by_stop_word` |
| FR-1.9 | ✅ | `audio/beep.py`, `_play_beep` | `test_wake_word_only_aborts_with_beep` (два разных блипа) |
| FR-1.10 | ✅ | `core/recorder.py` (преролл), наушники | `test_recorder.py::test_preroll_speech_is_ignored` |
| FR-1.12 | ✅ / 🟡 Windows | `core/stt_wake.py` (`SttWakeCapture`), `commands.wake_word_match` (согласный скелет только при ≥4 согласных, D-037), `Controller._evaluate_stt_wake` / `_process_recognized_text` / `last_wake`, `wake.factory` (`engine = "stt"` по умолчанию, авто-фолбэк `openwakeword` → `stt`, `aliases`; D-035), VAD-отбой в STT-режиме; UI: движок `stt` в «Командах», баннер фолбэка, чип диагностики, `no-cache` для `index.html` | `tests/test_stt_wake.py` (42 теста: «Саша/Саня/Санек/Санёк/Саш/Сань» → активация, «Саня, который час?» → сразу команда; «каша», «Маша», «Таня», «санки во дворе», «сани», «Расскажи про Сашу/Саню» → нет; длинные слова через скелет («Нейросаня»/«Ниросания» и др.); захват окна с пре-роллом, отброс шума, лимит; контроллер: фраза с командой → сразу LLM, только кодовое слово → запись → ответ, без кодового слова — игнор, отбой «стоп» во время ответа; фолбэк `openwakeword` без моделей → «Санёк, какая погода?» → `matched=Санек`; алиас «Санечка» → каноническое «Саша»; `last_wake`), `tests/test_wake_factory.py` (5 тестов: `missing_wake_models`, `effective_wake_engine`, фолбэк, INFO для stt, алиасы). Живой WAV-реплей (v0.6.0): Silero `say "Саша, какая погода?"` → Whisper tiny `«Саша какая погода?»` → `Кодовое слово (STT): «Саша»` → `Команда вместе с кодовым словом: «какая погода?»` → `[echo] какая погода?`, код 0. Реальный микрофон/GPU на Windows — M0 |

### FR-2. Запись команды

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-2.1 | ✅ | `core/recorder.py` | `test_recorder`, `test_controller` |
| FR-2.2 | ✅ | `CommandRecorder`, `vad.py` | `test_speech_then_silence_is_done_and_trimmed`; живой прогон VAD+STT |
| FR-2.3 | ✅ | `CommandRecorder` (`max_record_s`) | `test_max_duration_limit` |
| FR-2.4 | ✅ | `_handle_wake_hit` (повтор слова → `wake_repeat`), хоткей `abort` | `test_repeat_wake_word_finishes_recording_early` |
| FR-2.5 | ✅ | `app.save_audio_debug`, `_save_debug_audio` | код + WAV-писатель (`tests/test_textnorm` не затрагивает; `write_wav` используется в CLI) |
| FR-2.6 | ✅ | `commands.py`, `_process_command`, `_abort`; дефолты «Саша стоп/отбой/стой/тихо/хватит», «Саня стой/стоп», «Санек стоп/стой» (D-037) | `test_abort_phrase_without_wake_word_in_command_aborts`, `tests/test_commands.py` (20 тестов: normalize, fuzzy, чистка «Саша, какая погода?», «расскажи про Сашу» не вырезается, отбой/новая сессия) |
| FR-2.7 | ✅ | `_abort` из `LISTENING`/`PROCESSING`/`SPEAKING` | `test_abort_during_speaking_by_stop_word`, `test_hotkey_abort_during_processing_rolls_back_turn` |
| FR-2.8 | ✅ | `_abort` → блип отбоя (440 Гц/180 мс) | `test_wake_word_only_aborts_with_beep` |
| FR-2.9 | ✅ | `CommandRecorder` (`no_speech_timeout_ms`), `_finish_recording` | `test_no_speech_timeout`, `test_no_speech_returns_to_idle` |

### FR-3. STT

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-3.1 | ✅ | `stt.py` (`FasterWhisperStt`) | вживую: WAV → «Какая сегодня погода?» (tiny, CPU, ~0.9 с) |
| FR-3.2 | ✅ | `SttConfig` (валидатор `language == "ru"`) | `test_invalid_values_are_reported` |
| FR-3.3 | ✅ | `stt.model`, `stt.compute_type`, `stt.beam_size` | конфиг |
| FR-3.4 | ✅ | `SttError` → `errors.stt` | `test_stt_error_is_announced` |
| FR-3.5 | 🟡 | `_attempts()`: `auto → cuda/float16 → cpu/int8` | требует проверки на RTX 4070 (M0) |
| FR-3.6 | ✅ / 🟡 | `cpu_fallback`, порядок попыток | логика покрыта кодом; живая проверка CUDA→CPU — M0 |

### FR-4. LLM и сессия

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-4.1 | ✅ | `llm.py` (`AsyncOpenAI`, `base_url`) | `test_llm.py` (локальный OpenAI-совместимый сервер, SSE) |
| FR-4.2 | ✅ | `llm.api_key` / `llm.api_key_env`, `resolve_api_key` | `test_missing_api_key_reported_as_auth` |
| FR-4.3 | ✅ | `llm.model` | `test_stream_delivers_deltas…` (model в запросе) |
| FR-4.4 | ✅ | `DEFAULT_SYSTEM_PROMPT`, `config.example.toml` | — |
| FR-4.5 | ✅ | `sessions.py` | `test_history_and_context_building`, `test_happy_path_full_voice_cycle` |
| FR-4.6 | ✅ | `check_idle_timeout` + явные команды сброса | `test_idle_timeout_starts_new_session`, `test_session_idle_timeout_resets_context`, `test_voice_new_session_command` |
| FR-4.7 | ✅ | `session.idle_timeout_min` (20) | те же тесты |
| FR-4.8 | ✅ | `match_new_session`, хоткей `reset_session` | `test_voice_new_session_command` |
| FR-4.9 | ✅ | маппинг `LlmError`: `auth/rate_limit/network/other` + шаблоны | `test_llm.py` (401/429/500/сеть), `test_llm_auth_error_is_announced…` |
| FR-4.10 | ✅ | `LlmClient.stream` + `SentenceChunker` | `test_llm.py`, `test_chunker.py` |
| FR-4.11 | ✅ | `llm.max_tokens` | `test_llm.py` (проверка тела запроса) |
| FR-4.12 | ✅ | `JsonlSessionStore`, `restore_last_session` | `test_jsonl_persistence_and_restore` |
| FR-4.13 | ✅ | `SessionManager.select_context` | `test_context_trimming_by_turns`, `test_context_trimming_by_chars_keeps_leading_user` |
| FR-4.14 | ✅ | `ErrorMessagesConfig`, `config.example.toml` | `test_controller` (сообщения берутся из конфига) |
| FR-4.15 | ✅ | `SessionConfig.follow_up_s` (4.0 с, 0 — выкл., D-038), `Controller._start_follow_up` / `_finish_command_task` (`_follow_up_pending`), `State.FOLLOW_UP`, окно `CommandRecorder` с `no_speech_timeout_ms=follow_up_s*1000` и `preroll_discard_ms=0`, `follow_up_ms`, UI «Можно ответить…», поле в «Настройках» | `tests/test_follow_up.py` (14 тестов: окно после ответа, обратный отсчёт и таймаут, продолжение в той же сессии, поздний старт речи на 3.6 с, `follow_up_s=0`, нет окна после ошибки/новой сессии/echo/отбоя, «Сказать»/«Пауза»/«Сброс»/«Отбой» в окне, KWS-хит игнорируется, STT-режим + активация после таймаута), `test_web.py` (состояние `follow_up`, `follow_up_ms`, 409 на пробу/тест звука, действия `new_session`/`listen`/`toggle_mute`), `test_config.py` (дефолт 4.0, горячий параметр) |

### FR-5. TTS

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-5.1 | ✅ | `tts.py` (`SileroTts`, torch.hub `v5_6_ru` по умолчанию, `v4_ru` — выбор) | `tests/test_tts.py` (10 тестов: дефолт `v5_6_ru`, чистка `v5_6_ru.pt` без чужих моделей, откат `_apply` без `put_accent/put_yo`, горячая смена модели без перезапуска, восстановление битого чекпоинта); вживую: `voice-assistant say …` → `Silero TTS загружен: v5_6_ru`, 3.74 с звука 48 кГц за 3.05 с (CPU, с загрузкой весов); v4_ru — 2.90 с |
| FR-5.2 | ✅ | `tts.speaker`, `tts.model`; селекторы «Голос» и «Модель Silero» в панели «Голос» | конфиг; `test_put_config_tts_model_is_hot_change`; сверка id JS↔HTML |
| FR-5.3 | ✅ | `tts.speed` (`change_speed`) | ограничение по тону — D-012 |
| FR-5.4 | ✅ | `chunker.py` (`SentenceChunker`) | `test_chunker.py` (8 тестов) |
| FR-5.5 | ✅ | `player.stop()` из `_abort` | `test_player.py::test_stop_interrupts…`, `test_abort_during_speaking…` |
| FR-5.6 | ✅ | `_run_llm_and_speak` (`tts_failed`), `_speak_plain` | `test_tts_failure_does_not_hang` |
| FR-5.7 | ✅ | очередь «чанкер → синтез → плеер» | `test_happy_path` (два сегмента, `SPEAKING` на первом) |
| FR-5.8 | ✅ | `textnorm.py` (без замены «Нейросаня» → «Нейро Саня» — убрана в v0.6.0, D-037; знаки `? !` сохраняются) | `test_textnorm.py` (14 тестов) |

### FR-6. Воспроизведение и прерывание

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-6.1 | ✅ / 🟡 | `audio/player.py` (`AudioPlayer`) | `test_player.py` с фейковым потоком; реальный вывод — M0 |
| FR-6.2 | ✅ | `audio.output_device` | `resolve_device` |
| FR-6.3 | ✅ | `Controller` (запись только в `LISTENING`) | `test_controller` |
| FR-6.4 | ✅ | `finally` в `_process_command` → `IDLE` | `test_happy_path` |
| FR-6.5 | ✅ | KWS → окно → STT → `match_abort`; `allow_bare_stop` → VAD-триггер | `test_abort_during_speaking_by_stop_word`, `test_wake_word_without_stop_does_not_interrupt` |
| FR-6.6 | ✅ | `_abort` → `IDLE` | те же тесты |
| FR-6.7 | ✅ | `_abort` → блип отбоя | те же тесты |
| FR-6.8 | ✅ | `_evaluate_abort_check` (не совпало — продолжаем) | `test_wake_word_without_stop_does_not_interrupt` |

### FR-7. Конфигурация

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-7.1 | ✅ | `config.py`, `config.example.toml` | `test_unknown_key_is_reported` |
| FR-7.2 | ✅ | `ConfigWatcher`, `apply_config` | `test_config_watcher_reloads_and_reports_errors`, `test_restart_required_changes` |
| FR-7.3 | ✅ | pydantic-валидация, `ConfigError`, `check-config` | `test_invalid_values_are_reported`, CLI `check-config` |
| FR-7.4 | ✅ | дефолты у всех полей; отсутствие файла = defaults; авто-миграция старых дефолтов «Нейросаня» → «Саша/Саня/Санек» (`migrate_legacy_config` в `load_config`/`parse_config_toml`, D-037, идемпотентно, кастом не трогается) | `test_defaults_when_file_missing`, `test_legacy_neirosanya_config_is_migrated`, `test_custom_config_is_not_migrated` |
| FR-7.5 | ✅ | все секции конфига | `config.example.toml` |

### FR-8. Логирование и отладка

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-8.1 | ✅ | `logging` по всему приложению, лог латентности | smoke-прогоны, логи |
| FR-8.2 | ✅ | `app.log_level` + `RotatingFileHandler` | конфиг; hot-reload уровня |
| FR-8.3 | ✅ | `app.echo_mode`, `[echo] текст` | `test_echo_mode_skips_llm`; живой прогон `run --wav` |
| FR-8.4 | ✅ | JSONL-история | `test_jsonl_persistence_and_restore` |
| FR-8.5 | ✅ | логи `SessionManager`/`Controller` | `test_sessions`, `test_controller` |
| FR-8.6 | ✅ | логи «Кодовое слово: … (score …)», «ОТБОЙ: …» | `test_controller`, живой прогон |
| FR-8.7 | ✅ | `__main__.py` | CLI проверены вживую |

### FR-9. Жизненный цикл

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-9.1 | ✅ | headless по умолчанию, трей опционален | smoke `run` без `ui.tray` |
| FR-9.2 | ✅ | SIGINT/SIGTERM → `request_stop`, `_shutdown`; трей «Выход» | smoke: SIGINT → код 0, устройства закрыты |
| FR-9.3 | ⏳ Won't | — | [deferred.md](deferred.md) |
| FR-9.4 | ✅ / 🟡 | `ui/hotkeys.py`, `toggle_mute` | `test_mute_toggle_ignores_wake_word`; живая проверка хоткеев — Windows |
| FR-9.5 | ✅ / 🟡 | `reset_session` | обработчик + тесты контроллера; живая проверка — Windows |
| FR-9.6 | ✅ / 🟡 | `ui/tray.py` | цвета/подписи состояний, меню; на macOS отключено; живая проверка — Windows |
| FR-9.7 | ✅ | `MUTED` в `State`, `_toggle_mute` | `test_mute_toggle_ignores_wake_word` |

### FR-10. Веб-панель управления (v0.2.0)

| ID | Статус | Где | Чем подтверждено |
|---|---|---|---|
| FR-10.1 | ✅ | `app.run_app` (`web.enabled`, `--no-web`, uvicorn в общем цикле, автооткрытие браузера), `config.WebConfig` | smoke: сервер поднялся на 127.0.0.1:8799; `test_defaults_include_web_section` |
| FR-10.2 | ✅ | `web/server.py` (`_is_authorized`, `_index`, `_api`), `config.load_or_create_token` | `test_auth_token_cookie_and_header`, `test_token_file_created_and_reused`; smoke |
| FR-10.3 | ✅ | `web/static/index.html` (вкладка «Пульт»), `app.js` (`pollState`, `renderState`, `renderChat`) | `test_state_payload_reflects_session`, `test_actions_toggle_mute_and_restart`; сверка id JS↔HTML |
| FR-10.4 | ✅ / 🟡 | `_post_mic_probe`, `web/audio_probe.py` (`probe_microphone`, `compute_levels`), `Controller.pause_capture/resume_capture/transcribe` | `test_mic_probe_records_recognizes_and_resumes_capture`, `test_mic_probe_silence_does_not_call_stt`, `test_mic_probe_stt_error_is_reported`; реальная проба с микрофона macOS |
| FR-10.5 | ✅ / 🟡 | `_post_output_test`, `play_on_device`, `FakeTts`-фолбэк на блип | `test_output_test_uses_tts_and_falls_back_to_beep`; реальное воспроизведение на Windows — M0 |
| FR-10.6 | ✅ | `web/static/*` (вкладки «Микрофон и динамики», «Голос», «LLM», «Слова и команды», «Сессия и приложение», «Логи», «TOML»), `_put_config`, `_put_config_raw`, `_post_tts_test`, `_post_llm_test` | `test_put_config_*`, `test_raw_toml_roundtrip_preserves_text`, `test_tts_test_speaks_via_player`, `test_llm_test_reports_reply_and_errors` |
| FR-10.7 | ✅ | `_persist_and_apply`, `save_config_file`, `parse_config_toml`, `_validation_details`, `announceSave` в `app.js` | `test_put_config_hot_changes_applied_and_saved`, `test_put_config_validation_error_keeps_old_config`, `test_put_config_cold_change_requires_restart`, `test_put_config_invalid_device_rejected` |
| FR-10.8 | ✅ | `Controller.restart_audio`, `frame_source_factory` в `build_controller`, `SOFT_AUDIO_RESTART_PATHS` | `test_put_config_audio_device_reopens_capture`, `test_restart_changes_split_soft_audio_vs_hard`; smoke с реальными устройствами |
| FR-10.9 | ✅ | `_get_logs`, `read_log_tail`, вкладка «Логи» | `test_logs_endpoint_returns_tail`; smoke |
| FR-10.10 | ✅ | `_post_actions(restart_app)`, `run_app` (`subprocess.Popen`), оверлей и переподключение в `app.js` | smoke: перезапуск из API, новый процесс поднялся, токен сохранился |
| FR-10.11 | ✅ | `renderBanners` в `app.js`, поля `api_key`/`wake_models_missing`/`echo_mode`/`follow_up_ms` в `/api/state`; состояние `follow_up` в `STATE_META` (обратный отсчёт), кнопки/заголовок окна | `test_state_payload_reflects_session`, `test_state_and_actions_in_follow_up_window`, `test_follow_up_allows_listen_and_mute_actions` |
| FR-10.12 | ✅ | `_config_payload` (ключ → `""`), правило «пустой api_key = не менять» в `_put_config` | `test_api_key_is_masked_in_responses_and_kept_when_blank` |
| FR-10.13 | ✅ | `web/static/*` (без сборки, адаптивная вёрстка), раздача `/static/{app.js,style.css}` | `test_static_files_are_served`, Playwright: мобильная раскладка 420px; вёрстка в браузере Windows — M0 |
| FR-10.14 | ✅ | `config.HotkeysConfig.listen` (`<ctrl>+<alt>+<space>`), `ui/hotkeys.py` (`normalize_hotkey`), `Controller._on_ui_event("listen")` (в т.ч. досрочное завершение в `FOLLOW_UP`), `POST /api/actions {listen}` (разрешён в `IDLE/LISTENING/FOLLOW_UP`), кнопка `#btn-listen` в `app.js` | `test_action_listen_push_to_talk` (старт, досрочное завершение, полный цикл без кодового слова, 409 в занятых состояниях), `tests/test_follow_up.py::test_listen_action_in_follow_up_finishes_recording_early`, `test_web.py::test_follow_up_allows_listen_and_mute_actions`, `tests/test_hotkeys.py`; Playwright на живом сервере: «Сказать» → «Слушаю…» → «Готово» → «Ожидание» |
| FR-10.15 | ✅ | `buildOnboardingSteps`/`renderOnboarding` в `app.js`, HTML-карточка `#onboarding`, шпаргалка `#cheat-body` | Playwright: мастер с прогрессом, шаги-кнопки, «Скрыть»/«Показать»; сверка id JS↔HTML |
| FR-10.16 | ✅ | `style.css` (переменные тем, адаптив), `app.js` (`applyTheme`, `collectForm`/`updateDirty`, `confirmDialog`, `hashchange`, `renderHeroMeta`) | Playwright: тёмная тема, dirty-точка и модалка, hash-навигация (`#commands`, `#sound`), чипы латентности; 0 ошибок в консоли |
| FR-10.17 | ✅ / 🟡 | `start.bat`, `start.sh` | `start.sh` синтаксис/права; реальный запуск `start.bat` — M0 на Windows |

### NFR

| ID | Статус | Комментарий |
|---|---|---|
| NFR-1 | 🟡 | Инструментарий есть (лог латентности по этапам). Косвенно на macOS CPU: STT tiny ~0.9 с, TTS 4.5 с текста ~2.1 с. Замер на RTX 4070 + DeepSeek — M0 |
| NFR-2 | 🟡 | Замер на целевом ПК — M0; тяжёлые модели (`large-v3-turbo` ~1.6 ГБ GPU/CPU-веса) — см. чек-лист |
| NFR-3 | ✅ | `SoundDeviceSource.stop()` закрывает InputStream при выходе |
| NFR-4 | 🟡 | Windows — целевая (код платформенно-нейтральный); macOS — разработка/проверка; Linux не проверялся |
| NFR-5 | ✅ | Наружу уходит только текст в `llm.base_url` |
| NFR-6 | 🟡 | Код auto cuda→cpu готов; проверка CUDA на RTX 4070 — M0 |

## Что именно проверено вживую (macOS, arm64, Python 3.12)

| Проверка | Результат |
|---|---|
| `uv run pytest` | 109 passed (~3.6 с) |
| Веб-панель: `run` с `[web] enabled=true` → `urllib` с токеном | `/api/state` без токена 401 → `/?token=…` 200 + cookie → API 200; статика 200; реальные 5 входов/6 выходов в `/api/devices`; PUT конфига сохранил файл и применил на лету; невалидный `max_tokens=5` → 422 с путём поля; mute/unmute через `/api/actions`; `/api/logs` отдал хвост; SIGINT → код 0 |
| Веб-панель: реальная проба микрофона (2.5 с) + STT tiny | 200, 24 уровня по 100 мс, распознавание вызвано; после пробы состояние `idle`, захват возобновлён |
| Веб-панель: перезапуск из UI (`restart_app`) | старый процесс завершился с кодом 0, новый поднялся за ~1.5 с, `/api/state` 200 с тем же токеном |
| `app.js` / `index.html` | синтаксис JS проверен JavaScriptCore (`new Function`), все id из JS присутствуют в HTML, вкладки и SVG-иконки совпадают |
| UI v0.3.0 в headless Chromium (Playwright) | 8 вкладок + светлая/тёмная тема + мобильная раскладка 420px — скриншоты просмотрены; ошибок в консоли нет |
| STT-активация (v0.4.0) | `tests/test_stt_wake.py` (см. FR-1.12); живой прогон `run --wav` с фразой «Нейросаня, какая погода?» (macOS `say` → WAV): в логе `STT-активация: услышал «Ниросания, какая погода?»` → `Кодовое слово (STT): «Нейросаня»` → `Команда вместе с кодовым словом: «какая погода?»` → `[echo] какая погода?`; JS-синтаксис и id сверены |
| Активация «из коробки» (v0.4.1) | `tests/test_wake_factory.py` (5 тестов) + `test_stt_wake.py::test_openwakeword_without_models_falls_back_to_stt`, `test_stt_wake_alias_maps_to_canonical_phrase` + `test_web.py::test_state_reports_stt_fallback_when_wake_models_missing`; живой `run --wav` с конфигом как у пользователя (`engine = "openwakeword"`, моделей нет, `stt.model = tiny`, CPU): `Модели кодовых слов не найдены … включаю активацию через распознавание речи (STT)` → `STT-активация: услышал «Ниросаня, какая погода?»` → `Кодовое слово (STT): «Нейросаня»` → `[echo] какая погода?`, код 0; `initial_prompt = "Нейросаня."` на tiny: «Ниросания» → «Ниросаня», фраза без кодового слова распознана без искажений |
| Голос Silero v5_6_ru (v0.5.0) | `tests/test_tts.py` (+4: дефолт `v5_6_ru`, `v5_6_ru.pt` + `*.partial` не трогают `v4_ru.pt`, откат `_apply` без флагов, переключение `v4_ru` → `v5_6_ru` на лету), `test_config.py` (дефолт модели и `tts.model` в горячих), `test_web.py::test_put_config_tts_model_is_hot_change`; живой `voice-assistant say "Привет! Я Нейросаня. Как у тебя дела?"` (macOS, CPU): `Silero TTS загружен: v5_6_ru`, 3.74 с звука 48 кГц (v4_ru — 2.90 с); после загрузки синтез 0.03–0.4 с; кэш `.../src/silero/model/v5_6_ru.pt`; JS-синтаксис и id сверены |
| Окно продолжения после ответа (v0.7.0) | `tests/test_follow_up.py` (14 тестов: окно открывается после ответа, подпись «жду продолжения», `follow_up_ms`, таймаут 4 с → `IDLE`, второй вопрос без кодового слова в той же сессии → окно снова, старт речи на 3.6 с не обрезается, `follow_up_s=0` — выкл., нет окна после ошибки/новой сессии/echo/отбоя, «Сказать»/«Пауза»/«Сброс»/«Отбой» в окне, KWS-хит в окне игнорируется, STT-режим: окно → таймаут → снова активация по «Саша»); `tests/test_web.py` (+2: `/api/state` `follow_up_ms`/`busy`/подпись, 409 на пробу/тест звука, действия `new_session`/`listen`/`toggle_mute`); `tests/test_config.py` (дефолт 4.0, горячий параметр); `fakes.make_cfg` по умолчанию `follow_up_s=0`; JS-синтаксис и id сверены | Живой прогон (macOS, CPU): реальные Silero TTS `v5_6_ru` и faster-whisper `tiny` + локальный мок-LLM, без микрофона: «Саша, какая погода?» → ответ озвучен → состояние `FOLLOW_UP` → «А завтра!» (Whisper tiny) без кодового слова → второй ответ в той же сессии (`А завтра!` в истории) |
| Ассистент «Саша» и слова «Саша/Саня/Санек» (v0.6.0) | `tests/test_stt_wake.py` (42 теста: короткие имена, алиас «Сань», «Санёк»→«Санек», «Саш»→«Саша», ложные «санки/каша/Маша/Таня» не срабатывают, длинные слова через скелет), `tests/test_commands.py` (20 тестов: «Саша стоп», «Саня стой», чистка команд), `tests/test_config.py` (дефолты, миграция `LEGACY_TOML`, кастом не трогается, идемпотентность), `test_wake_factory.py`, `test_web.py` (HTML без «Нейросаня», `wake_models_missing` = sasha/sanya/sanek, тестовая фраза TTS «Привет! Я Саша»); живой `run --wav` (echo, stt tiny CPU): Silero `say "Саша, какая погода?"` → `STT-активация: услышал «Саша какая погода?»` → `Кодовое слово (STT): «Саша»` → `[echo] какая погода?`, код 0; `check-config` на старом конфиге: `Старые настройки ассистента «Нейросаня» обновлены на «Саша» (wake.words, commands.abort, stt.initial_prompt, llm.system_prompt)` → `слова: Саша (0.5), Саня (0.8), Санек (0.8)`; JS-синтаксис и id сверены |
| Восстановление Silero TTS (v0.3.4) | `tests/test_tts.py` (6 тестов: маркеры «PytorchStreamReader … central directory», кандидаты на удаление — целевой `v4_ru.pt` + `*.partial`, чужая `v3_ru.pt` не тронута; повторная загрузка после удаления; `TtsError` с путём при неудачном повторе; нет повтора на HTTP 503); живой smoke на macOS: `voice-assistant say …` → 1.29 с звука за 3.45 с |
| Родная частота аудиоустройств (v0.3.3) | `tests/test_capture.py` (6 тестов: SoundDeviceSource на 48 кГц при запрете 16 кГц → кадры `(1280,)`; fallback 96→48→44.1 кГц; ошибка «ни на одной частоте»; `FrameResampler` 48k→16k и passthrough/flush; `probe_microphone` открывает 48 кГц → возвращает 16 кГц), `test_player.py::test_output_resamples_to_stream_native_rate` (поток 44.1 кГц); живой smoke на macOS: лог `48000 Гц → 16000 Гц (ресемплинг)`, `/api/audio/mic-probe` 200 (15 уровней за 1.5 с), `audio_error: None` |
| Устойчивость и хоткеи (v0.3.2) | `test_microphone_start_failure_keeps_controller_alive` (микрофон не открылся → приложение живо, `audio_error` выставлен, UI-события работают), `test_restart_audio_failure_sets_audio_error`, `tests/test_hotkeys.py` (`normalize_hotkey`: `space` → `<space>`), `audio_error` в `/api/state`; JS-синтаксис и id сверены |
| Windows-план установки (v0.3.1) | `uv sync --extra all --extra dev --python-platform x86_64-pc-windows-msvc --dry-run` → exit 0, в плане `nvidia-cublas-cu12 12.9.2.10`, `nvidia-cuda-nvrtc-cu12 12.9.86`, `nvidia-cudnn-cu12 9.29.0.40` (все с `win_amd64`-колёсами); до фикса та же команда падала на `nvidia-cublas-cu12==12.9.3.13` |
| UI v0.3.0: интерактив на живом сервере | «Сказать» → «Слушаю…» → «Готово» → «Ожидание»; изменение ползунка → точка у вкладки и метка на «Сохранить» → модалка при уходе → отмена → сохранение → метка снята; проба микрофона из UI (реальный 0% → «Тишина…»); «Проверить подключение» с фейковым ключом → 401 DeepSeek в результате; ошибка TOML → тост; `#commands`/`#sound` — открытие нужной вкладки |
| `tests/test_web.py::test_action_listen_push_to_talk` | push-to-talk без кодового слова: старт, досрочное завершение, полный цикл «привет» → «Привет!», 409 в `PROCESSING`/`MUTED` |
| `voice-assistant list-devices` | список из 8 устройств, вывод в человекочитаемом виде |
| `voice-assistant --config config.example.toml check-config` | OK, предупреждение об отсутствии моделей KWS и API-ключа |
| `voice-assistant transcribe ru.wav` (stt.model=tiny, CPU) | Silero VAD выделил 1.44 с речи, STT: «Какая сегодня погода?», ~0.9 с после загрузки модели |
| `voice-assistant say "…" --out …` (Silero `v4_ru`, `xenia`) | 4.5 с звука за ~2.1 с, RMS 0.11, 48 кГц |
| `OpenWakeWordEngine` на модели `alexa_v0.1.onnx` + синтезированное «Alexa» | 12 хитов подряд (score 0.87…0.9999), на тишине — 0; кулдаун 1.2 с гасит серию |
| `run --wav replay.wav` (echo-режим): «Алекса» + пауза + «Какая сегодня погода?» | KWS 0.79 → запись 1.52 с → STT → `[echo] Какая сегодня погода?` → `IDLE` |
| `run` с реальным микрофоном (без KWS), затем SIGINT | микрофон открыт (устройство #3), корректная остановка, код 0 |
| `transcribe` с отсутствующим faster-whisper / `say` без torch | понятные сообщения об ошибке, без трейсбеков |
| `tests/test_llm.py` против локального мок-сервера | SSE-стриминг, 401→auth, 429→rate_limit, 500→other, сеть→network |

## Запуск

```bash
uv sync --extra all --extra dev     # всё, включая тяжёлые движки
uv run pytest                        # 202 теста
uv run voice-assistant -c config.toml check-config
uv run voice-assistant -c config.toml run
```
