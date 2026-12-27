"""Тесты веб-API и панели: аутентификация, конфиг (hot/холодные/валидация), действия, проба микрофона и т.п."""

from __future__ import annotations

import numpy as np
import httpx

from fakes import CMD_FRAMES, SILENCE, SPEECH, FakeClock, Harness, ScriptedSource, make_cfg

from voice_assistant.audio.devices import AudioDeviceError
from voice_assistant.config import load_config
from voice_assistant.core.state import State
from voice_assistant.llm import LlmError
from voice_assistant.tts import TtsError
from voice_assistant.web.server import WebUI

FAKE_DEVICES = [
    {"index": 0, "name": "Микрофон веб-камеры", "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 48000.0},
    {"index": 1, "name": "Наушники", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
    {"index": 2, "name": "Виртуальный кабель", "max_input_channels": 2, "max_output_channels": 2, "default_samplerate": 44100.0},
]


def fake_resolve(spec: str, kind: str):
    allowed = {"input": {"default", "fake-mic", "0"}, "output": {"default", "fake-out", "1"}}
    if spec in allowed.get(kind, set()):
        return None if spec == "default" else 1
    raise AudioDeviceError(f"Аудиоустройство {spec!r} ({kind}) не найдено")


def make_client(ui: WebUI, token: str | None = None) -> httpx.AsyncClient:
    headers = {"X-VA-Token": token or ui.token}
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=ui.app), base_url="http://testserver", headers=headers
    )


def make_ui(controller, tmp_path, **kwargs) -> WebUI:
    kwargs.setdefault("token", "secret")
    kwargs.setdefault("resolve_device_func", fake_resolve)
    kwargs.setdefault("list_devices_func", lambda: FAKE_DEVICES)
    return WebUI(controller, tmp_path / "config.toml", **kwargs)


def web_cfg(tmp_path, **sections):
    return make_cfg(web={"token_file": str(tmp_path / "token.txt")}, **sections)


# ---------- аутентификация ----------


async def test_auth_token_cookie_and_header(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = WebUI(h.controller, tmp_path / "config.toml", token="secret")
    async with h:
        transport = httpx.ASGITransport(app=ui.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.get("/api/state")).status_code == 401
            assert (await client.get("/")).status_code == 401
            assert (await client.get("/?token=wrong")).status_code == 401
            r = await client.get("/?token=secret")
            assert r.status_code == 200
            assert "Саша" in r.text
            assert "Нейросаня" not in r.text
            assert r.headers.get("cache-control") == "no-cache"
            # cookie установлена → API доступен без заголовка
            assert (await client.get("/api/state")).status_code == 200
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", headers={"X-VA-Token": "wrong"}
        ) as client:
            assert (await client.get("/api/state")).status_code == 401
        async with make_client(ui) as client:
            assert (await client.get("/api/state")).status_code == 200


async def test_static_files_are_served(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        js = await client.get("/static/app.js")
        css = await client.get("/static/style.css")
        assert js.status_code == 200 and "javascript" in js.headers["content-type"]
        assert css.status_code == 200 and "text/css" in css.headers["content-type"]
        assert (await client.get("/static/../config.py")).status_code == 404


# ---------- состояние ----------


async def test_state_payload_reflects_session(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path), stt_script=["Какая погода?"], llm_script=["Солнечно."])
    ui = make_ui(h.controller, tmp_path)
    async with h:
        h.push(*CMD_FRAMES)
        await h.wait_for(lambda: len(h.sessions.current.messages) == 2, msg="answer")
        async with make_client(ui) as client:
            r = await client.get("/api/state")
            assert r.status_code == 200
            data = r.json()
            assert data["state"] == "idle"
            assert data["state_label"] == "ожидание"
            assert data["busy"] is False
            assert [(m["role"], m["content"]) for m in data["session"]["messages"]] == [
                ("user", "Какая погода?"),
                ("assistant", "Солнечно."),
            ]
            assert data["api_key"] == {"set": False, "source": "none", "env_var": "DEEPSEEK_API_KEY"}
            assert set(data["wake_models_missing"]) == {"sasha.onnx", "sanya.onnx", "sanek.onnx"}
            assert data["config_path"].endswith("config.toml")
            # данные для дружелюбного UI: устройство STT, тайминги ответа, горячие клавиши
            assert data["wake_engine"] == "none"
            assert data["wake_engine_configured"] == "none"
            assert data["wake_stt_fallback"] is False
            assert data["audio_devices"] == {"input": "default", "output": "default"}
            assert data["stt_device"] is None
            assert data["audio_error"] is None
            assert data["last_wake"] is None
            assert data["follow_up_ms"] is None
            assert data["hotkeys"]["listen"] == "<ctrl>+<alt>+<space>"
            assert data["hotkeys"]["enabled"] is False
            assert data["last_turn"] is not None
            assert set(data["last_turn"]) == {"stt_ms", "first_token_ms", "tts_first_audio_ms", "first_audio_ms", "total_ms"}
            assert all(v is None or isinstance(v, int) for v in data["last_turn"].values())


async def test_state_reports_stt_fallback_when_wake_models_missing(tmp_path):
    # движок openwakeword, но моделей нет → фактически работает stt (чтобы голосовая активация работала сразу)
    h = Harness(cfg=web_cfg(tmp_path, wake={"engine": "openwakeword"}))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        data = (await client.get("/api/state")).json()
        assert data["wake_engine"] == "stt"
        assert data["wake_engine_configured"] == "openwakeword"
        assert data["wake_stt_fallback"] is True
        assert set(data["wake_models_missing"]) == {"sasha.onnx", "sanya.onnx", "sanek.onnx"}


async def test_devices_endpoint_groups_inputs_and_outputs(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        data = (await client.get("/api/devices")).json()
        assert data["ok"] is True
        assert [d["name"] for d in data["input"]] == ["Микрофон веб-камеры", "Виртуальный кабель"]
        assert [d["name"] for d in data["output"]] == ["Наушники", "Виртуальный кабель"]
        assert data["current_input"] == "default" and data["current_output"] == "default"


async def test_logs_endpoint_returns_tail(tmp_path):
    log_file = tmp_path / "assistant.log"
    log_file.write_text("\n".join(f"строка {i}" for i in range(10)) + "\n", encoding="utf-8")
    cfg = web_cfg(tmp_path, app={"log_file": str(log_file)})
    h = Harness(cfg=cfg)
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        data = (await client.get("/api/logs?tail=3")).json()
        assert data["ok"] is True
        assert data["lines"] == ["строка 7", "строка 8", "строка 9"]
        assert data["log_file"] == str(log_file)


# ---------- конфигурация ----------


async def test_state_and_actions_in_follow_up_window(tmp_path):
    h = Harness(
        cfg=web_cfg(tmp_path, session={"follow_up_s": 4.0}),
        stt_script=["Какая погода?"],
        llm_script=["Солнечно."],
    )
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 2,
            msg="follow-up window",
        )
        data = (await client.get("/api/state")).json()
        assert data["state"] == "follow_up"
        assert data["state_label"] == "жду продолжения"
        assert data["busy"] is True
        assert data["follow_up_ms"] is not None and 0 < data["follow_up_ms"] <= 4000
        # во время окна проба микрофона и тест звука заняты
        r = await client.post("/api/audio/mic-probe", json={"device": "fake-mic", "duration_ms": 500})
        assert r.status_code == 409
        r = await client.post("/api/tts-test", json={})
        assert r.status_code == 409
        # «Новый разговор» в окне разрешён: окно отменяется, сессия сбрасывается, возврат в ожидание
        r = await client.post("/api/actions", json={"action": "new_session"})
        assert r.status_code == 200
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="reset from follow-up")
        assert h.sessions.current.messages == []
        assert (await client.get("/api/state")).json()["follow_up_ms"] is None


async def test_follow_up_allows_listen_and_mute_actions(tmp_path):
    h = Harness(
        cfg=web_cfg(tmp_path, session={"follow_up_s": 4.0}),
        stt_script=["Какая погода?", "Какая погода?"],
        llm_script=["Солнечно."],
    )
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        h.push(*CMD_FRAMES)
        await h.wait_for(
            lambda: h.controller.state == State.FOLLOW_UP and len(h.sessions.current.messages) == 2,
            msg="follow-up window",
        )
        # «Сказать» в окне разрешено: без речи завершает запись досрочно и возвращает в ожидание
        r = await client.post("/api/actions", json={"action": "listen"})
        assert r.status_code == 200
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="listen closes follow-up")
        # пауза из окна продолжения: окно отменяется, состояние «пауза»
        h.controller.post_ui_event("listen")
        await h.wait_for(lambda: h.controller.state == State.LISTENING, msg="listening")
        h.controller.post_ui_event("listen")
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="idle after manual")
        # новое окно продолжения после ответа
        h.push(*CMD_FRAMES)
        await h.wait_for(lambda: h.controller.state == State.FOLLOW_UP, msg="follow-up again")
        r = await client.post("/api/actions", json={"action": "toggle_mute"})
        assert r.status_code == 200
        await h.wait_for(lambda: h.controller.state == State.MUTED, msg="muted from follow-up")


async def test_put_config_hot_changes_applied_and_saved(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    cfg_path = tmp_path / "config.toml"
    async with h, make_client(ui) as client:
        r = await client.put(
            "/api/config",
            json={"commands": {"fuzzy_threshold": 0.7}, "llm": {"max_tokens": 222, "temperature": 0.3}},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert data["restart_required"] == []
        assert data["audio_reinit"] is False
        assert h.controller.cfg.commands.fuzzy_threshold == 0.7
        assert h.controller.cfg.llm.max_tokens == 222
        assert h.controller.cfg.llm.temperature == 0.3
        assert h.controller._matcher._cfg.fuzzy_threshold == 0.7  # noqa: SLF001 - проверяем, что матчер обновлён
        saved = load_config(cfg_path)
        assert saved.commands.fuzzy_threshold == 0.7
        assert saved.llm.max_tokens == 222
        assert cfg_path.read_text(encoding="utf-8").startswith("#")


async def test_put_config_tts_model_is_hot_change(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        r = await client.put("/api/config", json={"tts": {"model": "v4_ru", "speaker": "aidar"}})
        assert r.status_code == 200
        data = r.json()
        assert data["restart_required"] == []
        assert h.controller.cfg.tts.model == "v4_ru"
        assert h.controller.cfg.tts.speaker == "aidar"
        assert load_config(tmp_path / "config.toml").tts.model == "v4_ru"


async def test_put_config_validation_error_keeps_old_config(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    cfg_path = tmp_path / "config.toml"
    async with h, make_client(ui) as client:
        r = await client.put("/api/config", json={"llm": {"max_tokens": 5}})
        assert r.status_code == 422
        data = r.json()
        assert data["error"] == "validation"
        assert any("llm.max_tokens" in d for d in data["details"])

        r = await client.put("/api/config", json={"llm": {"unknown_key": 1}})
        assert r.status_code == 422
        assert any("llm.unknown_key" in d for d in r.json()["details"])

        assert h.controller.cfg.llm.max_tokens == 400
        assert not cfg_path.exists()


async def test_put_config_cold_change_requires_restart(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        r = await client.put("/api/config", json={"stt": {"model": "medium"}})
        assert r.status_code == 200
        data = r.json()
        assert data["restart_required"] == ["stt"]
        assert data["audio_reinit"] is False
        assert h.controller.cfg.stt.model == "medium"
        assert load_config(tmp_path / "config.toml").stt.model == "medium"


async def test_put_config_audio_device_reopens_capture(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path), source_factory=lambda: ScriptedSource(FakeClock()))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        r = await client.put("/api/config", json={"audio": {"input_device": "fake-mic"}})
        assert r.status_code == 200
        data = r.json()
        assert data["restart_required"] == []
        assert data["audio_reinit"] is True
        assert "audio.input_device" in data["changed"]
        assert data["config"]["audio"]["input_device"] == "fake-mic"
        # контроллер переоткрыл захват на новом источнике
        await h.wait_for(lambda: len(h.created_sources) == 2 and h.created_sources[1].started, msg="audio restart")
        assert h.created_sources[0].stopped is True
        # состояние остаётся рабочим: новые кадры с нового источника обрабатываются
        h.created_sources[1].push(0.95)
        h.created_sources[1].push(0.3)
        h.created_sources[1].push(0.3)
        h.created_sources[1].push(0.3)
        h.created_sources[1].push(0.3)
        h.created_sources[1].push(0.3)
        h.created_sources[1].push(0.0)
        h.created_sources[1].push(0.0)
        h.created_sources[1].push(0.0)
        await h.wait_for(lambda: State.LISTENING in h.states_log, msg="new source works")


async def test_put_config_invalid_device_rejected(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        r = await client.put("/api/config", json={"audio": {"input_device": "no-such-device"}})
        assert r.status_code == 422
        assert r.json()["error"] == "device"
        assert h.controller.cfg.audio.input_device == "default"
        assert not (tmp_path / "config.toml").exists()


async def test_api_key_is_masked_in_responses_and_kept_when_blank(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        r = await client.put("/api/config", json={"llm": {"api_key": "sk-secret-123", "model": "deepseek-chat"}})
        assert r.status_code == 200
        assert r.json()["config"]["llm"]["api_key"] == ""
        assert r.json()["api_key"] == {"set": True, "source": "config", "env_var": "DEEPSEEK_API_KEY"}

        cfg_resp = (await client.get("/api/config")).json()
        assert cfg_resp["config"]["llm"]["api_key"] == ""
        assert cfg_resp["api_key"]["set"] is True
        state = (await client.get("/api/state")).json()
        assert state["api_key"]["set"] is True
        assert load_config(tmp_path / "config.toml").llm.api_key == "sk-secret-123"

        # пустой api_key = «не менять»
        r = await client.put("/api/config", json={"llm": {"api_key": "", "max_tokens": 300}})
        assert r.status_code == 200
        saved = load_config(tmp_path / "config.toml")
        assert saved.llm.api_key == "sk-secret-123"
        assert saved.llm.max_tokens == 300


async def test_raw_toml_roundtrip_preserves_text(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    cfg_path = tmp_path / "config.toml"
    async with h, make_client(ui) as client:
        raw = (await client.get("/api/config/raw")).json()
        assert raw["ok"] is True
        text = raw["text"]
        assert "max_tokens = 400" in text
        new_text = text.replace("max_tokens = 400", "max_tokens = 321") + "\n# мой комментарий\n"
        r = await client.put("/api/config/raw", json={"text": new_text})
        assert r.status_code == 200
        assert r.json()["restart_required"] == []
        assert h.controller.cfg.llm.max_tokens == 321
        assert cfg_path.read_text(encoding="utf-8") == new_text

        bad = await client.put("/api/config/raw", json={"text": "[llm]\nunknown_key = 1\n"})
        assert bad.status_code == 422
        assert bad.json()["error"] == "validation"
        assert cfg_path.read_text(encoding="utf-8") == new_text
        assert h.controller.cfg.llm.max_tokens == 321


# ---------- действия ----------


async def test_actions_toggle_mute_and_restart(tmp_path):
    restarted = {"flag": False}
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path, on_restart=lambda: restarted.__setitem__("flag", True))
    async with h, make_client(ui) as client:
        r = await client.post("/api/actions", json={"action": "toggle_mute"})
        assert r.status_code == 200
        await h.wait_for(lambda: h.controller.state == State.MUTED, msg="muted")
        r = await client.post("/api/actions", json={"action": "toggle_mute"})
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="unmuted")

        r = await client.post("/api/actions", json={"action": "restart_app"})
        assert r.status_code == 200 and r.json()["restarting"] is True
        assert restarted["flag"] is True

        r = await client.post("/api/actions", json={"action": "bogus"})
        assert r.status_code == 400


async def test_action_listen_push_to_talk(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path), stt_script=["привет"], llm_script=["Привет!"])
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        # старт записи без кодового слова
        r = await client.post("/api/actions", json={"action": "listen"})
        assert r.status_code == 200
        await h.wait_for(lambda: h.controller.state == State.LISTENING, msg="listening via button")
        # повторное нажатие завершает запись досрочно; речи не было → возврат в ожидание
        r = await client.post("/api/actions", json={"action": "listen"})
        assert r.status_code == 200
        await h.wait_for(lambda: h.controller.state == State.IDLE, msg="stopped")

        # полный цикл: «Сказать» → речь → ответ (кодовое слово не требуется)
        r = await client.post("/api/actions", json={"action": "listen"})
        assert r.status_code == 200
        await h.wait_for(lambda: h.controller.state == State.LISTENING, msg="listening again")
        h.push(SPEECH, SPEECH, SPEECH, SPEECH, SPEECH, SILENCE, SILENCE, SILENCE, SILENCE)
        await h.wait_for(
            lambda: h.controller.state == State.IDLE and len(h.sessions.current.messages) == 2,
            msg="answered via button",
        )
        assert h.sessions.current.messages[0].content == "привет"
        assert h.sessions.current.messages[1].content == "Привет!"

        # во время обработки/ответа кнопка недоступна
        h.controller.states.set(State.PROCESSING)
        r = await client.post("/api/actions", json={"action": "listen"})
        assert r.status_code == 409
        h.controller.states.set(State.MUTED)
        r = await client.post("/api/actions", json={"action": "listen"})
        assert r.status_code == 409 and r.json()["error"] == "muted"
        h.controller.states.set(State.IDLE)


# ---------- звук ----------


async def test_mic_probe_records_recognizes_and_resumes_capture(tmp_path):
    audio = np.concatenate([np.zeros(1600, dtype=np.float32), np.full(3200, 0.3, dtype=np.float32)])
    probed: list[tuple[str, int]] = []

    async def fake_probe(device: str, duration_ms: int) -> np.ndarray:
        probed.append((device, duration_ms))
        return audio

    h = Harness(cfg=web_cfg(tmp_path), stt_script=["привет, проверка"])
    ui = make_ui(h.controller, tmp_path, probe_func=fake_probe)
    async with h, make_client(ui) as client:
        r = await client.post("/api/audio/mic-probe", json={"device": "fake-mic", "duration_ms": 1000})
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert data["text"] == "привет, проверка"
        assert data["stt_error"] is None
        assert len(data["levels"]) > 0 and max(data["levels"]) > 0
        assert data["duration_s"] == 0.3
        assert probed == [("fake-mic", 1000)]
        assert h.stt.calls[-1].size == audio.size
        # захват ставился на паузу и вернулся
        assert h.source.stop_calls >= 1
        assert h.source.start_calls >= 2

        # устройство не найдено → 422, захват не трогали
        r = await client.post("/api/audio/mic-probe", json={"device": "nope"})
        assert r.status_code == 422
        assert r.json()["error"] == "device"

        # ассистент занят → 409
        h.controller.states.set(State.PROCESSING)
        r = await client.post("/api/audio/mic-probe", json={"device": "fake-mic"})
        assert r.status_code == 409
        h.controller.states.set(State.IDLE)


async def test_mic_probe_stt_error_is_reported(tmp_path):
    async def fake_probe(device: str, duration_ms: int) -> np.ndarray:
        return np.full(3200, 0.2, dtype=np.float32)

    h = Harness(cfg=web_cfg(tmp_path), stt_fail=__import__("voice_assistant.stt", fromlist=["SttError"]).SttError("нет модели"))
    ui = make_ui(h.controller, tmp_path, probe_func=fake_probe)
    async with h, make_client(ui) as client:
        data = (await client.post("/api/audio/mic-probe", json={"device": "fake-mic"})).json()
        assert data["ok"] is True
        assert data["text"] is None
        assert "нет модели" in data["stt_error"]


async def test_mic_probe_silence_does_not_call_stt(tmp_path):
    async def silent_probe(device: str, duration_ms: int) -> np.ndarray:
        return np.zeros(3200, dtype=np.float32)

    h = Harness(cfg=web_cfg(tmp_path), stt_script=["галлюцинация"])
    ui = make_ui(h.controller, tmp_path, probe_func=silent_probe)
    async with h, make_client(ui) as client:
        data = (await client.post("/api/audio/mic-probe", json={"device": "fake-mic"})).json()
        assert data["ok"] is True
        assert data["silent"] is True
        assert data["text"] is None
        assert h.stt.calls == []


async def test_output_test_uses_tts_and_falls_back_to_beep(tmp_path):
    played: list[tuple[int, int, str]] = []

    async def fake_play(audio, sr, device):
        played.append((len(audio), sr, device))

    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path, play_on_device_func=fake_play)
    async with h, make_client(ui) as client:
        r = await client.post("/api/audio/output-test", json={"device": "fake-out"})
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True and data["used_tts"] is True
        assert h.tts.texts and played[-1][2] == "fake-out" and played[-1][1] == 16_000

        h.tts.fail_with = TtsError("нет torch")
        r = await client.post("/api/audio/output-test", json={"device": "fake-out"})
        data = r.json()
        assert data["ok"] is True and data["used_tts"] is False
        assert "сигнал" in data["message"]
        assert played[-1][2] == "fake-out" and played[-1][1] == 48_000  # блип

        r = await client.post("/api/audio/output-test", json={"device": "nope"})
        assert r.status_code == 422


async def test_tts_test_speaks_via_player(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path))
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        before = len(h.player.enqueued)
        r = await client.post("/api/tts-test", json={})
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True and data["duration_s"] == 0.1
        assert len(h.player.enqueued) == before + 1
        assert h.tts.texts[-1].startswith("Привет! Я Саша")

        h.tts.fail_with = TtsError("boom")
        r = await client.post("/api/tts-test", json={})
        assert r.status_code == 422 and r.json()["error"] == "tts"


async def test_llm_test_reports_reply_and_errors(tmp_path):
    h = Harness(cfg=web_cfg(tmp_path), llm_script=["На связи."])
    ui = make_ui(h.controller, tmp_path)
    async with h, make_client(ui) as client:
        r = await client.post("/api/llm-test", json={})
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True and data["reply"] == "На связи."
        assert "latency" not in data and data["total_ms"] >= 0

        h.llm.error = LlmError("auth", "HTTP 401")
        data = (await client.post("/api/llm-test", json={})).json()
        assert data["ok"] is False and data["kind"] == "auth" and "401" in data["message"]
