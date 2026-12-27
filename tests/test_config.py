from __future__ import annotations

import logging
import time

import pytest

from voice_assistant.config import (
    Config,
    ConfigError,
    ConfigWatcher,
    WakeWordConfig,
    dump_config_toml,
    load_config,
    load_or_create_token,
    migrate_legacy_config,
    parse_config_toml,
    restart_required_changes,
    save_config_file,
    split_restart_changes,
)


def test_defaults_when_file_missing(tmp_path):
    cfg = load_config(tmp_path / "nope.toml")
    # с v0.4.1 движок по умолчанию — stt (активация через распознавание речи, без обучения моделей)
    assert cfg.wake.engine == "stt"
    # с v0.6.0 (D-037) кодовые слова — обычные имена: Саша (основное), Саня, Санек
    assert [w.phrase for w in cfg.wake.words] == ["Саша", "Саня", "Санек"]
    assert [w.model for w in cfg.wake.words] == ["sasha.onnx", "sanya.onnx", "sanek.onnx"]
    assert cfg.wake.words[0].primary is True and cfg.wake.words[0].threshold == 0.5
    assert cfg.wake.words[1].threshold == 0.8 and cfg.wake.words[1].aliases == ["Сань"]
    assert cfg.wake.words[2].threshold == 0.8
    assert cfg.stt.language == "ru"
    assert cfg.stt.initial_prompt == ""
    assert cfg.llm.model == "deepseek-chat"
    assert "по имени Саша" in cfg.llm.system_prompt and "Нейросаня" not in cfg.llm.system_prompt
    assert cfg.commands.abort[0] == "Саша стоп" and not any("Нейросаня" in a for a in cfg.commands.abort)
    assert cfg.commands.allow_bare_stop is False
    assert cfg.tts.speaker == "xenia"
    assert cfg.tts.model == "v5_6_ru"
    assert cfg.session.follow_up_s == 4.0


def test_partial_override(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(
        """
[wake]
engine = "none"

[llm]
model = "other-model"
max_tokens = 128

[[wake.words]]
phrase = "Нейросаня"
threshold = 0.6
""",
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert cfg.wake.engine == "none"
    assert cfg.llm.model == "other-model"
    assert cfg.llm.max_tokens == 128
    assert cfg.llm.temperature == 0.8  # значение по умолчанию
    # кастомное слово (без модели neyrosanya.onnx) миграция не трогает
    assert len(cfg.wake.words) == 1
    assert cfg.wake.words[0].phrase == "Нейросаня" and cfg.wake.words[0].threshold == 0.6


LEGACY_TOML = """
[wake]
engine = "stt"

[[wake.words]]
phrase = "Нейросаня"
model = "neyrosanya.onnx"
threshold = 0.5
primary = true
aliases = []

[[wake.words]]
phrase = "Саша"
model = "sasha.onnx"
threshold = 0.8

[[wake.words]]
phrase = "Санек"
model = "sanek.onnx"
threshold = 0.8

[stt]
initial_prompt = "Нейросаня."

[llm]
system_prompt = \"\"\"
Ты — голосовой ассистент по имени Нейросаня. Ты живёшь на компьютере пользователя и отвечаешь вслух.
- Не называй себя «Нейросаня» в ответе и не переспрашивай, если вопрос понятен.
\"\"\"

[commands]
abort = ["Нейросаня стоп", "Нейросаня отбой", "Нейросаня стой", "Нейросаня тихо", "Нейросаня хватит", "Саня стой", "Саня стоп", "Саша стоп", "Саша стой", "Санек стоп", "Санек стой"]
"""


def test_legacy_neirosanya_config_is_migrated(tmp_path, caplog):
    p = tmp_path / "config.toml"
    p.write_text(LEGACY_TOML, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="voice_assistant.config"):
        cfg = load_config(p)
    assert [w.phrase for w in cfg.wake.words] == ["Саша", "Саня", "Санек"]
    assert [w.model for w in cfg.wake.words] == ["sasha.onnx", "sanya.onnx", "sanek.onnx"]
    assert cfg.wake.words[0].primary is True and cfg.wake.words[0].threshold == 0.5  # порог основного сохранён
    assert cfg.wake.words[1].threshold == 0.8 and cfg.wake.words[1].aliases == ["Сань"]
    assert cfg.wake.words[2].threshold == 0.8
    assert cfg.stt.initial_prompt == ""
    assert "по имени Саша" in cfg.llm.system_prompt and "Нейросаня" not in cfg.llm.system_prompt
    assert cfg.commands.abort == Config().commands.abort  # Нейросаня → Саша, дубли убраны
    assert len(cfg.commands.abort) == len({a.lower() for a in cfg.commands.abort})
    assert any("Старые настройки" in r.getMessage() for r in caplog.records)
    # идемпотентно: повторная миграция уже ничего не меняет
    assert migrate_legacy_config(cfg) == []

    # тот же результат при разборе TOML-текста (редактор панели / PUT raw)
    cfg2 = parse_config_toml(LEGACY_TOML)
    assert cfg2 == cfg


def test_custom_config_is_not_migrated():
    toml = """
[wake]
engine = "stt"

[[wake.words]]
phrase = "Алиса"
model = "alice.onnx"
threshold = 0.5
primary = true

[[wake.words]]
phrase = "Нейросаня"
model = "custom.onnx"
threshold = 0.7

[stt]
initial_prompt = "Алиса."

[llm]
system_prompt = "Ты — голосовой ассистент по имени Алиса."

[commands]
abort = ["Алиса стоп", "Нейросаня стоп"]
"""
    cfg = parse_config_toml(toml)
    assert [w.phrase for w in cfg.wake.words] == ["Алиса", "Нейросаня"]
    assert cfg.wake.words[1].model == "custom.onnx"
    assert cfg.stt.initial_prompt == "Алиса."
    assert "по имени Алиса" in cfg.llm.system_prompt
    assert cfg.commands.abort == ["Алиса стоп", "Нейросаня стоп"]
    assert migrate_legacy_config(cfg) == []


def test_unknown_key_is_reported(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text("[llm]\nmodell = 'x'\n", encoding="utf-8")
    with pytest.raises(ConfigError) as ei:
        load_config(p)
    assert "modell" in str(ei.value)


def test_invalid_values_are_reported(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text("[wake]\nengine = 'bogus'\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)

    p.write_text("[vad]\nsilence_ms = 5000\nmax_record_s = 2.0\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)

    p.write_text("[stt]\nlanguage = 'en'\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_duplicate_wake_words_rejected():
    with pytest.raises(Exception):
        Config.model_validate({"wake": {"words": [{"phrase": "Саша"}, {"phrase": "саша"}]}})


def test_restart_required_changes():
    base = Config()
    hot = base.model_copy(deep=True)
    hot.commands.fuzzy_threshold = 0.7
    hot.wake.words[0].threshold = 0.33
    hot.llm.max_tokens = 200
    hot.tts.model = "v4_ru"  # модель Silero перезагружается на лету (D-036)
    hot.session.follow_up_s = 2.0  # окно продолжения применяется на лету (D-038)
    assert restart_required_changes(base, hot) == []

    cold = base.model_copy(deep=True)
    cold.stt.model = "medium"
    cold.wake.words[0].model = "other.onnx"
    changes = restart_required_changes(base, cold)
    assert "stt" in changes
    assert "wake.words[].model" in changes


def test_defaults_include_web_section():
    cfg = Config()
    assert cfg.web.enabled is True
    assert cfg.web.host == "127.0.0.1"
    assert cfg.web.port == 8765
    assert cfg.web.open_browser is True
    assert cfg.web.token_file == "logs/web_token.txt"


def test_dump_parse_roundtrip(tmp_path):
    cfg = Config()
    cfg.llm.api_key = "sk-test"
    cfg.llm.system_prompt = "Строка 1\nСтрока 2 с \"кавычками\""
    cfg.tts.speaker = "aidar"
    cfg.tts.speed = 1.15
    cfg.wake.words = [WakeWordConfig(phrase="Саша", model="sasha.onnx", threshold=0.6, primary=True)]
    cfg.web.port = 9000
    cfg.commands.abort = ["Саша стоп", "Саня стой"]
    text = dump_config_toml(cfg)
    assert 'phrase = "Саша"' in text and "[web]" in text
    assert parse_config_toml(text) == cfg
    save_config_file(tmp_path / "c.toml", cfg)
    assert load_config(tmp_path / "c.toml") == cfg


def test_parse_config_toml_errors():
    with pytest.raises(ConfigError):
        parse_config_toml("это не = [toml")
    with pytest.raises(ConfigError) as ei:
        parse_config_toml("[llm]\nmax_tokens = 1\n")
    assert "llm.max_tokens" in str(ei.value)


def test_restart_changes_split_soft_audio_vs_hard():
    old = Config()
    new = old.model_copy(deep=True)
    new.audio.input_device = "3"
    new.audio.output_device = "1"
    new.stt.model = "medium"
    new.web.port = 9001
    changes = restart_required_changes(old, new)
    soft, hard = split_restart_changes(changes)
    assert set(soft) == {"audio.input_device", "audio.output_device"}
    assert "stt" in hard and "web" in hard
    assert not (set(soft) & set(hard))


def test_token_file_created_and_reused(tmp_path):
    p = tmp_path / "logs" / "web_token.txt"
    token = load_or_create_token(p)
    assert len(token) >= 20
    assert p.exists()
    assert load_or_create_token(p) == token


def test_config_watcher_sync_stamp_skips_reload(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text("[llm]\nmax_tokens = 100\n", encoding="utf-8")
    reloaded: list[Config] = []
    w = ConfigWatcher(p, 0.05, on_reload=reloaded.append, on_error=lambda m: None)
    w.start()
    try:
        p.write_text("[llm]\nmax_tokens = 222\n", encoding="utf-8")
        w.sync_stamp()  # как будто это сохранение из веб-интерфейса, которое уже применено
        time.sleep(0.2)
        assert reloaded == []
    finally:
        w.stop()


def test_config_watcher_reloads_and_reports_errors(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[llm]\nmax_tokens = 100\n', encoding="utf-8")
    reloaded: list[Config] = []
    errors: list[str] = []
    w = ConfigWatcher(p, 0.05, on_reload=reloaded.append, on_error=errors.append)
    w.start()
    try:
        time.sleep(0.15)
        p.write_text('[llm]\nmax_tokens = 222\n', encoding="utf-8")
        deadline = time.time() + 2
        while not reloaded and time.time() < deadline:
            time.sleep(0.02)
        assert reloaded and reloaded[-1].llm.max_tokens == 222

        p.write_text("[llm]\nunknown_key = 1\n", encoding="utf-8")
        deadline = time.time() + 2
        while not errors and time.time() < deadline:
            time.sleep(0.02)
        assert errors and "unknown_key" in errors[-1]
        assert len(reloaded) == 1  # плохая конфигурация не применилась
    finally:
        w.stop()
