"""Фабрика движка активации: авто-фолбэк openwakeword → stt, алиасы кодовых слов (D-035, D-037)."""

from __future__ import annotations

import logging

from voice_assistant.config import WakeConfig, WakeWordConfig
from voice_assistant.wake.base import NullWakeEngine
from voice_assistant.wake.factory import (
    create_wake_engine,
    effective_wake_engine,
    expand_wake_phrases,
    missing_wake_models,
    wake_alias_map,
)


def _cfg(tmp_path, **kw) -> WakeConfig:
    words = kw.pop(
        "words",
        [WakeWordConfig(phrase="Саша", model="sasha.onnx", threshold=0.5, primary=True)],
    )
    return WakeConfig(model_dir=str(tmp_path), words=words, **kw)


def test_missing_models_and_effective_engine_fallback(tmp_path):
    cfg = _cfg(tmp_path, engine="openwakeword")
    assert missing_wake_models(cfg) == ["sasha.onnx"]
    # нет ни одной модели → автоматически активация через распознавание речи
    assert effective_wake_engine(cfg) == "stt"
    (tmp_path / "sasha.onnx").write_bytes(b"x")
    assert missing_wake_models(cfg) == []
    assert effective_wake_engine(cfg) == "openwakeword"
    assert effective_wake_engine(cfg.model_copy(update={"engine": "none"})) == "none"
    assert effective_wake_engine(cfg.model_copy(update={"engine": "stt"})) == "stt"


def test_effective_engine_partial_models_stays_openwakeword(tmp_path):
    cfg = WakeConfig(
        model_dir=str(tmp_path),
        engine="openwakeword",
        words=[
            WakeWordConfig(phrase="Саша", model="sasha.onnx"),
            WakeWordConfig(phrase="Саня", model="sanya.onnx"),
        ],
    )
    (tmp_path / "sasha.onnx").write_bytes(b"x")
    assert effective_wake_engine(cfg) == "openwakeword"  # хотя бы одна модель есть — работает openWakeWord


def test_create_wake_engine_falls_back_to_stt_with_warning(tmp_path, caplog):
    cfg = _cfg(tmp_path, engine="openwakeword")
    with caplog.at_level(logging.INFO, logger="voice_assistant.wake.factory"):
        engine = create_wake_engine(cfg)
    assert isinstance(engine, NullWakeEngine)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "распознавание речи (STT)" in text
    assert "openWakeWord" in text


def test_create_wake_engine_stt_logs_info(tmp_path, caplog):
    cfg = _cfg(tmp_path, engine="stt")
    with caplog.at_level(logging.INFO, logger="voice_assistant.wake.factory"):
        engine = create_wake_engine(cfg)
    assert isinstance(engine, NullWakeEngine)
    assert any("wake.engine = 'stt'" in r.getMessage() for r in caplog.records)


def test_phrases_and_alias_map(tmp_path):
    cfg = WakeConfig(
        model_dir=str(tmp_path),
        engine="stt",
        words=[
            WakeWordConfig(phrase="Саша", aliases=["Саш", "Сашка"]),
            WakeWordConfig(phrase="Саня", aliases=["Сань"]),
            WakeWordConfig(phrase="Санек"),
        ],
    )
    assert expand_wake_phrases(cfg) == ["Саша", "Саш", "Сашка", "Саня", "Сань", "Санек"]
    mapping = wake_alias_map(cfg)
    assert mapping["Саша"] == "Саша"
    assert mapping["Саш"] == "Саша"
    assert mapping["Сашка"] == "Саша"
    assert mapping["Саня"] == "Саня"
    assert mapping["Сань"] == "Саня"
    assert mapping["Санек"] == "Санек"
