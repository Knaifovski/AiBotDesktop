"""Создание движка кодового слова по конфигу с безопасной деградацией и авто-фолбэком на STT."""

from __future__ import annotations

import logging
from pathlib import Path

from ..config import WakeConfig
from .base import NullWakeEngine, WakeEngine
from .openwakeword_engine import OpenWakeWordEngine


def missing_wake_models(cfg: WakeConfig) -> list[str]:
    """Файлы моделей кодовых слов, которых нет в cfg.model_dir."""
    base = Path(cfg.model_dir)
    missing: list[str] = []
    for w in cfg.words:
        model_file = w.model or f"{w.phrase.lower()}.onnx"
        if not (base / model_file).exists():
            missing.append(model_file)
    return missing


def effective_wake_engine(cfg: WakeConfig) -> str:
    """Фактический движок активации (D-035).

    Если выбран openwakeword, но нет ни одной модели кодовых слов — автоматически включаем
    активацию через локальное распознавание речи (stt), чтобы голосовая активация работала
    «из коробки». Как только модели появятся — снова используется openwakeword.
    """
    if cfg.engine == "openwakeword" and cfg.words and len(missing_wake_models(cfg)) == len(cfg.words):
        return "stt"
    return cfg.engine


def expand_wake_phrases(cfg: WakeConfig) -> list[str]:
    """Все варианты кодовых слов (фразы + алиасы) — для нечёткого поиска и чистки текста."""
    phrases: list[str] = []
    for w in cfg.words:
        phrases.append(w.phrase)
        phrases.extend(w.aliases)
    return phrases


def wake_alias_map(cfg: WakeConfig) -> dict[str, str]:
    """Соответствие «вариант написания / фраза → основная фраза кодового слова»."""
    mapping: dict[str, str] = {}
    for w in cfg.words:
        mapping[w.phrase] = w.phrase
        for alias in w.aliases:
            mapping[alias] = w.phrase
    return mapping


def create_wake_engine(cfg: WakeConfig, logger: logging.Logger | None = None) -> WakeEngine:
    log = logger or logging.getLogger(__name__)
    engine = effective_wake_engine(cfg)
    if engine == "none":
        log.info("Детектор кодового слова отключён (wake.engine = 'none')")
        return NullWakeEngine()
    if engine == "stt":
        if cfg.engine == "openwakeword":
            log.warning(
                "Модели кодовых слов не найдены в «%s» — включаю активацию через распознавание речи (STT): "
                "кодовое слово ловит Whisper. Как обучить модели openWakeWord — docs/wake-word-training.md.",
                cfg.model_dir,
            )
        else:
            log.info("Активация кодового слова: через распознавание речи (wake.engine = 'stt'), модели не нужны")
        return NullWakeEngine()
    try:
        return OpenWakeWordEngine(cfg, log)
    except Exception as exc:  # noqa: BLE001 - приложение должно запускаться и без KWS
        log.error("%s Ассистент продолжит работу без кодового слова.", exc)
        return NullWakeEngine()
