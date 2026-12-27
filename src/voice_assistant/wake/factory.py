"""Создание движка кодового слова по конфигу с безопасной деградацией."""

from __future__ import annotations

import logging

from ..config import WakeConfig
from .base import NullWakeEngine, WakeEngine
from .openwakeword_engine import OpenWakeWordEngine


def create_wake_engine(cfg: WakeConfig, logger: logging.Logger | None = None) -> WakeEngine:
    log = logger or logging.getLogger(__name__)
    if cfg.engine == "none":
        log.info("Детектор кодового слова отключён (wake.engine = 'none')")
        return NullWakeEngine()
    if cfg.engine == "stt":
        # FR-1.12: активация через локальное распознавание речи — модели KWS не нужны,
        # захват окна и распознавание делает контроллер (core/stt_wake.py)
        log.info("Активация кодового слова: через распознавание речи (wake.engine = 'stt'), модели не нужны")
        return NullWakeEngine()
    try:
        return OpenWakeWordEngine(cfg, log)
    except Exception as exc:  # noqa: BLE001 - приложение должно запускаться и без KWS
        log.error("%s Ассистент продолжит работу без кодового слова.", exc)
        return NullWakeEngine()
