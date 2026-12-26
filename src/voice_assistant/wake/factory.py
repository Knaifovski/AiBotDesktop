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
    try:
        return OpenWakeWordEngine(cfg, log)
    except Exception as exc:  # noqa: BLE001 - приложение должно запускаться и без KWS
        log.error("%s Ассистент продолжит работу без кодового слова.", exc)
        return NullWakeEngine()
