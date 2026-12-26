"""Синтез блипов и загрузка пользовательских звуковых сигналов (FR-1.9)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .wav import read_wav


def make_beep(frequency_hz: float, duration_ms: int, volume: float, sample_rate: int = 48_000) -> np.ndarray:
    """Синусоида с короткими фейдами, чтобы не было щелчков."""
    n = max(1, int(sample_rate * duration_ms / 1000))
    t = np.arange(n, dtype=np.float32) / sample_rate
    wave_ = np.sin(2.0 * np.pi * frequency_hz * t).astype(np.float32)
    fade = min(n // 4, int(sample_rate * 0.005))
    env = np.ones(n, dtype=np.float32)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[:fade] = ramp
        env[-fade:] = ramp[::-1]
    return (wave_ * env * float(volume)).astype(np.float32)


def load_sound(path: str, fallback_frequency: float, fallback_duration_ms: int, volume: float, sample_rate: int = 48_000) -> tuple[np.ndarray, int]:
    """Загрузить WAV из конфига или синтезировать блип, если файл не задан/не найден."""
    if path:
        p = Path(path)
        if p.exists():
            try:
                audio, sr = read_wav(p)
                peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                if peak > 0:
                    audio = (audio / peak * volume).astype(np.float32)
                return audio, sr
            except Exception:  # noqa: BLE001 - битый файл не должен ронять приложение
                pass
    return make_beep(fallback_frequency, fallback_duration_ms, volume, sample_rate), sample_rate
