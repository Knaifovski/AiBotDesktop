"""Ресемплинг моно-аудио. Основной путь — soxr, запасной — линейная интерполяция."""

from __future__ import annotations

import numpy as np


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr_in == sr_out or audio.size == 0:
        return audio
    try:
        import soxr  # type: ignore[import-not-found]

        return np.asarray(soxr.resample(audio, sr_in, sr_out), dtype=np.float32)
    except Exception:  # noqa: BLE001 - soxr не обязателен
        n_out = max(1, int(round(audio.size * sr_out / sr_in)))
        xp = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, xp, audio).astype(np.float32)


def change_speed(audio: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Ускоряет/замедляет речь ресемплингом (меняет тон; для ±20% звучит приемлемо)."""
    if abs(speed - 1.0) < 1e-3 or audio.size == 0:
        return audio
    return resample(audio, sr, max(1, int(round(sr * speed))))
