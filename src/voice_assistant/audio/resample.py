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


class FrameResampler:
    """Потоковый ресемплинг блоков с частоты устройства в кадры фиксированного размера (16 кГц, 1280 сэмплов).

    Нужен, потому что устройства Windows часто не умеют 16 кГц напрямую (PortAudio: Invalid sample rate):
    микрофон слушаем на его родной частоте (48/44.1 кГц), а внутреннему конвейеру отдаём кадры 16 кГц/80 мс.
    Ресемплинг непрерывный (soxr.ResampleStream), без щелчков на стыках блоков; если soxr недоступен —
    запасной блочный resample().
    """

    def __init__(self, sr_in: int, sr_out: int = 16_000, frame_samples: int = 1280) -> None:
        self._sr_in = int(sr_in)
        self._sr_out = int(sr_out)
        self._frame = int(frame_samples)
        self._buf = np.zeros(0, dtype=np.float32)
        self._stream = None
        if self._sr_in != self._sr_out:
            try:
                import soxr  # type: ignore[import-not-found]

                self._stream = soxr.ResampleStream(self._sr_in, self._sr_out, 1, dtype="float32", quality="HQ")
            except Exception:  # noqa: BLE001 - нет soxr → линейный блочный ресемплинг
                self._stream = None

    def feed(self, block: np.ndarray) -> list[np.ndarray]:
        """Скормить блок с частоты sr_in → вернуть готовые кадры по frame_samples сэмплов sr_out."""
        x = np.asarray(block, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        if self._sr_in == self._sr_out:
            y = x
        elif self._stream is not None:
            y = np.asarray(self._stream.resample_chunk(x, last=False), dtype=np.float32).reshape(-1)
        else:
            y = resample(x, self._sr_in, self._sr_out)
        self._buf = np.concatenate([self._buf, y]) if self._buf.size else y
        frames: list[np.ndarray] = []
        while self._buf.size >= self._frame:
            frames.append(self._buf[: self._frame].copy())
            self._buf = self._buf[self._frame :]
        return frames

    def flush(self) -> list[np.ndarray]:
        """Достать остаток (при остановке; для непрерывного захвата обычно не нужен)."""
        if self._buf.size == 0:
            return []
        out = self._buf.copy()
        self._buf = np.zeros(0, dtype=np.float32)
        return [out]
