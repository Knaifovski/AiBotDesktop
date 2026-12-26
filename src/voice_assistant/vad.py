"""Детектор речи (VAD) для определения конца записи команды (FR-2.2)."""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from .config import VadConfig


class VadEngine(Protocol):
    def speech_prob(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


class EnergyVad:
    """Простой энергетический VAD: вероятность = RMS / energy_threshold (0..1)."""

    def __init__(self, energy_threshold: float = 0.02) -> None:
        self._threshold = float(energy_threshold)

    def speech_prob(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32)
        if x.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(np.square(x))))
        return float(min(1.0, rms / max(self._threshold, 1e-9)))

    def reset(self) -> None:
        return None


class SileroVad:
    """Silero VAD (onnxruntime, с откатом на torch-версию). Копит окна по 512 сэмплов (32 мс при 16 кГц)."""

    WINDOW = 512

    def __init__(self) -> None:
        from silero_vad import load_silero_vad  # type: ignore[import-not-found]

        try:
            # ONNX-вариант быстрее и не зависит от torch.jit (его убрали в torch 2.16)
            self._model = load_silero_vad(onnx=True)
        except Exception:  # noqa: BLE001 - нет onnxruntime → пробуем torch-вариант
            self._model = load_silero_vad()
        self._buf = np.zeros(0, dtype=np.float32)
        self._last = 0.0

    def speech_prob(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        self._buf = np.concatenate([self._buf, x]) if self._buf.size else x.copy()
        probs: list[float] = []
        while self._buf.size >= self.WINDOW:
            chunk = self._buf[: self.WINDOW].copy()
            self._buf = self._buf[self.WINDOW :]
            import torch  # type: ignore[import-not-found]

            with torch.no_grad():
                p = float(self._model(torch.from_numpy(chunk), 16_000).item())
            probs.append(p)
            self._last = p
        return max(probs) if probs else self._last

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._last = 0.0
        reset_states = getattr(self._model, "reset_states", None)
        if reset_states is not None:
            try:
                reset_states()
            except Exception:  # noqa: BLE001
                pass


def create_vad(cfg: VadConfig, logger: logging.Logger | None = None) -> VadEngine:
    log = logger or logging.getLogger(__name__)
    if cfg.engine == "energy":
        return EnergyVad(cfg.energy_threshold)
    try:
        return SileroVad()
    except Exception as exc:  # noqa: BLE001 - нет torch/silero — деградируем до энергии
        log.warning(
            "Silero VAD недоступен (%s) — использую энергетический VAD (vad.energy_threshold=%.3f)",
            exc,
            cfg.energy_threshold,
        )
        return EnergyVad(cfg.energy_threshold)
