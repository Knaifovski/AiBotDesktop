"""openWakeWord: ONNX-модели кодовых слов, по модели и порогу на каждое слово (FR-1.2–1.4)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from ..config import WakeConfig, WakeWordConfig
from .base import WakeEngineError, WakeHit

_MODEL_FRAME = 1280  # 80 мс при 16 кГц — стандартный шаг моделей openWakeWord


class OpenWakeWordEngine:
    def __init__(self, cfg: WakeConfig, logger: logging.Logger | None = None) -> None:
        self._log = logger or logging.getLogger(__name__)
        self._cooldown = float(cfg.hit_cooldown_s)
        self._phrase_by_model: dict[str, str] = {}
        self._thresholds: dict[str, float] = {}
        self._last_hit: dict[str, float] = {}
        self._buf = np.zeros(0, dtype=np.float32)

        paths: list[str] = []
        for w in cfg.words:
            model_file = w.model or f"{w.phrase.lower()}.onnx"
            path = Path(cfg.model_dir) / model_file
            if not path.exists():
                self._log.warning(
                    "Модель кодового слова «%s» не найдена: %s — слово отключено", w.phrase, path
                )
                continue
            paths.append(str(path))
            self._phrase_by_model[path.stem] = w.phrase
            self._thresholds[w.phrase] = float(w.threshold)
        if not paths:
            raise WakeEngineError(
                f"Не найдено ни одной модели кодовых слов в «{cfg.model_dir}». "
                "Обучите модели (docs/wake-word-training.md) или установите wake.engine = 'none'."
            )
        try:
            from openwakeword.model import Model  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise WakeEngineError(
                "openwakeword не установлен. Установите extra: uv sync --extra wake"
            ) from exc
        try:
            self._model = Model(wakeword_models=paths, inference_framework="onnx")
        except Exception as exc:  # noqa: BLE001
            raise WakeEngineError(f"Не удалось загрузить openWakeWord: {exc}") from exc
        self._log.info("openWakeWord: загружено моделей — %d (%s)", len(paths), ", ".join(self._phrase_by_model.values()))

    def _resolve_phrase(self, name: str) -> str | None:
        if name in self._phrase_by_model:
            return self._phrase_by_model[name]
        for stem, phrase in self._phrase_by_model.items():
            if stem in name:
                return phrase
        return None

    def feed(self, frame: np.ndarray) -> list[WakeHit]:
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        self._buf = np.concatenate([self._buf, x]) if self._buf.size else x.copy()
        hits: list[WakeHit] = []
        while self._buf.size >= _MODEL_FRAME:
            chunk = self._buf[:_MODEL_FRAME]
            self._buf = self._buf[_MODEL_FRAME:]
            pcm = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16)
            try:
                scores = self._model.predict(pcm)
            except Exception as exc:  # noqa: BLE001
                self._log.error("Ошибка инференса openWakeWord: %s", exc)
                continue
            now = time.monotonic()
            for name, score in scores.items():
                phrase = self._resolve_phrase(str(name))
                if phrase is None:
                    continue
                score_f = float(score)
                if score_f < self._thresholds.get(phrase, 1.0):
                    continue
                last = self._last_hit.get(phrase, -1e9)
                if now - last < self._cooldown:
                    continue
                self._last_hit[phrase] = now
                hits.append(WakeHit(phrase=phrase, score=score_f))
        return hits

    def apply_thresholds(self, words: list[WakeWordConfig]) -> None:
        for w in words:
            self._thresholds[w.phrase] = float(w.threshold)

    def close(self) -> None:
        return None
