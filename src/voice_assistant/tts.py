"""Синтез речи локально: Silero TTS (FR-5.1, 5.2, 5.3, 5.6)."""

from __future__ import annotations

import logging
import threading
from typing import Callable, Protocol

import numpy as np

from .audio.resample import change_speed
from .config import Config, TtsConfig


class TtsError(Exception):
    pass


class TtsEngine(Protocol):
    def synthesize(self, text: str) -> tuple[np.ndarray, int]: ...


class SileroTts:
    """Обёртка над torch.hub snakers4/silero-models (ru, v4_ru).

    Модель грузится лениво при первом синтезе (первый запуск скачает веса в кэш torch).
    Синтез идёт на CPU: Silero TTS быстрый и не конкурирует с STT за GPU.
    """

    def __init__(self, get_cfg: Callable[[], Config], logger: logging.Logger | None = None) -> None:
        self._get_cfg = get_cfg
        self._log = logger or logging.getLogger(__name__)
        self._model = None
        self._model_key: str | None = None
        self._lock = threading.Lock()

    def _load(self, cfg: TtsConfig):
        try:
            import torch  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise TtsError("torch не установлен — установите extras: uv sync --extra tts --extra vad") from exc

        try:
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-models",
                model="silero_tts",
                language="ru",
                speaker=cfg.model,
                trust_repo=True,
            )
        except TypeError:
            # старые версии torch не знают trust_repo
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-models",
                model="silero_tts",
                language="ru",
                speaker=cfg.model,
            )
        self._model = model
        self._model_key = cfg.model
        self._log.info("Silero TTS загружен: %s", cfg.model)
        return model

    @staticmethod
    def _apply(model, text: str, cfg: TtsConfig):
        kwargs: dict = {}
        if cfg.put_accent:
            kwargs["put_accent"] = True
        if cfg.put_yo:
            kwargs["put_yo"] = True
        try:
            return model.apply_tts(text=text, speaker=cfg.speaker, sample_rate=cfg.sample_rate, **kwargs)
        except (TypeError, ValueError):
            # не все модели поддерживают put_accent/put_yo или выбранный sample_rate
            kwargs2 = {k: v for k, v in kwargs.items() if k != "put_accent"}
            try:
                return model.apply_tts(text=text, speaker=cfg.speaker, sample_rate=cfg.sample_rate, **kwargs2)
            except (TypeError, ValueError):
                return model.apply_tts(text=text, speaker=cfg.speaker, sample_rate=cfg.sample_rate)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        text = text.strip()
        if not text:
            raise TtsError("Пустой текст для синтеза")
        cfg = self._get_cfg().tts
        try:
            with self._lock:
                model = self._model if (self._model is not None and self._model_key == cfg.model) else self._load(cfg)
                audio = self._apply(model, text, cfg)
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            arr = np.asarray(arr, dtype=np.float32).reshape(-1)
            if cfg.speed != 1.0 and arr.size:
                arr = change_speed(arr, cfg.sample_rate, cfg.speed)
            if arr.size == 0:
                raise TtsError("Синтез вернул пустой звук")
            return arr, cfg.sample_rate
        except TtsError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TtsError(f"Ошибка синтеза речи: {exc}") from exc
