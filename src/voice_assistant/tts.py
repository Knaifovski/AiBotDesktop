"""Синтез речи локально: Silero TTS (FR-5.1, 5.2, 5.3, 5.6)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .audio.resample import change_speed
from .config import Config, TtsConfig

# Признаки повреждённого файла весов (недокачанная/битая загрузка .pt): по ним удаляем файл и качаем заново.
_CORRUPT_MARKERS = (
    "pytorchstreamreader",
    "failed reading zip archive",
    "central directory",
    "checkpoint file is corrupted",
    "invalid serialization data",
    "invalid load key",
    "unpickling",
    "failed to open zip",
    "zip archive",
)


class TtsError(Exception):
    pass


class TtsEngine(Protocol):
    def synthesize(self, text: str) -> tuple[np.ndarray, int]: ...


def _hub_load_silero(torch_module, model: str):  # noqa: ANN001, ANN202
    """torch.hub.load для silero-models (ru). trust_repo появился не во всех версиях torch."""
    try:
        return torch_module.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language="ru",
            speaker=model,
            trust_repo=True,
        )
    except TypeError:
        return torch_module.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language="ru",
            speaker=model,
        )


class SileroTts:
    """Обёртка над torch.hub snakers4/silero-models (ru; по умолчанию v5_6_ru, поддерживается и v4_ru).

    Модель грузится лениво при первом синтезе (первый запуск скачает веса в кэш torch);
    при смене tts.model на лету веса перезагружаются без перезапуска приложения (D-036).
    Синтез идёт на CPU: Silero TTS быстрый и не конкурирует с STT за GPU.

    Если файл весов в кэше оказался повреждён (прерванная/битая загрузка — «PytorchStreamReader
    failed reading zip archive … checkpoint file is corrupted»), он удаляется, и веса скачиваются
    заново один раз (D-033).
    """

    def __init__(self, get_cfg: Callable[[], Config], logger: logging.Logger | None = None) -> None:
        self._get_cfg = get_cfg
        self._log = logger or logging.getLogger(__name__)
        self._model = None
        self._model_key: str | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _is_corrupt_checkpoint_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(marker in text for marker in _CORRUPT_MARKERS)

    @staticmethod
    def _model_cache_dir(torch_module) -> Path | None:  # noqa: ANN001
        """Куда silero-models складывает веса: <torch.hub.get_dir()>/snakers4_silero-models_master/src/silero/model."""
        try:
            hub_dir = Path(torch_module.hub.get_dir())
        except Exception:  # noqa: BLE001
            return None
        return hub_dir / "snakers4_silero-models_master" / "src" / "silero" / "model"

    @classmethod
    def _corrupt_candidates(cls, cfg: TtsConfig, torch_module) -> list[Path]:  # noqa: ANN001
        """Файлы в кэше, относящиеся к весам: целевой <model>.pt (или все *.pt) и недокачанные *.partial."""
        model_dir = cls._model_cache_dir(torch_module)
        if model_dir is None or not model_dir.is_dir():
            return []
        exact = model_dir / f"{cfg.model}.pt"
        weights = [exact] if exact.is_file() else sorted(model_dir.glob("*.pt"))
        partials = sorted(model_dir.glob("*.partial"))
        return [p for p in [*weights, *partials] if p.is_file()]

    @classmethod
    def _cleanup_corrupt(cls, cfg: TtsConfig, torch_module, logger: logging.Logger) -> list[Path]:  # noqa: ANN001
        removed: list[Path] = []
        for path in cls._corrupt_candidates(cfg, torch_module):
            try:
                path.unlink()
                removed.append(path)
            except OSError as exc:
                logger.warning("Не удалось удалить повреждённый файл %s: %s", path, exc)
        return removed

    def _load(self, cfg: TtsConfig):
        try:
            import torch  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise TtsError("torch не установлен — установите extras: uv sync --extra tts --extra vad") from exc

        try:
            model, _ = _hub_load_silero(torch, cfg.model)
        except Exception as exc:  # noqa: BLE001
            if not self._is_corrupt_checkpoint_error(exc):
                raise
            removed = self._cleanup_corrupt(cfg, torch, self._log)
            self._log.warning(
                "Файл модели Silero TTS повреждён (%s) — %s; скачиваю веса заново…",
                exc,
                "удалил: " + ", ".join(str(p) for p in removed) if removed else "в кэше файл не найден",
            )
            if not removed:
                raise
            try:
                model, _ = _hub_load_silero(torch, cfg.model)
            except Exception as second_exc:  # noqa: BLE001
                paths = ", ".join(str(p) for p in self._corrupt_candidates(cfg, torch)) or "кэш torch.hub"
                raise TtsError(
                    f"Не удалось заново скачать модель Silero TTS: {second_exc}. "
                    f"Проверьте интернет/прокси и удалите файл весов вручную: {paths}"
                ) from second_exc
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
            # не все модели поддерживают put_accent/put_yo (v5 расставляет ударения сам) или выбранный sample_rate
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
