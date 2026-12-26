"""Распознавание речи локально: faster-whisper, только русский, CUDA → CPU fallback (FR-3)."""

from __future__ import annotations

import glob
import logging
import os
import site
import sys
import sysconfig
import threading
from typing import Protocol

import numpy as np

from .audio.resample import resample
from .config import SttConfig

_NVIDIA_DLL_HANDLES: list = []


def register_nvidia_dll_dirs() -> None:
    """Windows: pip-пакеты nvidia-cublas-cu12 / nvidia-cudnn-cu12 кладут DLL в site-packages/nvidia/*/bin.

    Добавляем эти каталоги в PATH и в DLL-поиск, чтобы faster-whisper (CTranslate2) нашёл cuBLAS/cuDNN
    без ручной настройки окружения. На других ОС ничего не делает.
    """
    if sys.platform != "win32" or _NVIDIA_DLL_HANDLES:
        return
    roots: set[str] = set()
    for key in ("purelib", "platlib"):
        try:
            path = sysconfig.get_paths().get(key)
            if path:
                roots.add(path)
        except Exception:  # noqa: BLE001
            pass
    try:
        roots.update(site.getsitepackages())
    except Exception:  # noqa: BLE001
        pass
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    add_dll = getattr(os, "add_dll_directory", None)
    for root in roots:
        for bin_dir in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            if bin_dir not in path_parts:
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                path_parts.append(bin_dir)
            if add_dll is not None:
                try:
                    _NVIDIA_DLL_HANDLES.append(add_dll(bin_dir))
                except OSError:
                    pass


class SttError(Exception):
    """Ошибка распознавания (FR-3.4: приложение не падает, а сообщает)."""


class SttEngine(Protocol):
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000) -> str: ...


class FasterWhisperStt:
    """Ленивая загрузка модели при первом распознавании; авто-выбор CUDA/CPU."""

    def __init__(self, cfg: SttConfig, logger: logging.Logger | None = None) -> None:
        self._cfg = cfg
        self._log = logger or logging.getLogger(__name__)
        self._model = None
        self._device_used: str | None = None
        self._lock = threading.Lock()

    @property
    def device_used(self) -> str | None:
        return self._device_used

    def _attempts(self) -> list[tuple[str, str]]:
        cfg = self._cfg
        if cfg.device == "cpu":
            return [("cpu", "int8" if cfg.compute_type == "auto" else cfg.compute_type)]
        cuda_compute = "float16" if cfg.compute_type == "auto" else cfg.compute_type
        if cfg.device == "cuda":
            return [("cuda", cuda_compute)]
        attempts = [("cuda", cuda_compute)]
        if cfg.cpu_fallback:
            attempts.append(("cpu", "int8" if cfg.compute_type == "auto" else cfg.compute_type))
        return attempts

    def _load(self):
        register_nvidia_dll_dirs()  # на Windows: DLL cuBLAS/cuDNN из pip-пакетов nvidia-* (до импорта ctranslate2)
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise SttError(
                "faster-whisper не установлен. Установите extra: uv sync --extra stt"
            ) from exc
        last_exc: Exception | None = None
        for device, compute_type in self._attempts():
            try:
                model = WhisperModel(self._cfg.model, device=device, compute_type=compute_type)
            except Exception as exc:  # noqa: BLE001 - нет CUDA/библиотек → пробуем дальше
                last_exc = exc
                self._log.warning(
                    "Не удалось загрузить faster-whisper (%s, %s): %s", device, compute_type, exc
                )
                continue
            self._model = model
            self._device_used = device
            self._log.info("STT загружен: модель=%s, устройство=%s, compute=%s", self._cfg.model, device, compute_type)
            return model
        raise SttError(f"Не удалось загрузить модель STT «{self._cfg.model}»: {last_exc}")

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000) -> str:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return ""
        if sample_rate != 16_000:
            x = resample(x, sample_rate, 16_000)
        try:
            with self._lock:
                model = self._model or self._load()
                segments, _info = model.transcribe(
                    x,
                    language=self._cfg.language,
                    beam_size=self._cfg.beam_size,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    initial_prompt=self._cfg.initial_prompt or None,
                    without_timestamps=True,
                )
                text = " ".join(seg.text.strip() for seg in segments).strip()
            return " ".join(text.split())
        except SttError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise SttError(f"Ошибка распознавания речи: {exc}") from exc
