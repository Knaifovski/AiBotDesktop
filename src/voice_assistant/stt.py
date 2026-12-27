"""Распознавание речи локально: faster-whisper, только русский, CUDA → CPU fallback (FR-3)."""

from __future__ import annotations

import glob
import logging
import os
import re
import site
import sys
import sysconfig
import threading
from typing import Any, Iterable, Protocol

import numpy as np

from .audio.resample import resample
from .commands import normalize_text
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


# --- анти-галлюцинации Whisper на тишине/шуме ---

# faster-whisper сам пропускает сегмент только при no_speech_prob > 0.6 И avg_logprob <= -1.0;
# «уверенные» галлюцинации («Продолжение следует…», «Субтитры сделал DimaTorzok») проходят этот фильтр.
_NO_SPEECH_PROB_MAX = 0.5
_AVG_LOGPROB_MIN = -1.0
_COMPRESSION_RATIO_MAX = 2.4

# Типовые фразы-галлюцинации Whisper (сравнение по всей фразе после нормализации —
# «включи субтитры» или «включи музыку» не должны отбрасываться).
_HALLUCINATION_PATTERNS = tuple(
    re.compile(p)
    for p in (
        r"субтитры\b.*",
        r"(?:сделал|подготовил|создал|перевел|редактировал|редактор|корректор) субтитры.*",
        r"редактор субтитров.*",
        r"корректор субтитров.*",
        r"продолжение следует.*",
        r"спасибо за внимание.*",
        r"спасибо за просмотр.*",
        r"подписывайтесь.*",
        r"подпишись на канал.*",
        r"ставьте лайк.*",
        r"не забудьте подписаться.*",
        r"смотрите продолжение.*",
        r"dimatorzok.*",
        r"thank you.*",
        r"thanks for watching.*",
        r"музыка",
        r"аплодисменты",
        r"смех",
        r"тишина",
    )
)


def is_silent_audio(audio: np.ndarray, min_rms: float) -> bool:
    """True, если фрагмент пустой или слишком тихий (RMS ниже min_rms) — Whisper не зовём."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return True
    if min_rms <= 0:
        return False
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return rms < min_rms


def is_hallucination_text(text: str) -> bool:
    """True, если весь распознанный текст — типовая «субтитровая» галлюцинация Whisper."""
    norm = normalize_text(text or "")
    if not norm:
        return False
    return any(rx.fullmatch(norm) for rx in _HALLUCINATION_PATTERNS)


def segment_is_speech(segment: Any) -> bool:
    """Фильтр сегмента Whisper по метаданным уверенности (no_speech_prob / avg_logprob / compression)."""
    no_speech = getattr(segment, "no_speech_prob", None)
    if no_speech is not None and float(no_speech) >= _NO_SPEECH_PROB_MAX:
        return False
    avg_logprob = getattr(segment, "avg_logprob", None)
    if avg_logprob is not None and float(avg_logprob) <= _AVG_LOGPROB_MIN:
        return False
    compression = getattr(segment, "compression_ratio", None)
    if compression is not None and float(compression) > _COMPRESSION_RATIO_MAX:
        return False
    return True


def collect_speech_text(segments: Iterable[Any], logger: logging.Logger | None = None) -> str:
    """Склеить текст только «живых» сегментов Whisper, отбросив галлюцинации."""
    parts: list[str] = []
    for seg in segments:
        text = str(getattr(seg, "text", "") or "").strip()
        if not text:
            continue
        if not segment_is_speech(seg):
            if logger is not None:
                logger.info(
                    "STT: сегмент отфильтрован (no_speech_prob=%.2f, avg_logprob=%.2f, compression=%.2f): «%s»",
                    float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                    float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                    float(getattr(seg, "compression_ratio", 0.0) or 0.0),
                    text,
                )
            continue
        if is_hallucination_text(text):
            if logger is not None:
                logger.info("STT: отфильтрована галлюцинация: «%s»", text)
            continue
        parts.append(text)
    return " ".join(" ".join(parts).split())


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
                text = collect_speech_text(segments, self._log)
            return text
        except SttError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise SttError(f"Ошибка распознавания речи: {exc}") from exc
