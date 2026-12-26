"""Выбор аудиоустройств (FR-1.5, FR-6.2)."""

from __future__ import annotations

from typing import Any, Literal

SAMPLE_RATE = 16_000  # внутренний формат захвата: 16 кГц моно
FRAME_MS = 80
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 1280 — совпадает с шагом openWakeWord
OUTPUT_SAMPLE_RATE = 48_000  # частота воспроизведения


class AudioDeviceError(Exception):
    """Устройство не найдено или недоступно."""


def _query_devices() -> list[dict[str, Any]]:
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise AudioDeviceError(
            "Библиотека sounddevice/PortAudio недоступна. Установите зависимости проекта "
            "(на Linux: apt install libportaudio2)."
        ) from exc
    try:
        return [dict(d) for d in sd.query_devices()]
    except Exception as exc:  # noqa: BLE001
        raise AudioDeviceError(f"Не удалось получить список аудиоустройств: {exc}") from exc


def list_devices() -> list[dict[str, Any]]:
    devices = []
    for idx, d in enumerate(_query_devices()):
        devices.append(
            {
                "index": idx,
                "name": d.get("name", ""),
                "max_input_channels": int(d.get("max_input_channels", 0)),
                "max_output_channels": int(d.get("max_output_channels", 0)),
                "default_samplerate": float(d.get("default_samplerate", 0.0)),
            }
        )
    return devices


def format_devices() -> str:
    try:
        devices = list_devices()
    except AudioDeviceError as exc:
        return str(exc)
    lines = []
    for d in devices:
        kind = []
        if d["max_input_channels"] > 0:
            kind.append(f"in:{d['max_input_channels']}")
        if d["max_output_channels"] > 0:
            kind.append(f"out:{d['max_output_channels']}")
        lines.append(f"  [{d['index']:>2}] {d['name']}  ({', '.join(kind) or 'n/a'})  {d['default_samplerate']:.0f} Гц")
    return "\n".join(lines)


def _channel_field(kind: Literal["input", "output"]) -> str:
    return "max_input_channels" if kind == "input" else "max_output_channels"


def _find(spec: str, kind: Literal["input", "output"]) -> int:
    devices = _query_devices()
    field = _channel_field(kind)
    spec_s = spec.strip()
    if spec_s.isdigit():
        idx = int(spec_s)
        if 0 <= idx < len(devices) and int(devices[idx].get(field, 0)) > 0:
            return idx
        raise AudioDeviceError(f"Устройство #{idx} не подходит для {kind}. Доступные устройства:\n{format_devices()}")
    needle = spec_s.lower()
    candidates = [(i, d) for i, d in enumerate(devices) if int(d.get(field, 0)) > 0]
    for i, d in candidates:
        if str(d.get("name", "")).strip().lower() == needle:
            return i
    for i, d in candidates:
        if needle in str(d.get("name", "")).lower():
            return i
    raise AudioDeviceError(
        f"Аудиоустройство {spec_s!r} ({kind}) не найдено. Доступные устройства:\n{format_devices()}"
    )


def resolve_device(spec: str, kind: Literal["input", "output"]) -> int | None:
    """'default'/'пусто' → None (системное по умолчанию), индекс → int, имя → поиск по подстроке."""
    if not spec or spec.strip().lower() == "default":
        return None
    return _find(spec, kind)


def input_sample_rates(sd: Any, device: int | None) -> list[int]:
    """Кандидаты частот для захвата: сначала родная частота устройства, затем стандартные.

    На Windows многие микрофоны (WASAPI) не открываются на 16 кГц напрямую — поэтому пробуем
    родную частоту устройства, а 16 кГц оставляем лишь запасным вариантом.
    """
    rates: list[int] = []
    try:
        info = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
        native = int(round(float(info.get("default_samplerate", 0) or 0)))
        if native > 0:
            rates.append(native)
    except Exception:  # noqa: BLE001 - не смогли узнать частоту — обойдёмся стандартными
        pass
    for rate in (48_000, 44_100, 32_000, 16_000):
        if rate not in rates:
            rates.append(rate)
    return rates
