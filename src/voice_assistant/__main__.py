"""CLI: запуск ассистента и диагностические подкоманды (M0/M1-проверки без микрофона)."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__


def _load_cfg_or_exit(path: str):
    from .config import ConfigError, load_config

    try:
        return load_config(path)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2) from exc


def _cmd_run(args: argparse.Namespace) -> int:
    from .app import run_app

    return run_app(args.config, wav_path=args.wav, no_web=bool(getattr(args, "no_web", False)))


def _cmd_check_config(args: argparse.Namespace) -> int:
    from .config import load_config, resolve_api_key
    from .wake.factory import effective_wake_engine, missing_wake_models

    try:
        cfg = load_config(args.config)
    except Exception as exc:  # noqa: BLE001
        print(str(exc), file=sys.stderr)
        return 2
    path = Path(args.config)
    print(f"Конфигурация: {'OK' if path.exists() else 'файл не найден — используются значения по умолчанию'}"
          f" ({path if path.exists() else 'defaults'})")
    effective = effective_wake_engine(cfg.wake)
    fallback_note = f", фактически {effective} (моделей нет → авто-фолбэк на распознавание речи)" if effective != cfg.wake.engine else ""
    print(f"  wake.engine={cfg.wake.engine}{fallback_note}, слова: {', '.join(f'{w.phrase} ({w.threshold})' for w in cfg.wake.words)}")
    print(f"  stt: model={cfg.stt.model}, device={cfg.stt.device}")
    print(f"  llm: base_url={cfg.llm.base_url}, model={cfg.llm.model}, ключ={'задан' if resolve_api_key(cfg.llm) else 'НЕ ЗАДАН'}")
    print(f"  tts: {cfg.tts.model}, speaker={cfg.tts.speaker}, speed={cfg.tts.speed}")
    print(f"  audio: in={cfg.audio.input_device!r}, out={cfg.audio.output_device!r}")
    print(f"  session.idle_timeout_min={cfg.session.idle_timeout_min}, echo_mode={cfg.app.echo_mode}")
    if cfg.wake.engine == "openwakeword":
        missing = missing_wake_models(cfg.wake)
        if missing:
            print(f"  ВНИМАНИЕ: не найдены модели кодовых слов в {cfg.wake.model_dir}: {', '.join(missing)}"
                  + (" — активация будет через распознавание речи (STT)" if effective == "stt" else ""))
    return 0


def _cmd_list_devices(args: argparse.Namespace) -> int:  # noqa: ARG001
    from .audio.devices import format_devices

    print(format_devices())
    return 0


def _segment_with_vad(audio: np.ndarray, sample_rate: int, cfg) -> np.ndarray | None:
    from .audio.devices import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE
    from .audio.resample import resample
    from .core.recorder import CommandRecorder
    from .vad import create_vad

    x = resample(audio, sample_rate, SAMPLE_RATE) if sample_rate != SAMPLE_RATE else audio
    vcfg = cfg.vad.model_copy(
        update={
            "preroll_discard_ms": 0,
            "no_speech_timeout_ms": 60_000,
            "max_record_s": 120.0,
            "silence_ms": max(cfg.vad.silence_ms, 1200),
        }
    )
    rec = CommandRecorder(create_vad(vcfg), vcfg, frame_ms=FRAME_MS)
    t = 0.0
    rec.start(t)
    for i in range(0, len(x), FRAME_SAMPLES):
        chunk = x[i : i + FRAME_SAMPLES]
        if chunk.size < FRAME_SAMPLES:
            chunk = np.concatenate([chunk, np.zeros(FRAME_SAMPLES - chunk.size, dtype=np.float32)])
        t += FRAME_MS / 1000.0
        rec.feed(chunk, t)
        if not rec.active:
            break
    result = rec.finish()
    return result if result is not None and result.size > 0 else None


def _cmd_transcribe(args: argparse.Namespace) -> int:
    from .audio.wav import read_wav
    from .stt import FasterWhisperStt, SttError

    cfg = _load_cfg_or_exit(args.config)
    try:
        audio, sr = read_wav(args.file)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось прочитать WAV: {exc}", file=sys.stderr)
        return 1
    print(f"Файл: {args.file} — {audio.size / sr:.2f} с, {sr} Гц")
    segment = audio
    if not args.no_vad:
        t0 = time.perf_counter()
        segment = _segment_with_vad(audio, sr, cfg)
        print(f"VAD: {time.perf_counter() - t0:.2f} с; речь: {0.0 if segment is None else segment.size / 16000:.2f} с")
        if segment is None:
            print("Речь не обнаружена (VAD).")
            return 0
    stt = FasterWhisperStt(cfg.stt)
    t0 = time.perf_counter()
    try:
        text = stt.transcribe(segment, 16000)
    except SttError as exc:
        print(f"Ошибка STT: {exc}", file=sys.stderr)
        return 1
    print(f"STT ({time.perf_counter() - t0:.2f} с, устройство={stt.device_used or cfg.stt.device}): {text!r}")
    return 0


def _cmd_say(args: argparse.Namespace) -> int:
    from .audio.wav import write_wav
    from .config import ConfigBox
    from .tts import SileroTts, TtsError

    cfg = _load_cfg_or_exit(args.config)
    box = ConfigBox(cfg)
    tts = SileroTts(box.get)
    t0 = time.perf_counter()
    try:
        audio, sr = tts.synthesize(args.text)
    except TtsError as exc:
        print(f"Ошибка TTS: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - t0
    out = Path(args.out)
    write_wav(out, audio, sr)
    print(f"Синтез: {elapsed:.2f} с → {out} ({audio.size / sr:.2f} с звука, {sr} Гц)")
    if args.play:
        import sounddevice as sd  # type: ignore[import-not-found]

        sd.play(audio, sr)
        sd.wait()
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    from .config import ConfigBox
    from .llm import LlmClient, LlmError

    cfg = _load_cfg_or_exit(args.config)
    box = ConfigBox(cfg)
    client = LlmClient(box.get)
    messages = [
        {"role": "system", "content": args.system or cfg.llm.system_prompt},
        {"role": "user", "content": args.text},
    ]

    async def _run() -> int:
        t0 = time.perf_counter()
        first = None
        try:
            async for delta in client.stream(messages):
                if first is None:
                    first = time.perf_counter() - t0
                print(delta, end="", flush=True)
        except LlmError as exc:
            print(f"\nОшибка LLM ({exc.kind}): {exc.detail}", file=sys.stderr)
            return 1
        print()
        print(f"[первый токен: {first:.2f} с, всего: {time.perf_counter() - t0:.2f} с]" if first is not None else "[пустой ответ]")
        return 0

    return asyncio.run(_run())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice-assistant", description="Локальный голосовой ассистент")
    parser.add_argument("--version", action="version", version=f"voice-assistant {__version__}")
    parser.add_argument(
        "--config",
        "-c",
        default=os.environ.get("VA_CONFIG", "config.toml"),
        help="путь к config.toml (по умолчанию ./config.toml или $VA_CONFIG)",
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="запустить ассистента (действие по умолчанию)")
    p_run.add_argument("--wav", default=None, help="подавать аудио из WAV вместо микрофона (отладка)")
    p_run.add_argument("--no-web", action="store_true", help="не запускать веб-панель (headless-режим)")
    p_run.set_defaults(func=_cmd_run)

    p_check = sub.add_parser("check-config", help="проверить конфигурацию и показать ключевые параметры")
    p_check.set_defaults(func=_cmd_check_config)

    p_dev = sub.add_parser("list-devices", help="показать аудиоустройства ввода/вывода")
    p_dev.set_defaults(func=_cmd_list_devices)

    p_tr = sub.add_parser("transcribe", help="распознать WAV-файл: VAD + faster-whisper")
    p_tr.add_argument("file")
    p_tr.add_argument("--no-vad", action="store_true", help="не резать по VAD, распознавать файл целиком")
    p_tr.set_defaults(func=_cmd_transcribe)

    p_say = sub.add_parser("say", help="синтезировать текст в WAV (Silero TTS)")
    p_say.add_argument("text")
    p_say.add_argument("--out", default="say_output.wav")
    p_say.add_argument("--play", action="store_true", help="проиграть результат")
    p_say.set_defaults(func=_cmd_say)

    p_chat = sub.add_parser("chat", help="одноразовый запрос к LLM (проверка API и стриминга)")
    p_chat.add_argument("text")
    p_chat.add_argument("--system", default=None)
    p_chat.set_defaults(func=_cmd_chat)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "func", None) is None:
        # без подкоманды — запускаем ассистента (FR-9.1)
        args = parser.parse_args([*(argv if argv is not None else sys.argv[1:]), "run"])
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
