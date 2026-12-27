"""Конфигурация приложения: pydantic-схема, значения по умолчанию, загрузка TOML, hot-reload.

Все параметры имеют значения по умолчанию, файл конфигурации может задавать только отличия.
Неизвестные ключи запрещены (extra="forbid"), чтобы опечатки в конфиге были видны сразу.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import threading
import tomllib
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Ошибка чтения/валидации конфигурации (FR-7.3)."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


DEFAULT_SYSTEM_PROMPT = """\
Ты — голосовой ассистент по имени Саша. Ты живёшь на компьютере пользователя и отвечаешь вслух.
Стиль: живой, с юмором, можно с матом, но по делу — пользователь должен понять ответ с первого раза.
Правила:
- Отвечай коротко: 1–3 предложения, если не просят подробнее.
- Без markdown, списков, ссылок, эмодзи и скобок — твой ответ читает синтезатор речи.
- Пиши числа словами, если так понятнее на слух.
- Не называй себя «Саша» в ответе и не переспрашивай, если вопрос понятен."""


class AppConfig(_Section):
    log_level: str = "INFO"
    log_file: str = "logs/assistant.log"
    log_max_bytes: int = Field(default=5_000_000, ge=10_000)
    log_backup_count: int = Field(default=3, ge=0)
    echo_mode: bool = False  # FR-8.3: распознанный текст в лог/консоль без отправки в LLM
    save_audio_debug: bool = False  # FR-2.5: сохранять записанные команды в WAV
    debug_audio_dir: str = "debug_audio"
    config_reload: bool = True  # FR-7.2: следить за config.toml и перечитывать
    config_poll_interval_s: float = Field(default=1.0, ge=0.1)

    @field_validator("log_level")
    @classmethod
    def _check_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v = v.upper()
        if v not in allowed:
            raise ValueError(f"log_level должен быть одним из {sorted(allowed)}")
        return v


class BeepConfig(_Section):
    """Звуковые сигналы (FR-1.9, FR-2.8). Пустой file — синтезированный блип."""

    enabled: bool = True
    volume: float = Field(default=0.25, ge=0.0, le=1.0)
    activation_file: str = ""
    activation_frequency_hz: float = Field(default=880.0, gt=0)
    activation_duration_ms: int = Field(default=120, ge=20, le=2000)
    abort_file: str = ""
    abort_frequency_hz: float = Field(default=440.0, gt=0)
    abort_duration_ms: int = Field(default=180, ge=20, le=2000)


class AudioConfig(_Section):
    input_device: str = "default"  # имя (подстрока) или индекс устройства; "default" — системное
    output_device: str = "default"
    output_volume: float = Field(default=1.0, ge=0.0, le=2.0)
    beep: BeepConfig = Field(default_factory=BeepConfig)


class VadConfig(_Section):
    engine: Literal["auto", "silero", "energy"] = "auto"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    silence_ms: int = Field(default=700, ge=100, le=10_000)  # FR-2.2
    min_speech_ms: int = Field(default=250, ge=40, le=5_000)
    max_record_s: float = Field(default=15.0, ge=1.0, le=120.0)  # FR-2.3
    preroll_discard_ms: int = Field(default=200, ge=0, le=2_000)  # FR-1.10
    no_speech_timeout_ms: int = Field(default=5_000, ge=500, le=60_000)
    energy_threshold: float = Field(default=0.02, gt=0)  # RMS для engine="energy"
    # Анти-галлюцинации STT: фрагменты с RMS ниже порога не отправляются в Whisper (0 — выключить)
    min_rms: float = Field(default=0.002, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> "VadConfig":
        if self.max_record_s * 1000 <= self.silence_ms:
            raise ValueError("vad.max_record_s должен быть больше vad.silence_ms")
        return self


class WakeWordConfig(_Section):
    phrase: str
    model: str = ""  # имя файла модели в wake.model_dir; пусто — <phrase>.onnx
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    primary: bool = False
    # Дополнительные варианты написания для активации через STT (wake.engine = "stt", D-035):
    # например ["Сань"] для «Саня» — если Whisper слышит слово нестандартно.
    aliases: list[str] = Field(default_factory=list)


def _default_wake_words() -> list[WakeWordConfig]:
    # Обычные русские имена: Whisper распознаёт их уверенно (D-037).
    return [
        WakeWordConfig(phrase="Саша", model="sasha.onnx", threshold=0.5, primary=True),
        WakeWordConfig(phrase="Саня", model="sanya.onnx", threshold=0.8, aliases=["Сань"]),
        WakeWordConfig(phrase="Санек", model="sanek.onnx", threshold=0.8),
    ]


class WakeConfig(_Section):
    # По умолчанию — активация через локальное распознавание речи (работает без обучения моделей, D-034/D-035).
    # openwakeword — лёгкий детектор по ONNX-моделям; если моделей нет, автоматически используется stt.
    engine: Literal["openwakeword", "stt", "none"] = "stt"
    model_dir: str = "models/wake"
    words: list[WakeWordConfig] = Field(default_factory=_default_wake_words)
    hit_cooldown_s: float = Field(default=1.2, ge=0.0, le=10.0)  # антидребезг повторных срабатываний
    abort_check_window_ms: int = Field(default=1000, ge=200, le=5_000)  # окно проверки команды отбоя
    # Режим engine = "stt": активация через локальное распознавание речи (Whisper + нечёткое сравнение),
    # модели кодовых слов не нужны (D-034).
    stt_match_threshold: float = Field(default=0.82, ge=0.5, le=1.0)  # порог схожести «услышано ↔ кодовое слово»
    stt_silence_ms: int = Field(default=400, ge=100, le=3_000)  # тишина, закрывающая окно фразы активации
    stt_max_window_s: float = Field(default=3.0, ge=0.5, le=10.0)  # максимум длительности окна активации
    stt_preroll_ms: int = Field(default=320, ge=0, le=2_000)  # сколько звука до начала речи захватить

    @field_validator("words")
    @classmethod
    def _check_words(cls, v: list[WakeWordConfig]) -> list[WakeWordConfig]:
        for w in v:
            if not w.phrase.strip():
                raise ValueError("Кодовое слово не может быть пустым")
        phrases = [w.phrase.strip().lower() for w in v]
        if len(set(phrases)) != len(phrases):
            raise ValueError("Кодовые слова не должны повторяться")
        return v


class SttConfig(_Section):
    model: str = "large-v3-turbo"  # FR-3.3: размер/точность vs скорость
    device: Literal["auto", "cuda", "cpu"] = "auto"  # FR-3.5, FR-3.6
    compute_type: str = "auto"  # auto | float16 | int8 | int8_float16 | float32
    language: str = "ru"  # FR-3.2: только русский
    beam_size: int = Field(default=5, ge=1, le=10)
    # Подсказка декодеру (необязательно). Для обычных имён «Саша/Саня/Санек» не нужна (D-037).
    initial_prompt: str = ""
    cpu_fallback: bool = True

    @field_validator("language")
    @classmethod
    def _check_language(cls, v: str) -> str:
        if v.lower() != "ru":
            raise ValueError("Поддерживается только русский язык распознавания (stt.language = 'ru')")
        return "ru"


class LlmConfig(_Section):
    base_url: str = "https://api.deepseek.com"  # FR-4.2: любой OpenAI-совместимый endpoint
    api_key_env: str = "DEEPSEEK_API_KEY"
    api_key: str = ""  # пусто — ключ берётся из переменной окружения api_key_env
    model: str = "deepseek-chat"  # FR-4.3
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: int = Field(default=400, ge=16, le=8192)  # FR-4.11
    timeout_s: float = Field(default=30.0, gt=0)  # FR-4.9
    connect_timeout_s: float = Field(default=5.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)  # FR-4.9 (429/5xx/таймауты)
    system_prompt: str = DEFAULT_SYSTEM_PROMPT  # FR-4.4

    @field_validator("base_url")
    @classmethod
    def _check_url(cls, v: str) -> str:
        if not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError("llm.base_url должен начинаться с http:// или https://")
        return v


class SessionConfig(_Section):
    idle_timeout_min: float = Field(default=20.0, gt=0, le=24 * 60)  # FR-4.7
    max_turns: int = Field(default=16, ge=2, le=200)  # сколько сообщений хранить в контексте
    max_chars: int = Field(default=12_000, ge=500, le=200_000)  # бюджет контекста в символах
    persist_history: bool = True  # FR-4.12
    history_dir: str = "sessions"
    restore_last_session: bool = False  # восстанавливать последнюю сессию при старте
    # FR-4.15: окно продолжения после озвученного ответа — сколько секунд ждать начала речи без кодового слова.
    # 0 — выключено; таймер идёт до начала речи, затем запись как обычно (D-038).
    follow_up_s: float = Field(default=4.0, ge=0.0, le=30.0)
    # Пауза после окончания озвучки перед открытием окна продолжения: не ловим хвост эха/буфера плеера
    follow_up_guard_ms: int = Field(default=250, ge=0, le=2_000)


class TtsConfig(_Section):
    engine: Literal["silero"] = "silero"  # FR-5.1
    # Семейство моделей Silero: v5_6_ru — живее, умеет вопросы/восклицания/акценты (D-036);
    # v4_ru — прежняя модель (поддерживается для совместимости). Модель можно менять на лету.
    model: str = "v5_6_ru"
    speaker: str = "xenia"  # FR-5.2: aidar, baya, kseniya, xenia, eugene
    sample_rate: int = Field(default=48_000, ge=8_000, le=96_000)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)  # FR-5.3 (ресемплинг, меняет тон)
    min_chunk_chars: int = Field(default=40, ge=1, le=10_000)
    max_chunk_chars: int = Field(default=240, ge=20, le=10_000)  # FR-5.4
    put_accent: bool = True
    put_yo: bool = True

    @model_validator(mode="after")
    def _check(self) -> "TtsConfig":
        if self.min_chunk_chars > self.max_chunk_chars:
            raise ValueError("tts.min_chunk_chars не может быть больше tts.max_chunk_chars")
        return self


class CommandsConfig(_Section):
    """Единый набор команд отбоя/прерывания (FR-2.6, FR-6.5) и сброса сессии (FR-4.8)."""

    abort: list[str] = Field(
        default_factory=lambda: [
            "Саша стоп",
            "Саша отбой",
            "Саша стой",
            "Саша тихо",
            "Саша хватит",
            "Саня стой",
            "Саня стоп",
            "Санек стоп",
            "Санек стой",
        ]
    )
    stop_words: list[str] = Field(default_factory=lambda: ["стоп", "хватит", "замолчи", "тихо"])
    allow_bare_stop: bool = False  # «стоп» без кодового слова: только в наушниках, по умолчанию выкл.
    new_session: list[str] = Field(
        default_factory=lambda: [
            "новый разговор",
            "новый диалог",
            "начни новый разговор",
            "сброс контекста",
            "сбрось контекст",
            "забудь всё",
        ]
    )
    fuzzy_threshold: float = Field(default=0.8, ge=0.5, le=1.0)


class ErrorMessagesConfig(_Section):
    """Что ассистент говорит вслух при ошибках и событиях."""

    auth: str = "Неверный ключ доступа к языковой модели. Проверь настройки."
    rate_limit: str = "Слишком много запросов к языковой модели. Попробуй чуть позже."
    network: str = "Не получилось связаться с языковой моделью. Проверь интернет."
    llm: str = "Языковая модель ответила ошибкой. Попробуй ещё раз."
    stt: str = "Не смог распознать команду."
    tts: str = "Не получилось озвучить ответ."
    empty: str = "Я тебя не расслышал."
    new_session: str = "Начинаем новый разговор."


class HotkeysConfig(_Section):
    enabled: bool = True
    toggle_mute: str = "<ctrl>+<alt>+m"  # FR-9.4
    reset_session: str = "<ctrl>+<alt>+n"  # FR-9.5, FR-4.8
    abort: str = "<ctrl>+<alt>+s"  # FR-2.4, отбой
    listen: str = "<ctrl>+<alt>+<space>"  # FR-10.14: «Сказать» (push-to-talk); формат pynput: спец. клавиши в <...>


class UiConfig(_Section):
    tray: bool = True  # FR-9.6


class WebConfig(_Section):
    """Локальный веб-интерфейс (FR-10)."""

    enabled: bool = True
    host: str = "127.0.0.1"  # "0.0.0.0" — доступ из локальной сети (понадобится токен из ссылки)
    port: int = Field(default=8765, ge=1024, le=65535)
    open_browser: bool = True  # открывать панель в браузере при старте
    token_file: str = "logs/web_token.txt"  # постоянный токен доступа (создаётся при первом запуске)

    @field_validator("host")
    @classmethod
    def _check_host(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("web.host не может быть пустым")
        return v


class Config(_Section):
    app: AppConfig = Field(default_factory=AppConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    wake: WakeConfig = Field(default_factory=WakeConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    commands: CommandsConfig = Field(default_factory=CommandsConfig)
    errors: ErrorMessagesConfig = Field(default_factory=ErrorMessagesConfig)
    hotkeys: HotkeysConfig = Field(default_factory=HotkeysConfig)
    ui: UiConfig = Field(default_factory=UiConfig)
    web: WebConfig = Field(default_factory=WebConfig)


# Поля, изменение которых требует перезапуска приложения (FR-7.2).
# Всё остальное применяется на лету.
_RESTART_REQUIRED_SCALARS = (
    "audio.input_device",
    "audio.output_device",
    "wake.engine",
    "wake.model_dir",
    "stt",
    "tts.engine",
    # tts.model — не «холодный»: SileroTts сам перезагружает веса при смене модели (D-036)
    "tts.sample_rate",
    "hotkeys",
    "ui",
    "web",
    "app.log_file",
    "app.log_max_bytes",
    "app.log_backup_count",
    "app.config_reload",
    "app.config_poll_interval_s",
)

# «Мягкий» перезапуск: эти параметры применяются без перезапуска процесса —
# контроллер переоткрывает захват микрофона и звуковой поток плеера (FR-10.8).
SOFT_AUDIO_RESTART_PATHS = ("audio.input_device", "audio.output_device")


def _dig(data: dict[str, Any], dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def restart_required_changes(old: Config, new: Config) -> list[str]:
    """Список параметров, которые изменились, но применятся только после перезапуска."""
    old_d, new_d = old.model_dump(), new.model_dump()
    changed: list[str] = []
    for path in _RESTART_REQUIRED_SCALARS:
        if _dig(old_d, path) != _dig(new_d, path):
            changed.append(path)
    old_models = [(w["phrase"], w["model"]) for w in old_d["wake"]["words"]]
    new_models = [(w["phrase"], w["model"]) for w in new_d["wake"]["words"]]
    if old_models != new_models:
        changed.append("wake.words[].model")
    return changed


def split_restart_changes(changes: list[str]) -> tuple[list[str], list[str]]:
    """Делит список изменений на (аудиоустройства — применяются переоткрытием, только после перезапуска процесса)."""
    soft = [c for c in changes if c in SOFT_AUDIO_RESTART_PATHS]
    hard = [c for c in changes if c not in SOFT_AUDIO_RESTART_PATHS]
    return soft, hard


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
        lines.append(f"  - {loc}: {err.get('msg', 'ошибка')}")
    return "\n".join(lines)


_LEGACY_WAKE_PHRASE = "нейросаня"
_LEGACY_WAKE_MODEL = "neyrosanya.onnx"


def migrate_legacy_config(cfg: Config) -> list[str]:
    """D-037: авто-миграция старых дефолтов «Нейросаня» → «Саша/Саня/Санек» (идемпотентно).

    Срабатывает, только если в wake.words осталось старое слово «Нейросаня» с моделью neyrosanya.onnx;
    кастомные слова/модели не трогаются. Возвращает список изменённых путей.
    """
    legacy_word = next(
        (
            w
            for w in cfg.wake.words
            if w.phrase.strip().lower() == _LEGACY_WAKE_PHRASE
            and (w.model or "").strip().lower() == _LEGACY_WAKE_MODEL
        ),
        None,
    )
    if legacy_word is None:
        return []
    changed: list[str] = []

    # 1) Кодовые слова: «Нейросаня» (primary, 0.5) → «Саша» (sasha.onnx); старый дубль «Саша» убираем,
    #    при отсутствии добавляем «Саня» (sanya.onnx, 0.8, алиас «Сань»).
    new_words: list[WakeWordConfig] = []
    index: dict[str, int] = {}
    for w in cfg.wake.words:
        if w is legacy_word:
            item = w.model_copy(update={"phrase": "Саша", "model": "sasha.onnx"})
        else:
            item = w.model_copy()
        key = item.phrase.strip().lower()
        if key in index:
            existing = new_words[index[key]]
            if item.primary and not existing.primary:
                new_words[index[key]] = item
            continue
        index[key] = len(new_words)
        new_words.append(item)
    if "саня" not in index:
        insert_at = 1 if new_words and new_words[0].phrase.strip().lower() == "саша" else len(new_words)
        new_words.insert(
            insert_at,
            WakeWordConfig(phrase="Саня", model="sanya.onnx", threshold=0.8, aliases=["Сань"]),
        )
    cfg.wake.words = new_words
    changed.append("wake.words")

    # 2) Команды отбоя: «Нейросаня …» → «Саша …», без дублей (порядок сохраняется).
    new_abort: list[str] = []
    seen_abort: set[str] = set()
    for phrase in cfg.commands.abort:
        migrated = re.sub(r"(?i)нейросаня", "Саша", phrase)
        key = migrated.strip().lower()
        if key in seen_abort:
            continue
        seen_abort.add(key)
        new_abort.append(migrated)
    if new_abort != cfg.commands.abort:
        cfg.commands.abort = new_abort
        changed.append("commands.abort")

    # 3) Подсказка STT: старое «Нейросаня.» больше не нужно (обычные имена Whisper знает сам).
    prompt = cfg.stt.initial_prompt
    if prompt.strip().lower() in (_LEGACY_WAKE_PHRASE, f"{_LEGACY_WAKE_PHRASE}."):
        cfg.stt.initial_prompt = ""
        changed.append("stt.initial_prompt")
    elif _LEGACY_WAKE_PHRASE in prompt.lower():
        cfg.stt.initial_prompt = re.sub(r"(?i)нейросаня", "Саша", prompt)
        changed.append("stt.initial_prompt")

    # 4) Системный промпт: имя ассистента «Нейросаня» → «Саша».
    if _LEGACY_WAKE_PHRASE in cfg.llm.system_prompt.lower():
        cfg.llm.system_prompt = re.sub(r"(?i)нейросаня", "Саша", cfg.llm.system_prompt)
        changed.append("llm.system_prompt")
    return changed


def _apply_legacy_migration(cfg: Config) -> Config:
    changed = migrate_legacy_config(cfg)
    if changed:
        logger.warning(
            "Старые настройки ассистента «Нейросаня» обновлены на «Саша» (%s): кодовые слова — "
            "Саша/Саня/Санек. Сохраните настройки в панели (или TOML), чтобы записать их в config.toml.",
            ", ".join(changed),
        )
    return cfg


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Загрузить и провалидировать конфигурацию. Отсутствующий файл = все значения по умолчанию."""
    if path is None:
        data: dict[str, Any] = {}
    else:
        p = Path(path)
        if not p.exists():
            data = {}
        else:
            try:
                with p.open("rb") as f:
                    data = tomllib.load(f)
            except tomllib.TOMLDecodeError as exc:
                raise ConfigError(f"Не удалось разобрать {p}: {exc}") from exc
    try:
        return _apply_legacy_migration(Config.model_validate(data))
    except ValidationError as exc:
        where = f" ({path})" if path else ""
        raise ConfigError(f"Некорректные параметры конфигурации{where}:\n{_format_validation_error(exc)}") from exc


def parse_config_toml(text: str, *, source: str = "<text>") -> Config:
    """Разобрать и провалидировать TOML-текст конфигурации (для веб-редактора и записи из UI)."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Не удалось разобрать TOML ({source}): {exc}") from exc
    try:
        return _apply_legacy_migration(Config.model_validate(data))
    except ValidationError as exc:
        raise ConfigError(f"Некорректные параметры конфигурации ({source}):\n{_format_validation_error(exc)}") from exc


_CONFIG_FILE_HEADER = (
    "# Конфигурация голосового ассистента «Саша».\n"
    "# Файл сохранён из веб-интерфейса (или вручную). Все параметры и комментарии к ним —\n"
    "# в config.example.toml и docs/requirements.md. Секция [web] — настройки панели.\n\n"
)


def dump_config_toml(cfg: Config) -> str:
    """Сериализовать конфигурацию в TOML (все ключи явно, со значениями по умолчанию)."""
    try:
        import tomli_w  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise ConfigError("Для сохранения конфигурации нужен пакет tomli-w (uv sync)") from exc
    return _CONFIG_FILE_HEADER + tomli_w.dumps(cfg.model_dump(mode="json"))


def save_config_file(path: str | os.PathLike[str], cfg: Config) -> None:
    """Атомарно записать конфигурацию в файл (tmp + os.replace)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_config_text(p, dump_config_toml(cfg))


def write_config_text(path: str | os.PathLike[str], text: str) -> None:
    """Атомарно записать готовый текст конфигурации."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def load_or_create_token(path: str | os.PathLike[str]) -> str:
    """Постоянный токен доступа к веб-интерфейсу: читается из файла или создаётся заново."""
    p = Path(path)
    try:
        token = p.read_text(encoding="utf-8").strip()
        if token:
            return token
    except OSError:
        pass
    token = secrets.token_urlsafe(24)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(token + "\n", encoding="utf-8")
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    except OSError:
        pass
    return token


def resolve_api_key(cfg: LlmConfig) -> str:
    """FR-4.2: ключ не хардкодится — берётся из конфига или переменной окружения."""
    if cfg.api_key.strip():
        return cfg.api_key.strip()
    return os.environ.get(cfg.api_key_env, "").strip()


def api_key_source(cfg: LlmConfig) -> Literal["config", "env", "none"]:
    if cfg.api_key.strip():
        return "config"
    if os.environ.get(cfg.api_key_env, "").strip():
        return "env"
    return "none"


class ConfigBox:
    """Потокобезопасный держатель актуальной конфигурации (для hot-reload)."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()

    @property
    def cfg(self) -> Config:
        with self._lock:
            return self._cfg

    def set(self, cfg: Config) -> None:
        with self._lock:
            self._cfg = cfg

    def get(self) -> Config:
        return self.cfg


class ConfigWatcher:
    """FR-7.2: периодически проверяет mtime файла конфигурации и вызывает on_reload.

    При ошибке валидации оставляет старую конфигурацию и сообщает об ошибке через on_error.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        interval_s: float,
        on_reload: Callable[[Config], None],
        on_error: Callable[[str], None],
        logger: Any = None,
    ) -> None:
        self._path = Path(path)
        self._interval = interval_s
        self._on_reload = on_reload
        self._on_error = on_error
        self._log = logger
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stamp: tuple[int, int] | None = None

    def _current_stamp(self) -> tuple[int, int] | None:
        try:
            st = self._path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def start(self) -> None:
        self._stamp = self._current_stamp()
        self._thread = threading.Thread(target=self._run, name="config-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def sync_stamp(self) -> None:
        """Запомнить текущее состояние файла, чтобы не применять его повторно (после сохранения из UI)."""
        self._stamp = self._current_stamp()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            stamp = self._current_stamp()
            if stamp == self._stamp:
                continue
            self._stamp = stamp
            if stamp is None:
                continue
            try:
                new_cfg = load_config(self._path)
            except ConfigError as exc:
                self._on_error(str(exc))
                continue
            try:
                self._on_reload(new_cfg)
            except Exception as exc:  # noqa: BLE001 - watcher не должен падать
                self._on_error(f"Не удалось применить конфигурацию: {exc}")
