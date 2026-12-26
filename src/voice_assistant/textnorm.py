"""Подготовка текста ответа LLM к синтезу речи (Silero TTS): чистка markdown, числа, эмодзи."""

from __future__ import annotations

import re
import unicodedata

_NEIROSANYA_RE = re.compile(r"(?i)нейросан([яюией])")
_NUMBER_RE = re.compile(r"(\d+(?:[.,]\d+)?)(?:\s*(%|₽))?")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n?")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*")
_QUOTE_RE = re.compile(r"^\s*>\s?")
_BULLET_RE = re.compile(r"^\s*[-*•—–]\s+")
_NUMBERED_LIST_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")
_WORD_BOUNDARY_UNDERSCORE_RE = re.compile(r"(?<!\w)_|_(?!\w)")

_UNITS_M = ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_UNITS_F = ["ноль", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_TEENS = [
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
    "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
]
_TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
_HUNDREDS = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]


def _plural(n: int, forms: tuple[str, str, str]) -> str:
    """forms = (1, 2-4, 5+)."""
    n = abs(n) % 100
    if 11 <= n <= 14:
        return forms[2]
    n %= 10
    if n == 1:
        return forms[0]
    if 2 <= n <= 4:
        return forms[1]
    return forms[2]


def _three_digits(n: int, feminine: bool) -> list[str]:
    """0..999 → список слов (без нуля в начале)."""
    words: list[str] = []
    if n == 0:
        return words
    hundreds, rest = divmod(n, 100)
    if hundreds:
        words.append(_HUNDREDS[hundreds])
    if 10 <= rest <= 19:
        words.append(_TEENS[rest - 10])
    else:
        tens, units = divmod(rest, 10)
        if tens:
            words.append(_TENS[tens])
        if units:
            words.append((_UNITS_F if feminine else _UNITS_M)[units])
    return words


def int_to_words_ru(n: int, *, feminine: bool = False) -> str:
    """Целое 0..999_999_999 прописью (количественная форма)."""
    if n < 0:
        return "минус " + int_to_words_ru(-n, feminine=feminine)
    if n == 0:
        return "ноль"
    if n > 999_999_999:
        return str(n)
    words: list[str] = []
    millions, rem = divmod(n, 1_000_000)
    thousands, units = divmod(rem, 1000)
    if millions:
        words += _three_digits(millions, feminine=False)
        words.append(_plural(millions, ("миллион", "миллиона", "миллионов")))
    if thousands:
        words += _three_digits(thousands, feminine=True)
        words.append(_plural(thousands, ("тысяча", "тысячи", "тысяч")))
    if units:
        words += _three_digits(units, feminine=feminine)
    return " ".join(words)


def _number_to_words(raw: str, suffix: str | None) -> str:
    normalized = raw.replace(",", ".")
    try:
        if "." in normalized or "," in raw:
            int_part_s, frac_part = normalized.split(".", 1)
            int_part = int(int_part_s) if int_part_s else 0
            words = f"{int_to_words_ru(int_part)} запятая {int_to_words_ru(int(frac_part))}"
            if suffix == "%":
                words += " процента"
            elif suffix == "₽":
                words += " рубля"
            return words
        value = int(normalized)
    except ValueError:
        return raw
    words = int_to_words_ru(value)
    if suffix == "%":
        words += " " + _plural(value, ("процент", "процента", "процентов"))
    elif suffix == "₽":
        words += " " + _plural(value, ("рубль", "рубля", "рублей"))
    return words


def _is_speakable_char(ch: str) -> bool:
    if ch.isspace():
        return True
    if ch in "+=-*/":
        return False
    cat = unicodedata.category(ch)
    return cat[0] in ("L", "N", "P", "Z")


def normalize_for_tts(text: str) -> str:
    """Текст ответа LLM → текст, пригодный для озвучки."""
    t = _CODE_FENCE_RE.sub("", text)
    t = t.replace("`", "")
    t = _LINK_RE.sub(r"\1", t)
    t = _BARE_URL_RE.sub("", t)

    lines: list[str] = []
    for line in t.split("\n"):
        line = _HEADING_RE.sub("", line)
        line = _QUOTE_RE.sub("", line)
        line = _BULLET_RE.sub("", line)
        line = _NUMBERED_LIST_RE.sub("", line)
        lines.append(line)
    t = " ".join(lines)
    t = t.replace("**", "").replace("__", "").replace("*", "")
    t = _WORD_BOUNDARY_UNDERSCORE_RE.sub("", t)

    t = _NEIROSANYA_RE.sub(lambda m: "Нейро Сан" + m.group(1), t)
    t = _NUMBER_RE.sub(lambda m: _number_to_words(m.group(1), m.group(2)), t)

    t = "".join(ch for ch in t if _is_speakable_char(ch))
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return t.strip()
