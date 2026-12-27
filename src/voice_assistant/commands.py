"""Распознавание служебных команд в тексте STT: отбой/прерывание, сброс сессии, очистка от кодовых слов.

Сравнение нечёткое (fuzzy): STT может расслышать «Санёк» как «Саня», «Саша» как «Саш» и т.п.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .config import CommandsConfig

_PUNCT_RE = re.compile(r"[^\w\s-]+", re.UNICODE)
_DASH_RE = re.compile(r"(?<!\w)-|-(?!\w)")

# Служебные слова, которые могут «прилипнуть» к коротким командам.
_MAX_STOP_WORD_TOKENS = 3


def normalize_text(text: str) -> str:
    """Нижний регистр, ё→е, без пунктуации, одиночные пробелы."""
    t = text.lower().replace("ё", "е")
    t = _PUNCT_RE.sub(" ", t)
    t = _DASH_RE.sub(" ", t)
    return " ".join(t.split())


def _norm_token(token: str) -> str:
    return normalize_text(token)


def _token_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    # «саша» ⊂ «сашенька» (STT может разбить кодовое слово на два токена)
    if min(len(a), len(b)) >= 4 and (a in b or b in a):
        return 0.9
    return SequenceMatcher(None, a, b).ratio()


def _coverage(src: list[str], dst: list[str]) -> float:
    """Доля токенов src, которым нашлось нечёткое соответствие в dst."""
    if not src:
        return 0.0
    covered = 0
    for tok in src:
        best = max((_token_similarity(tok, other) for other in dst), default=0.0)
        if best >= 0.8:
            covered += 1
    return covered / len(src)


def phrase_similarity(phrase: str, text: str) -> float:
    """Насколько текст похож на фразу-команду (0..1).

    Учитывает:
      - точное совпадение после нормализации;
      - взаимное покрытие токенов (гармоническое среднее): все слова фразы должны
        найтись в тексте, и наоборот — иначе «расскажи про новый разговор» ложно
        совпало бы с командой «новый разговор»;
      - посимвольное сходство SequenceMatcher.
    """
    pn, tn = normalize_text(phrase), normalize_text(text)
    if not pn or not tn:
        return 0.0
    if pn == tn:
        return 1.0
    p_tokens, t_tokens = pn.split(), tn.split()
    p_cov, t_cov = _coverage(p_tokens, t_tokens), _coverage(t_tokens, p_tokens)
    cov_score = 0.0 if p_cov == 0 or t_cov == 0 else 2 * p_cov * t_cov / (p_cov + t_cov)
    ratio = SequenceMatcher(None, pn, tn).ratio()
    return max(cov_score, ratio)


def _concat_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    if min(len(a), len(b)) >= 4 and (a in b or b in a):
        return 0.85
    return SequenceMatcher(None, a, b).ratio()


def strip_phrases(text: str, phrases: list[str], threshold: float = 0.8) -> str:
    """Удаляет из текста вхождения фраз (например, кодовых слов), сохраняя остальные слова.

    Окно из одного и более токенов склеивается и сравнивается с фразой: это позволяет
    убрать «Саня», даже если STT написал его в два слова («Сан Я»).
    """
    tokens = text.split()
    if not tokens:
        return ""
    norm_tokens = [_norm_token(t) for t in tokens]
    remove: set[int] = set()
    for phrase in phrases:
        p_norm = normalize_text(phrase)
        p_compact = p_norm.replace(" ", "")
        if not p_compact:
            continue
        max_window = len(p_norm.split()) + 1
        for i in range(len(tokens)):
            if i in remove:
                continue
            matched = False
            for k in range(1, max_window + 1):
                if i + k > len(tokens) or any(j in remove for j in range(i, i + k)):
                    break
                window = "".join(norm_tokens[i : i + k])
                if window and _concat_similarity(p_compact, window) >= threshold:
                    remove.update(range(i, i + k))
                    matched = True
                    break
            if matched:
                continue
    kept = [t for i, t in enumerate(tokens) if i not in remove]
    # сохраняем пунктуацию в конце команды («какая погода?»), чистим только начало
    return " ".join(kept).lstrip(" \t,.;:!?-—–…()\"'«»").strip()


def clean_command_text(text: str, wake_phrases: list[str], threshold: float = 0.8) -> str:
    """Текст команды без кодовых слов («Саша, какая погода?» → «какая погода?»)."""
    return strip_phrases(text, wake_phrases, threshold)


# Короткие вводные слова, которые могут стоять перед кодовым словом: «Эй, Саша, …»
_WAKE_LEADING_FILLERS = {"эй", "слушай", "а", "ну", "окей", "ок", "привет"}


def _plain_ratio(a: str, b: str) -> float:
    """Схожесть склеенных строк без пробелов (без бонуса за подстроку: «Саня» ≠ «Санки»)."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


_VOWELS_AND_SIGNS = frozenset("аеёиоуыэюяйьъ")


def _consonant_skeleton(compact: str) -> str:
    """Согласный скелет слова: «нейросаня» и «ниросания» → «нрсн» (устойчиво к гласным у Whisper)."""
    return "".join(ch for ch in compact if ch not in _VOWELS_AND_SIGNS)


def _wake_similarity(compact_phrase: str, window: str) -> float:
    """Схожесть «услышано ↔ кодовое слово»: обычная + по согласному скелету (с весом 0.9).

    Скелет помогает длинным словам («Нейросаня» ↔ «ниросания»: обычная 0.78, скелет «нрсн» = «нрсн» → 0.9),
    но для коротких имён («саня», «саша», «санек») он даёт ложные совпадения («санки» ↔ «санек» = «снк»),
    поэтому применяется только при ≥ 4 согласных в кодовом слове (D-037).
    """
    plain = _plain_ratio(compact_phrase, window)
    sk_phrase, sk_window = _consonant_skeleton(compact_phrase), _consonant_skeleton(window)
    if len(sk_phrase) >= 4 and len(sk_window) >= 4:
        return max(plain, 0.9 * SequenceMatcher(None, sk_phrase, sk_window).ratio())
    return plain


def wake_word_match(text: str, wake_phrases: list[str], threshold: float = 0.82) -> tuple[str | None, str]:
    """Найти кодовое слово в начале распознанной фразы (для активации через STT, FR-1.12).

    Сравнение нечёткое по склеенным словам: «Саша, какая погода?» и «Санёк, какая погода?» совпадают
    точно, «Саш» ↔ «Саша» ≈ 0.86, а «каша», «Маша», «санки» не совпадают (D-037). Допускается вводное
    слово перед кодовым («Эй, Саша, …»), но не произвольный текст перед ним.

    Возвращает (кодовое слово | None, остаток фразы — готовую команду).
    """
    tokens = text.split()
    if not tokens or not wake_phrases:
        return None, text
    norm = [_norm_token(t) for t in tokens]
    compact_phrases = []
    for phrase in wake_phrases:
        compact = normalize_text(phrase).replace(" ", "")
        if compact:
            compact_phrases.append((phrase, compact))
    if not compact_phrases:
        return None, text
    best: tuple[float, str, int, int] | None = None
    for start in range(0, min(3, len(tokens))):
        if start > 0 and any(norm[i] not in _WAKE_LEADING_FILLERS for i in range(start)):
            break
        for k in range(1, 4):
            if start + k > len(tokens):
                break
            window = "".join(norm[start : start + k])
            if not window:
                continue
            for phrase, compact in compact_phrases:
                ratio = _wake_similarity(compact, window)
                if ratio >= threshold and (best is None or ratio > best[0]):
                    best = (ratio, phrase, start, k)
    if best is None:
        return None, text
    _, phrase, start, k = best
    # перед кодовым словом могут быть только вводные слова («Эй, …») — в команду они не идут
    rest = " ".join(tokens[start + k :]).strip()
    return phrase, rest


class CommandMatcher:
    """Сопоставление распознанного текста со списками команд из конфига."""

    def __init__(self, cfg: CommandsConfig) -> None:
        self._cfg = cfg

    def update(self, cfg: CommandsConfig) -> None:
        self._cfg = cfg

    def _best(self, text: str, phrases: list[str]) -> tuple[str | None, float]:
        best: str | None = None
        best_key: tuple[float, int] = (0.0, 0)
        text_len = len(normalize_text(text))
        for phrase in phrases:
            score = phrase_similarity(phrase, text)
            # при равном сходстве предпочитаем более точную (короткую) фразу:
            # «Саня стой» выигрывает у «Саша стой» для текста «Саня стой»
            key = (score, -abs(len(normalize_text(phrase)) - text_len))
            if key > best_key:
                best, best_key = phrase, key
        return best, best_key[0]

    def match_abort(self, text: str, *, wake_triggered: bool) -> str | None:
        """Команда отбоя/прерывания.

        wake_triggered=True — текст распознан сразу после срабатывания кодового слова
        (или в обычной команде): тогда допустимы и короткие стоп-слова («стоп», «хватит»).
        wake_triggered=False — «голый» стоп без кодового слова (только при allow_bare_stop).
        """
        threshold = self._cfg.fuzzy_threshold
        phrase, score = self._best(text, self._cfg.abort)
        if phrase is not None and score + 1e-9 >= threshold:
            return phrase
        if wake_triggered or self._cfg.allow_bare_stop:
            tokens = normalize_text(text).split()
            if len(tokens) <= _MAX_STOP_WORD_TOKENS:
                # стоп-слово в начале короткой фразы: «стоп», «хватит, пожалуйста», «замолчи уже»
                for word in self._cfg.stop_words:
                    w_tokens = normalize_text(word).split()
                    if w_tokens and len(tokens) >= len(w_tokens) and all(
                        _token_similarity(w_tokens[i], tokens[i]) >= threshold for i in range(len(w_tokens))
                    ):
                        return word
                word, w_score = self._best(text, self._cfg.stop_words)
                if word is not None and w_score + 1e-9 >= threshold:
                    return word
        return None

    def match_new_session(self, text: str) -> str | None:
        threshold = self._cfg.fuzzy_threshold
        phrase, score = self._best(text, self._cfg.new_session)
        if phrase is not None and score + 1e-9 >= threshold:
            return phrase
        return None
