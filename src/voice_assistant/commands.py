"""Распознавание служебных команд в тексте STT: отбой/прерывание, сброс сессии, очистка от кодовых слов.

Сравнение нечёткое (fuzzy): STT может расслышать «Санёк» как «Саня», «Нейросаня» как «нейро Саня» и т.п.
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
    # «нейро» ⊂ «нейросаня» (STT может разбить кодовое слово на два токена)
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
    убрать «Нейросаня», даже если STT написал его в два слова («Нейро Саня»).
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
    """Текст команды без кодовых слов («Нейросаня, какая погода?» → «какая погода?»)."""
    return strip_phrases(text, wake_phrases, threshold)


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
            # «Саня стой» выигрывает у «Нейросаня стой» для текста «Саня стой»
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
