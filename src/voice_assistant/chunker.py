"""Разбиение потокового текста LLM на сегменты для TTS (FR-5.4, FR-5.7)."""

from __future__ import annotations

import re

_SENTENCE_END_RE = re.compile(r"[.!?…]+(?=\s)")


class SentenceChunker:
    """Накапливает дельты текста и выдаёт готовые для синтеза куски.

    Правила:
      - первый кусок отдаётся по первой границе предложения (быстрый старт озвучки);
      - дальше предложение отдаётся, когда его длина >= min_chars;
      - кусок никогда не длиннее max_chars: при переполнении режем по последней
        границе предложения / переводу строки / пробелу / жёстко;
      - перевод строки — тоже граница.
    """

    def __init__(self, min_chars: int = 40, max_chars: int = 240) -> None:
        if min_chars < 1:
            raise ValueError("min_chars должен быть >= 1")
        if max_chars < min_chars:
            raise ValueError("max_chars должен быть >= min_chars")
        self._min = min_chars
        self._max = max_chars
        self._buf = ""
        self._first = True

    def feed(self, delta: str) -> list[str]:
        if delta:
            self._buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece = self._buf[:cut].strip()
            self._buf = self._buf[cut:].lstrip()
            if piece:
                out.append(piece)
                self._first = False
        return out

    def flush(self) -> list[str]:
        piece = self._buf.strip()
        self._buf = ""
        if piece:
            self._first = False
            return [piece]
        return []

    # --- внутреннее ---

    def _find_cut(self) -> int | None:
        buf = self._buf
        if not buf:
            return None
        need = 1 if self._first else self._min
        window = buf[: self._max]

        # 1. Границы предложений/строк, попадающие в [need, max].
        best: int | None = None
        for m in _SENTENCE_END_RE.finditer(window):
            if m.end() >= need:
                best = m.end()
                break
        nl = window.find("\n")
        if nl != -1 and nl >= need and (best is None or nl < best):
            best = nl
        if best is not None:
            return best

        # 2. Переполнение буфера — режем в пределах max.
        if len(buf) >= self._max:
            ends = [m.end() for m in _SENTENCE_END_RE.finditer(window)]
            if ends:
                return ends[-1]
            nl2 = window.rfind("\n")
            if nl2 > 0:
                return nl2
            sp = window.rfind(" ")
            if sp > 0:
                return sp
            return self._max
        return None
