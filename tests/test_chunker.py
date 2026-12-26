from __future__ import annotations

from voice_assistant.chunker import SentenceChunker


def test_first_chunk_splits_fast():
    c = SentenceChunker(min_chars=40, max_chars=240)
    assert c.feed("Привет") == []
    assert c.feed(", мир! ") == ["Привет, мир!"]
    assert c.flush() == []


def test_short_sentences_accumulate_after_first():
    c = SentenceChunker(min_chars=40, max_chars=240)
    first = c.feed("Первое предложение достаточно длинное, чтобы не считаться коротким. ")
    assert first == ["Первое предложение достаточно длинное, чтобы не считаться коротким."]
    assert c.feed("Да. ") == []
    out = c.feed("И ещё немного текста, чтобы набрать минимум символов. ")
    assert out == ["Да. И ещё немного текста, чтобы набрать минимум символов."]


def test_flush_returns_tail():
    c = SentenceChunker(min_chars=10, max_chars=100)
    assert c.feed("Незаконченная мысль без точки") == []
    assert c.flush() == ["Незаконченная мысль без точки"]
    assert c.flush() == []


def test_newline_is_boundary():
    c = SentenceChunker(min_chars=5, max_chars=100)
    assert c.feed("Первая строка\nВторая") == ["Первая строка"]
    assert c.flush() == ["Вторая"]


def test_max_chars_hard_split_without_punctuation():
    c = SentenceChunker(min_chars=10, max_chars=40)
    c._first = False  # эмулируем, что первый кусок уже отдан
    out = c.feed("а" * 100)
    assert [len(p) for p in out] == [40, 40]
    assert c.flush() == ["а" * 20]


def test_max_chars_prefers_word_boundary():
    c = SentenceChunker(min_chars=10, max_chars=40)
    c._first = False
    text = "слово " * 20  # 120 символов
    out = c.feed(text)
    assert out
    assert all(len(p) <= 40 for p in out)
    tail = c.flush()
    assert all(len(p) <= 40 for p in tail)
    joined = " ".join(out + tail)
    assert joined.split() == text.split()


def test_sentence_boundary_beyond_max():
    c = SentenceChunker(min_chars=10, max_chars=30)
    c._first = False
    text = "Первое длинное предложение тут. " + "хвост хвост"
    out = c.feed(text)
    assert all(len(p) <= 30 for p in out[:-1])
    joined = " ".join(out + c.flush())
    assert joined == text.strip()
