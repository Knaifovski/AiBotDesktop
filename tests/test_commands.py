from __future__ import annotations

import pytest

from voice_assistant.commands import (
    CommandMatcher,
    clean_command_text,
    normalize_text,
    phrase_similarity,
)
from voice_assistant.config import CommandsConfig

WAKE = ["Нейросаня", "Саша", "Санек"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Нейросаня, СТОП!", "нейросаня стоп"),
        ("Санёк   хватит", "санек хватит"),
        ("новый разговор…", "новый разговор"),
        ("", ""),
    ],
)
def test_normalize_text(text, expected):
    assert normalize_text(text) == expected


def test_phrase_similarity_basics():
    assert phrase_similarity("Нейросаня стоп", "Нейросаня, стоп!") == 1.0
    assert phrase_similarity("Нейросаня стоп", "Нейросаня стоп пожалуйста") >= 0.8
    assert phrase_similarity("нейросаня стоп", "стоп") < 0.8
    assert phrase_similarity("новый разговор", "расскажи про новый разговор") < 0.8
    assert phrase_similarity("новый разговор", "новый разговор") == 1.0


def test_fuzzy_tolerance():
    # STT может расслышать «Нейросаня» как «Нейро Саня» или с искажением
    assert phrase_similarity("Нейросаня стоп", "Нейро Саня стоп") >= 0.8
    assert phrase_similarity("Санек стой", "Саня стой") >= 0.8


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Нейросаня, какая погода?", "какая погода?"),
        ("Санек включи свет", "включи свет"),
        ("Нейросаня", ""),
        ("Нейросаня,", ""),
        ("Нейро Саня, который час?", "который час?"),
        ("Саша, расскажи анекдот", "расскажи анекдот"),
        ("просто команда", "просто команда"),
    ],
)
def test_clean_command_text(text, expected):
    assert clean_command_text(text, WAKE) == expected


def test_abort_matching():
    m = CommandMatcher(CommandsConfig())
    assert m.match_abort("Нейросаня, стоп!", wake_triggered=True) == "Нейросаня стоп"
    assert m.match_abort("Нейросаня отбой", wake_triggered=True) == "Нейросаня отбой"
    assert m.match_abort("Саня стой", wake_triggered=True) == "Саня стой"
    assert m.match_abort("стоп", wake_triggered=True) == "стоп"
    assert m.match_abort("Хватит, пожалуйста", wake_triggered=True) == "хватит"
    # без кодового слова и с выключенным allow_bare_stop — не срабатывает
    assert m.match_abort("стоп", wake_triggered=False) is None
    # длинная фраза со словом «стоп» — не отбой
    assert m.match_abort("расскажи про стоп-кран", wake_triggered=True) is None


def test_bare_stop_option():
    m = CommandMatcher(CommandsConfig(allow_bare_stop=True))
    assert m.match_abort("стоп", wake_triggered=False) == "стоп"
    assert m.match_abort("замолчи", wake_triggered=False) == "замолчи"


def test_new_session_matching():
    m = CommandMatcher(CommandsConfig())
    assert m.match_new_session("новый разговор") == "новый разговор"
    assert m.match_new_session("Начни новый разговор, пожалуйста") is not None
    assert m.match_new_session("сбрось контекст") is not None
    assert m.match_new_session("расскажи про новый разговор") is None
    assert m.match_new_session("какая погода") is None
