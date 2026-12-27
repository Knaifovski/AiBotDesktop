from __future__ import annotations

import pytest

from voice_assistant.commands import (
    CommandMatcher,
    clean_command_text,
    normalize_text,
    phrase_similarity,
)
from voice_assistant.config import CommandsConfig

WAKE = ["Саша", "Саня", "Сань", "Санек"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Саша, СТОП!", "саша стоп"),
        ("Санёк   хватит", "санек хватит"),
        ("новый разговор…", "новый разговор"),
        ("", ""),
    ],
)
def test_normalize_text(text, expected):
    assert normalize_text(text) == expected


def test_phrase_similarity_basics():
    assert phrase_similarity("Саша стоп", "Саша, стоп!") == 1.0
    assert phrase_similarity("Саша стоп", "Саша стоп пожалуйста") >= 0.8
    assert phrase_similarity("саша стоп", "стоп") < 0.8
    assert phrase_similarity("новый разговор", "расскажи про новый разговор") < 0.8
    assert phrase_similarity("новый разговор", "новый разговор") == 1.0


def test_fuzzy_tolerance():
    # STT может расслышать «Саша» как «Саш», «Санек» как «Саня»
    assert phrase_similarity("Саша стоп", "Саш, стоп") >= 0.8
    assert phrase_similarity("Санек стой", "Саня стой") >= 0.8


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Саша, какая погода?", "какая погода?"),
        ("Саня, который час?", "который час?"),
        ("Сань, включи свет", "включи свет"),
        ("Санек включи свет", "включи свет"),
        ("Санёк, привет", "привет"),
        ("Саша", ""),
        ("Саша,", ""),
        ("Саша, расскажи анекдот", "расскажи анекдот"),
        ("просто команда", "просто команда"),
        # имя в середине/в другом падеже не вырезается
        ("расскажи про Сашу", "расскажи про Сашу"),
        ("расскажи про Саню", "расскажи про Саню"),
    ],
)
def test_clean_command_text(text, expected):
    assert clean_command_text(text, WAKE) == expected


def test_abort_matching():
    m = CommandMatcher(CommandsConfig())
    assert m.match_abort("Саша, стоп!", wake_triggered=True) == "Саша стоп"
    assert m.match_abort("Саша отбой", wake_triggered=True) == "Саша отбой"
    assert m.match_abort("Саня стой", wake_triggered=True) == "Саня стой"
    assert m.match_abort("Санек стоп", wake_triggered=True) == "Санек стоп"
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
