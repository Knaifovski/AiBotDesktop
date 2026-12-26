from __future__ import annotations

import pytest

from voice_assistant.textnorm import int_to_words_ru, normalize_for_tts


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "ноль"),
        (7, "семь"),
        (21, "двадцать один"),
        (100, "сто"),
        (121, "сто двадцать один"),
        (1001, "одна тысяча один"),
        (1500, "одна тысяча пятьсот"),
        (21000, "двадцать одна тысяча"),
        (1000000, "один миллион"),
        (2500000, "два миллиона пятьсот тысяч"),
    ],
)
def test_int_to_words(n, expected):
    assert int_to_words_ru(n) == expected


def test_markdown_and_links_stripped():
    assert normalize_for_tts("**Жирный** и `код`, [ссылка](https://example.com) тут") == "Жирный и код, ссылка тут"
    assert normalize_for_tts("# Заголовок\n- Первый пункт\n- Второй пункт") == "Заголовок Первый пункт Второй пункт"
    assert normalize_for_tts("1. Первое\n2. Второе") == "Первое Второе"
    assert normalize_for_tts("Смотри https://example.com/page — там всё") == "Смотри — там всё"


def test_numbers_percent_rubles():
    assert normalize_for_tts("Скидка 25% и цена 1500 ₽") == "Скидка двадцать пять процентов и цена одна тысяча пятьсот рублей"
    assert normalize_for_tts("Версия 3.5 вышла") == "Версия три запятая пять вышла"
    assert normalize_for_tts("Один 1 процент") == "Один один процент"
    assert normalize_for_tts("2 процента") == "два процента"


def test_emojis_removed():
    assert normalize_for_tts("Привет 😀🎉 мир!") == "Привет мир!"
    assert normalize_for_tts("Отлично 👍🏻, работает") == "Отлично, работает"


def test_neirosanya_pronunciation():
    assert normalize_for_tts("Нейросаня готова") == "Нейро Саня готова"
    assert normalize_for_tts("спроси у Нейросани") == "спроси у Нейро Сани"
    assert normalize_for_tts("скажу Нейросане") == "скажу Нейро Сане"


def test_whitespace_collapsed():
    assert normalize_for_tts("Привет,\n\nмир  !   Как дела ?") == "Привет, мир! Как дела?"
