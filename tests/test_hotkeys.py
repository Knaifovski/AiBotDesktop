"""Тесты нормализации горячих клавиш (без pynput и ОС-зависимых бэкендов)."""

from __future__ import annotations

from voice_assistant.config import Config
from voice_assistant.ui.hotkeys import normalize_hotkey


def test_default_listen_hotkey_is_in_pynput_format():
    cfg = Config()
    assert cfg.hotkeys.listen == "<ctrl>+<alt>+<space>"
    # все дефолтные комбинации уже в формате pynput (спец. клавиши в угловых скобках)
    for combo in (cfg.hotkeys.listen, cfg.hotkeys.toggle_mute, cfg.hotkeys.reset_session, cfg.hotkeys.abort):
        assert normalize_hotkey(combo) == combo


def test_normalize_hotkey_wraps_bare_special_key_names():
    # старые конфиги с «space» без скобок pynput не мог разобрать (ValueError → все хоткеи отключались)
    assert normalize_hotkey("<ctrl>+<alt>+space") == "<ctrl>+<alt>+<space>"
    assert normalize_hotkey("<Ctrl>+<Alt>+<Space>") == "<ctrl>+<alt>+<space>"
    assert normalize_hotkey(" ctrl + alt + tab ") == "<ctrl>+<alt>+<tab>"
    assert normalize_hotkey("<ctrl>+<alt>+f5") == "<ctrl>+<alt>+<f5>"
    assert normalize_hotkey("<ctrl>+<alt>+m") == "<ctrl>+<alt>+m"
    assert normalize_hotkey("<ctrl>+<shift>+M") == "<ctrl>+<shift>+m"
