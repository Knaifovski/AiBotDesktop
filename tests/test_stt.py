"""Мелкие тесты модуля STT (без загрузки моделей)."""

from __future__ import annotations

import sys

from voice_assistant.stt import register_nvidia_dll_dirs


def test_register_nvidia_dll_dirs_is_noop_on_non_windows():
    if sys.platform == "win32":
        return  # на Windows проверится на целевом ПК (см. docs/m0-checklist.md)
    before = dict(**__import__("os").environ)
    register_nvidia_dll_dirs()
    assert __import__("os").environ.get("PATH") == before.get("PATH")
