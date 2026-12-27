"""Тесты восстановления Silero TTS после повреждённого файла весов (без сети и без torch)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

import voice_assistant.tts as tts_module
from voice_assistant.config import Config
from voice_assistant.tts import SileroTts, TtsError


def _cfg(model: str = "v4_ru") -> Config:
    return Config.model_validate({"tts": {"model": model}})


def _fake_torch(tmp_path: Path):
    return SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: str(tmp_path)))


def _model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "snakers4_silero-models_master" / "src" / "silero" / "model"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _make_weights(tmp_path: Path, name: str = "v4_ru.pt") -> Path:
    f = _model_dir(tmp_path) / name
    f.write_bytes(b"truncated checkpoint")
    return f


def test_default_model_is_v5_6_ru():
    assert Config().tts.model == "v5_6_ru"
    assert _cfg("v5_6_ru").tts.model == "v5_6_ru"


def test_candidates_for_v5_model_do_not_touch_other_models(tmp_path):
    _make_weights(tmp_path, "v4_ru.pt")
    v5 = _make_weights(tmp_path, "v5_6_ru.pt")
    partial = _model_dir(tmp_path) / "v5_6_ru.pt.abc.partial"
    partial.write_bytes(b"x")
    names = [p.name for p in SileroTts._corrupt_candidates(_cfg("v5_6_ru").tts, _fake_torch(tmp_path))]  # noqa: SLF001
    assert names == ["v5_6_ru.pt", "v5_6_ru.pt.abc.partial"]
    assert v5.exists()


def test_apply_falls_back_when_put_flags_unsupported():
    cfg = _cfg("v5_6_ru")  # put_accent=True, put_yo=True по умолчанию

    class Model:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def apply_tts(self, *, text, speaker, sample_rate, **kw):  # noqa: ANN001, ANN003, ARG002
            self.calls.append(dict(kw))
            if kw:
                raise TypeError("put_accent/put_yo не поддерживаются")
            return [0.1, 0.2]

    model = Model()
    out = SileroTts._apply(model, "привет", cfg.tts)  # noqa: SLF001
    assert list(out) == [0.1, 0.2]
    # v5-подобная сигнатура: сначала с флагами, затем без put_accent, затем без ничего
    assert model.calls == [{"put_accent": True, "put_yo": True}, {"put_yo": True}, {}]


def test_model_switches_on_the_fly_without_restart(tmp_path, monkeypatch):
    cfg = _cfg("v4_ru")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(tmp_path))
    loaded: list[str] = []

    class Model:
        def __init__(self, key: str) -> None:
            self.key = key

        def apply_tts(self, *, text, speaker, sample_rate, **kw):  # noqa: ANN001, ANN003, ARG002
            return [0.1]

    def fake_load(torch_module, model):  # noqa: ANN001, ARG001
        loaded.append(model)
        return (Model(model), "example")

    monkeypatch.setattr(tts_module, "_hub_load_silero", fake_load)
    tts = SileroTts(lambda: cfg)
    out, sr = tts.synthesize("раз")
    assert out.tolist() == pytest.approx([0.1]) and sr == cfg.tts.sample_rate
    assert loaded == ["v4_ru"]
    # как при hot-reload конфига из панели: модель меняется — веса перезагружаются без перезапуска
    cfg.tts.model = "v5_6_ru"
    tts.synthesize("два")
    assert loaded == ["v4_ru", "v5_6_ru"]
    # повторный синтез той же модели веса не перезагружает
    tts.synthesize("три")
    assert loaded == ["v4_ru", "v5_6_ru"]


def test_corrupt_checkpoint_error_markers():
    real = RuntimeError(
        "PytorchStreamReader failed reading zip archive: failed finding central directory. "
        "This is an internal miniz error. If you are seeing this error, there is a high likelihood "
        "that your checkpoint file is corrupted."
    )
    assert SileroTts._is_corrupt_checkpoint_error(real)  # noqa: SLF001
    assert SileroTts._is_corrupt_checkpoint_error(RuntimeError("Invalid serialization data for a script module"))  # noqa: SLF001
    assert not SileroTts._is_corrupt_checkpoint_error(RuntimeError("HTTP Error 404: Not Found"))  # noqa: SLF001


def test_candidates_prefer_target_model_and_include_partials(tmp_path):
    _make_weights(tmp_path, "v4_ru.pt")
    _make_weights(tmp_path, "v3_ru.pt")
    partial = _model_dir(tmp_path) / "v4_ru.pt.deadbeef.partial"
    partial.write_bytes(b"x")
    names = [p.name for p in SileroTts._corrupt_candidates(_cfg().tts, _fake_torch(tmp_path))]  # noqa: SLF001
    assert names == ["v4_ru.pt", "v4_ru.pt.deadbeef.partial"]


def test_load_redownloads_after_corrupt_checkpoint(tmp_path, monkeypatch):
    cfg = _cfg()
    corrupt = _make_weights(tmp_path, "v4_ru.pt")
    other = _make_weights(tmp_path, "v3_ru.pt")
    partial = _model_dir(tmp_path) / "v4_ru.pt.abc.partial"
    partial.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(tmp_path))
    calls: list[str] = []

    def fake_load(torch_module, model):  # noqa: ANN001, ARG001
        calls.append(model)
        if len(calls) == 1:
            raise RuntimeError(
                "PytorchStreamReader failed reading zip archive: failed finding central directory"
            )
        # перед повторной загрузкой повреждённые файлы целевой модели удалены, чужие — не тронуты
        assert not corrupt.exists() and not partial.exists()
        assert other.exists()
        return ("MODEL", "example")

    monkeypatch.setattr(tts_module, "_hub_load_silero", fake_load)
    tts = SileroTts(lambda: cfg)
    model = tts._load(cfg.tts)  # noqa: SLF001
    assert model == "MODEL"
    assert calls == ["v4_ru", "v4_ru"]
    assert tts._model == "MODEL" and tts._model_key == "v4_ru"  # noqa: SLF001


def test_load_friendly_error_when_redownload_fails(tmp_path, monkeypatch):
    cfg = _cfg()
    corrupt = _make_weights(tmp_path, "v4_ru.pt")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(tmp_path))
    calls: list[str] = []

    def fake_load(torch_module, model):  # noqa: ANN001, ARG001
        calls.append(model)
        _make_weights(tmp_path, "v4_ru.pt")  # «недокачали» снова
        raise RuntimeError("PytorchStreamReader failed reading zip archive: failed finding central directory")

    monkeypatch.setattr(tts_module, "_hub_load_silero", fake_load)
    tts = SileroTts(lambda: cfg)
    with pytest.raises(TtsError) as ei:
        tts._load(cfg.tts)  # noqa: SLF001
    assert len(calls) == 2
    assert "Не удалось заново скачать модель Silero TTS" in str(ei.value)
    assert str(corrupt) in str(ei.value) or "v4_ru.pt" in str(ei.value)


def test_load_does_not_retry_on_unrelated_errors(tmp_path, monkeypatch):
    cfg = _cfg()
    _make_weights(tmp_path, "v4_ru.pt")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(tmp_path))
    calls: list[str] = []

    def fake_load(torch_module, model):  # noqa: ANN001, ARG001
        calls.append(model)
        raise RuntimeError("HTTP Error 503: Service Unavailable")

    monkeypatch.setattr(tts_module, "_hub_load_silero", fake_load)
    tts = SileroTts(lambda: cfg)
    with pytest.raises(RuntimeError):
        tts._load(cfg.tts)  # noqa: SLF001
    assert len(calls) == 1
    assert (tmp_path / "snakers4_silero-models_master" / "src" / "silero" / "model" / "v4_ru.pt").exists()


def test_synthesize_wraps_load_errors_into_tts_error(tmp_path, monkeypatch):
    cfg = _cfg()
    _make_weights(tmp_path, "v4_ru.pt")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(tmp_path))

    def fake_load(torch_module, model):  # noqa: ANN001, ARG001
        raise RuntimeError("PytorchStreamReader failed reading zip archive: failed finding central directory")

    monkeypatch.setattr(tts_module, "_hub_load_silero", fake_load)
    tts = SileroTts(lambda: cfg)
    with pytest.raises(TtsError) as ei:
        tts.synthesize("привет")
    assert "Не удалось заново скачать модель Silero TTS" in str(ei.value)
