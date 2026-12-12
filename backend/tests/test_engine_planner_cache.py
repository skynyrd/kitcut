"""The on-disk features cache (engine/cache.py)."""
import os

import numpy as np
import pytest

from app import storage
from app.engine import audio_io, cache
from app.engine import features as F
from tests.engine_synth import speech_scene


@pytest.fixture()
def wav(tmp_path):
    sc = speech_scene(2, -60.0, duration=6.0)
    path = tmp_path / "audio.wav"
    audio_io.write_wav(path, sc.x, sc.sr)
    return path


def same(a: F.Features, b: F.Features) -> bool:
    return (a.sr == b.sr and a.hop_s == b.hop_s and a.speech_db == b.speech_db and a.duration == b.duration
            and all(np.array_equal(getattr(a, k), getattr(b, k)) for k in cache._ARRAYS))


def test_first_call_analyses_and_stores(wav):
    f, x = cache.features_for_path(wav)
    assert cache.cache_path(wav).exists()
    assert x.dtype == np.float32 and x.ndim == 1
    ref = F.analyze(audio_io.read_wav(wav)[0], f.sr)
    assert same(f, ref)


def test_second_call_reads_the_cache(wav, monkeypatch):
    f1, _ = cache.features_for_path(wav)

    def boom(*a, **k):
        raise AssertionError("analysed again")

    monkeypatch.setattr(cache, "analyze", boom)
    f2, x2 = cache.features_for_path(wav)
    assert same(f1, f2)
    assert x2.size == round(f2.duration * f2.sr)


def test_a_changed_file_is_analysed_again(wav):
    f1, _ = cache.features_for_path(wav)
    x, sr = audio_io.read_wav(wav)
    audio_io.write_wav(wav, x[: x.size // 2], sr)
    st = os.stat(wav)
    os.utime(wav, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # a new modification time for sure
    f2, x2 = cache.features_for_path(wav)
    assert f2.duration == pytest.approx(f1.duration / 2, abs=0.01)
    assert x2.size == x.size // 2


def test_a_new_analysis_version_is_analysed_again(wav, monkeypatch):
    cache.features_for_path(wav)
    calls = []
    real = cache.analyze
    monkeypatch.setattr(cache, "analyze", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(cache, "ANALYSIS_VERSION", cache.ANALYSIS_VERSION + 1)
    cache.features_for_path(wav)
    assert calls == [1]
    cache.features_for_path(wav)
    assert calls == [1]  # and stored under the new version


def test_a_broken_cache_file_is_replaced(wav):
    f1, _ = cache.features_for_path(wav)
    cache.cache_path(wav).write_bytes(b"not a zip file")
    f2, _ = cache.features_for_path(wav)
    assert same(f1, f2)
    assert np.load(cache.cache_path(wav))["fingerprint"].size == 4


def test_features_for_a_project(tmp_path, wav, monkeypatch):
    monkeypatch.setattr(storage, "MEDIA_DIR", tmp_path / "media")
    d = storage.project_dir("p1")
    d.mkdir(parents=True)
    os.replace(wav, storage.audio_path("p1"))
    f, x = cache.features_for("p1")
    assert cache.cache_path(storage.audio_path("p1")).exists()
    assert f.duration == pytest.approx(6.0, abs=0.01)
    assert x.size == 6 * 16000
