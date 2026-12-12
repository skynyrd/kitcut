"""On-disk cache of a clip's audio features (``features.analyze``).

Analysing a clip takes about 0.15 s per minute of audio; planning must be cheap
to repeat (every change of a cut or a setting), so the features are stored
next to the clip's ``audio.wav`` as ``audio.features.npz``. The cache is valid
while the WAV file has the same size and modification time and the analysis
has the same version (``ANALYSIS_VERSION``, bumped whenever ``features`` or its
parameters change in a way that changes the numbers) and frame step.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from .. import storage
from . import audio_io
from .features import DEFAULT_HOP_S, Features, analyze

ANALYSIS_VERSION = 1
_ARRAYS = ("level_db", "hf_db", "voicing", "floor_db", "active", "hf_floor_db")


def cache_path(audio: Path) -> Path:
    return audio.with_name(audio.stem + ".features.npz")


def _fingerprint(audio: Path, hop_s: float) -> np.ndarray:
    st = audio.stat()
    return np.array([st.st_size, st.st_mtime_ns, ANALYSIS_VERSION, int(round(hop_s * 1e9))], dtype=np.int64)


def _load(path: Path, fp: np.ndarray) -> Features | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(z["fingerprint"], fp):
                return None
            meta = z["meta"]
            arrs = {k: z[k] for k in _ARRAYS}
    except (OSError, KeyError, ValueError):
        return None
    sr, hop_s, speech_db, duration = int(meta[0]), float(meta[1]), float(meta[2]), float(meta[3])
    return Features(sr=sr, hop_s=hop_s, level_db=arrs["level_db"], hf_db=arrs["hf_db"],
                    voicing=arrs["voicing"], floor_db=arrs["floor_db"], speech_db=speech_db,
                    active=arrs["active"].astype(bool), hf_floor_db=arrs["hf_floor_db"], duration=duration)


def _save(path: Path, fp: np.ndarray, f: Features) -> None:
    meta = np.array([f.sr, f.hop_s, f.speech_db, f.duration], dtype=np.float64)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".features-", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, fingerprint=fp, meta=meta, **{k: getattr(f, k) for k in _ARRAYS})
        os.replace(tmp, path)  # atomic: a reader never sees half a file
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def features_for_path(audio: str | Path, *, hop_s: float = DEFAULT_HOP_S) -> tuple[Features, np.ndarray]:
    """(features, samples) of a WAV file: the samples are decoded every time
    (cheap), the features come from the cache when it is valid and are
    computed and stored otherwise. ``samples`` is float32 mono, shape (n,)."""
    audio = Path(audio)
    x, sr = audio_io.read_wav(audio)
    if x.ndim == 2:
        x = x.mean(axis=1).astype(np.float32)
    fp = _fingerprint(audio, hop_s)
    path = cache_path(audio)
    f = _load(path, fp)
    if f is None or f.sr != sr:
        f = analyze(x, sr, hop_s=hop_s)
        _save(path, fp, f)
    return f, x


def features_for(project_id: str) -> tuple[Features, np.ndarray]:
    """Features and samples of a processed clip's ``audio.wav`` (16 kHz mono)."""
    return features_for_path(storage.audio_path(project_id))
