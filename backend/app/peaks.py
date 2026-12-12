"""Server-side waveform peaks (phase 22.3).

The timeline used to download the multi-MB concatenated WAV and decode it on
the browser's main thread just to draw ~50 peak pairs per second. Instead we
reduce each clip's `audio.wav` (16 kHz mono PCM16) ONCE to int8 min/max pairs
at `RATE` pairs/second, cache them beside the WAV as `peaks.json`, and serve
the concatenated (window-sliced) arrays as tiny JSON.
"""
from __future__ import annotations

import json
import wave
from pathlib import Path

from . import storage
from .models import Project

RATE = 50  # peak pairs per second


def _compute(wav_path: Path) -> tuple[list[int], list[int]]:
    """Reduce a mono PCM16 WAV to int8 min/max pairs at RATE pairs/second."""
    import numpy as np  # transitive dep (ctranslate2/whisperx); heavy — keep lazy

    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    samples = np.frombuffer(raw, dtype="<i2")
    if w.getnchannels() > 1:  # defensive: extraction always writes mono
        samples = samples[:: w.getnchannels()]
    per = max(1, sr // RATE)
    buckets = len(samples) // per
    if buckets == 0:
        return [], []
    trimmed = samples[: buckets * per].reshape(buckets, per).astype(np.int32)
    lo = np.clip(trimmed.min(axis=1) * 127 // 32768, -127, 127)
    hi = np.clip(trimmed.max(axis=1) * 127 // 32768, -127, 127)
    return lo.tolist(), hi.tolist()


def peaks_path(project_id: str) -> Path:
    return storage.project_dir(project_id) / "peaks.json"


def _wav_fp(wav_path: Path) -> list[int]:
    st = wav_path.stat()
    return [int(st.st_size), int(st.st_mtime)]


def ensure_peaks(project_id: str, wav_path: Path) -> dict:
    """Per-clip peaks, built once per audio.wav and cached beside it (the WAV's
    [size, mtime] fingerprint invalidates after re-extraction)."""
    path = peaks_path(project_id)
    fp = _wav_fp(wav_path)
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if data.get("fp") == fp and data.get("rate") == RATE:
                return data
        except Exception:
            pass  # unreadable/stale — rebuild
    lo, hi = _compute(wav_path)
    data = {"rate": RATE, "fp": fp, "min": lo, "max": hi}
    path.write_text(json.dumps(data))
    return data


def reel_peaks(clips: list[tuple[Project, Path | None]]) -> dict:
    """Concatenated peaks for clips in running order, each sliced to its trim
    window — the payload the timeline draws directly (no audio decode).
    A clip without audio (`None`: its source drive is unplugged and it was
    never extracted) is drawn as silence of its length, so the rest of the
    waveform still lines up."""
    mins: list[int] = []
    maxs: list[int] = []
    for p, wav in clips:
        lo_t, hi_t = p.window()
        if wav is None:
            flat = [0] * max(0, int(round((hi_t - lo_t) * RATE)))
            mins.extend(flat)
            maxs.extend(flat)
            continue
        data = ensure_peaks(p.id, wav)
        a = max(0, int(round(lo_t * RATE)))
        b = min(len(data["min"]), int(round(hi_t * RATE)))
        mins.extend(data["min"][a:b])
        maxs.extend(data["max"][a:b])
    return {"rate": RATE, "min": mins, "max": maxs}
