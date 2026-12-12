"""Speed and memory of the renderer on long plans.

No long arrays are allocated: sources compute their samples from the sample
index, and the WAV files the speed test needs are written block by block and
deleted afterwards."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from app.engine import plan as P
from app.engine.audio_io import WavReader, WavWriter
from app.engine.render import AudioSource, WavSource, _layout, audition, render, render_to_wav

SR = 48000
BACKEND = Path(__file__).resolve().parents[1]


class ComputedSource(AudioSource):
    """Stereo pseudo-noise whose sample i of clip "c<k>" is a function of (k, i)."""

    def __init__(self, sr: int = SR, channels: int = 2):
        self.sr, self.channels = sr, channels

    def read(self, clip_id: str, start_s: float, end_s: float) -> np.ndarray:
        i0, i1 = round(start_s * self.sr), round(end_s * self.sr)
        return self.samples(int(clip_id[1:]), i0, i1)

    def samples(self, k: int, i0: int, i1: int) -> np.ndarray:
        idx = np.arange(i0, i1, dtype=np.int64)
        v = (((idx * 2654435761 + k * 977) >> 7) & 0xFFFF).astype(np.float32) * np.float32(1 / 65536) - np.float32(0.5)
        v[idx < 0] = 0.0
        out = np.empty((i1 - i0, self.channels), np.float32)
        out[:, 0] = 0.4 * v
        out[:, 1:] = (-0.3 * v)[:, None]
        return out


def long_plan(minutes: float, n_seams: int, n_clips: int = 4) -> P.EditPlan:
    """minutes of 30 fps timeline in n_seams + 1 pieces taken round-robin from
    n_clips clips (10 frames removed between the pieces of a clip)."""
    total = int(round(minutes * 60 * 30))
    n_seg = n_seams + 1
    rng = np.random.default_rng(0)
    nxt = [5] * n_clips
    segs, seams = [], []
    for k in range(n_seg):
        c = k * n_clips // n_seg  # runs of pieces per clip
        n = total // n_seg + (1 if k < total % n_seg else 0)
        s = P.Segment(f"c{c}", nxt[c], n, 0.0, 0.0, 0.0, 0.0)
        s.a_in, s.a_out = P.p_in(s, (1, 30)), P.p_out(s, (1, 30), (1, 30))
        segs.append(s)
        nxt[c] += n + 10
    for j in range(n_seg - 1):
        d = float(rng.uniform(-0.016, 0.016))
        segs[j].a_out += d
        segs[j + 1].a_in += d
        kind = "junction" if segs[j].clip_id != segs[j + 1].clip_id else "pause"
        seams.append(P.Seam(left=j, kind=kind, delta=d, xfade=float(rng.choice([0.0, 0.010, 0.020]))))
    plan = P.EditPlan(segs, seams, {f"c{c}": (1, 30) for c in range(n_clips)}, (1, 30))
    assert P.problems(segs, seams, plan.fds, plan.seq_fd) == []
    return plan


def test_speed_ten_minutes_stereo_300_seams_from_wav_files(tmp_path):
    """Measured on the shared 4-core machine: ~0.11 s for the whole 10 minutes
    (rendered in 30 s windows), ~0.5 s for render_to_wav including writing
    the 173 MB file, ~1 ms per audition."""
    plan = long_plan(10, 300)
    comp = ComputedSource()
    paths = {}
    files = []
    try:
        for c in range(4):  # 16-bit stereo clips, written block by block
            p = tmp_path / f"c{c}.wav"
            files.append(p)
            n = 170 * SR
            with WavWriter(p, SR, 2, bits=16, frames=n) as w:
                for k in range(0, n, 10 * SR):
                    w.write(comp.samples(c, k, min(n, k + 10 * SR)))
            paths[f"c{c}"] = p
        lay = _layout(plan, SR)
        assert lay.length == 600 * SR and len(plan.seams) == 300
        with WavSource(paths) as src:
            render(plan, src, t0=0.0, t1=1.0)  # warm-up
            t = time.perf_counter()
            for k in range(0, lay.length, 30 * SR):
                y = render(plan, src, t0=k / SR, t1=min(lay.length, k + 30 * SR) / SR)
                assert y.shape[0] == min(30 * SR, lay.length - k)
            t_render = time.perf_counter() - t

            out = tmp_path / "out.wav"
            files.append(out)
            t = time.perf_counter()
            info = render_to_wav(plan, src, out)
            t_wav = time.perf_counter() - t
            assert info["samples"] == lay.length and info["clipped"] == 0

            times = []
            for j in range(0, 300, 7):
                t = time.perf_counter()
                snip, pos = audition(plan, src, j)
                times.append(time.perf_counter() - t)
                assert snip.shape == (3 * SR, 2) and pos == 1.5
            with WavReader(out) as r:  # spot checks: windows of the file are windows of the render
                for k in (0, 123456, lay.seam_at[150] - 1000, lay.length - 5000):
                    w = render(plan, src, t0=k / SR, t1=(k + 5000) / SR)
                    assert np.max(np.abs(r.read(k, k + 5000) - w)) <= 2.0**-24
        print(f"\n10 min stereo, 300 seams, WavSource: render {t_render:.3f} s, render_to_wav {t_wav:.3f} s, "
              f"audition median {np.median(times) * 1e3:.2f} ms, max {max(times) * 1e3:.2f} ms")
        assert t_render < 2.0
        assert t_wav < 2.0
        assert max(times) < 0.030
    finally:
        for p in files:
            p.unlink(missing_ok=True)


_MEMORY_PROBE = r"""
import json, sys, time
from pathlib import Path
from tests.test_engine_render_perf import ComputedSource, long_plan
from app.engine.render import render_to_wav

def status():
    d = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            k, v = line.split(":")
            d[k] = int(v.split()[0]) * 1024
    return d

minutes, out = float(sys.argv[1]), Path(sys.argv[2])
plan = long_plan(minutes, int(30 * minutes))
src = ComputedSource()
render_to_wav(plan, src, out, block_s=1.0)  # warm-up: imports, first allocations
try:
    open("/proc/self/clear_refs", "w").write("5")  # reset the peak to the current RSS
except OSError:
    pass
before = status()
t = time.perf_counter()
info = render_to_wav(plan, src, out)
elapsed = time.perf_counter() - t
after = status()
size = out.stat().st_size
out.unlink()
print(json.dumps({"rss_before": before["VmRSS"], "peak": after["VmHWM"], "elapsed": elapsed,
                  "samples": info["samples"], "file_bytes": size}))
"""


def _peak_growth(minutes: float, out: Path) -> dict:
    r = subprocess.run([sys.executable, "-c", _MEMORY_PROBE, str(minutes), str(out)], cwd=BACKEND,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    d["growth"] = d["peak"] - d["rss_before"]
    return d


def test_render_to_wav_memory_does_not_grow_with_the_length(tmp_path):
    """Peak RSS growth of render_to_wav (fresh process, 30 s blocks, stereo
    48 kHz, 24-bit file on disk) for a 5- and a 60-minute plan (150 and 1800
    seams). Measured: ~24 MB for both; the 60-minute file is 1.04 GB."""
    out = tmp_path / "long.wav"
    try:
        short = _peak_growth(5, out)
        long = _peak_growth(60, out)
    finally:
        out.unlink(missing_ok=True)
    assert long["samples"] == 60 * 60 * SR and long["file_bytes"] > 1_000_000_000
    print(f"\npeak RSS growth: 5 min {short['growth'] / 2**20:.1f} MB, 60 min {long['growth'] / 2**20:.1f} MB "
          f"({long['elapsed']:.1f} s for 60 min)")
    assert long["growth"] < 100 * 2**20
    assert long["growth"] < short["growth"] + 16 * 2**20  # does not scale with the length
