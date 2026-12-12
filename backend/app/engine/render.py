"""The soundtrack renderer: an edit plan (``engine.plan``) turned into audio,
sample-accurately. Used for the exported sound, for the in-app preview (which
must sound exactly like the export) and for auditioning one seam.

Timing model
------------
All positions come from the plan's exact numbers: segment lengths ``n`` in
timeline frames of ``seq_fd = (num, den)`` seconds, each seam's ``delta`` and
``xfade`` (seconds, floats taken at their exact binary value) and each
segment's ``a_in`` (source seconds). Nothing is accumulated in floating point;
every rounding below is one exact rational rounding (halves to even, like
Python's ``round``) and ``sr`` is ``source.sr``.

* Picture cut ``j`` is at ``T_j = (n_0 + ... + n_j) * seq_fd`` and audio seam
  ``j`` (the seam with ``left == j``) at ``tau_j = T_j + delta_j`` seconds of
  output. The soundtrack has ``L = round(sum(n) * seq_fd * sr)`` samples.
* Seam ``j`` sits on output sample ``K_j = round(tau_j * sr)`` (kept
  non-decreasing and inside [0, L], which only matters for broken plans).
  Segment ``i`` is heard on output samples ``[K_{i-1}, K_i)`` (``K_{-1} = 0``,
  ``K_{N-1} = L``).
* Inside it, output sample ``k`` plays source sample ``k + shift_i`` of its
  clip, with ``shift_i = round((a_in_i - tau_{i-1}) * sr)`` (``tau_{-1} = 0``):
  a pure integer shift per segment, so nothing can drift over a long reel.
  Error bound: the audio seam is within half a sample of ``tau_j``
  (``|K_j / sr - tau_j| <= 0.5 / sr``) and the source sample played at any
  output sample is within half a sample of the one the continuous model
  names (``|shift_i - (a_in_i - tau_{i-1}) * sr| <= 0.5``); the total length
  is within half a sample of the picture's. The sound position comes from
  ``a_in`` only, never from the picture (``v_in``).
* Crossfade at seam ``j``: ``F_j = round(xfade_j * sr)`` samples on output
  ``[K_j - ceil(F_j / 2), K_j + F_j // 2)`` (for odd ``F_j`` the extra
  sample is before the seam, as in ``splice``'s docstring). There the
  outgoing segment keeps its own shift (reading past its ``a_out``) and the
  incoming one its own (reading before its ``a_in``); the two are mixed by
  ``splice.crossfade_join(..., search_s=0)``: no realignment, the fade law
  (``splice.fade_gains``) follows the correlation measured on the whole
  overlap. ``xfade == 0`` is a butt join. Source audio before 0 or past the
  end of a clip is silence.
* Fades that would not fit (a segment shorter than the halves of the fades at
  its two ends) are shortened: the segment's length is shared between the two
  fades in proportion to what they asked for, and a shortened fade stays
  centred on its seam. Fades never overlap each other, and this depends only
  on the plan, so a window of the soundtrack is always the same slice of the
  full render.
* Room tone (``Seam.patches``) changes what a clip's source samples are, for
  every read of them (a segment's own sound and the material a crossfade
  reaches into alike): a patch over source seconds ``[start, end)`` covers
  source samples ``[S, E)``, ``S = round(start * sr)``, ``E = round(end * sr)``,
  and sample ``s`` there becomes ``g_x * x[s] + g_t * T[s]``. The tone ``T``
  is read from the clip as it is (never patched itself): ``T[s] =
  x[s + C_0 - A_0]`` with ``A_0 = S``, ``C_0 = round(tone * sr)``; a patch
  with ``pieces`` switches at ``A_k = round(at_k * sr)`` to ``x[s + C_k -
  A_k]`` (``C_k = round(tone_k * sr)``), the two mixed over
  ``[A_k, A_k + J)``, ``J = round(join * sr)``, by the same fade law as below.
  ``g_t = 1, g_x = 0`` except over the first ``Fi = round(fade_in * sr)`` and
  the last ``Fo = round(fade_out * sr)`` samples (shortened in proportion when
  they do not fit in ``E - S``), where the two follow
  ``splice.fade_gains(F, 0)``: an equal-power fade, the right law for two
  unrelated noises (the expected power stays constant through it, where an
  equal-gain fade would dip by 3 dB in its middle). Every gain depends only
  on ``s - S``, so any window renders the same samples.

Outside crossfades and room tone every output sample is a bit-exact copy of a
source sample.
"""
from __future__ import annotations

import bisect
import functools
import json
import os
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Protocol, runtime_checkable

import numpy as np

from .audio_io import AudioIOError, WavReader, WavWriter, decode_from_first_frame, wav_info
from .plan import EditPlan, Seam
from .splice import crossfade_join, fade_gains

RENDER_BITS = 24  # render_to_wav: 24-bit PCM (see its docstring for why)


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------
@runtime_checkable
class AudioSource(Protocol):
    """Where the renderer gets each clip's sound."""

    sr: int        # sample rate (Hz) all clips are delivered at
    channels: int  # channels of every block returned by read()

    def read(self, clip_id: str, start_s: float, end_s: float) -> np.ndarray:
        """float32 [n, channels] for source seconds [start_s, end_s); n ==
        round(end_s*sr) - round(start_s*sr). Parts before 0 or beyond the end
        of the clip are returned as silence."""
        ...


def _sample_span(start_s: float, end_s: float, sr: int) -> tuple[int, int]:
    """Source seconds [start_s, end_s) -> sample indices [i0, i1)."""
    i0, i1 = int(round(start_s * sr)), int(round(end_s * sr))
    if i1 < i0:
        raise ValueError(f"end before start: [{start_s}, {end_s})")
    return i0, i1


class ArraySource(AudioSource):
    """Clips held in memory (tests, short auditions). ``clips``: clip id ->
    float array (n,) or (n, ch) at ``sr`` Hz. ``channels`` defaults to the
    largest channel count; one-channel clips are played on every channel."""

    def __init__(self, clips: Mapping[str, np.ndarray], sr: int, channels: int | None = None):
        self.sr = int(sr)
        arrays: dict[str, np.ndarray] = {}
        for cid, x in clips.items():
            a = np.asarray(x, dtype=np.float32)
            if a.ndim == 1:
                a = a[:, None]
            if a.ndim != 2 or a.shape[1] < 1:
                raise ValueError(f"clip {cid!r}: audio must have shape (n,) or (n, channels)")
            arrays[cid] = a
        self.channels = int(channels or max((a.shape[1] for a in arrays.values()), default=1))
        for cid, a in arrays.items():
            if a.shape[1] not in (1, self.channels):
                raise ValueError(f"clip {cid!r} has {a.shape[1]} channels, the source {self.channels}")
        self._clips = arrays

    def read(self, clip_id: str, start_s: float, end_s: float) -> np.ndarray:
        return self.read_samples(clip_id, *_sample_span(start_s, end_s, self.sr))

    def read_samples(self, clip_id: str, start: int, stop: int) -> np.ndarray:
        """Source samples [start, stop) of a clip, silence outside it."""
        x = self._clips[clip_id]
        out = np.zeros((stop - start, self.channels), dtype=np.float32)
        a, b = max(start, 0), min(stop, x.shape[0])
        if a < b:
            out[a - start: b - start] = x[a:b]
        return out


class WavSource(AudioSource):
    """Clips as WAV files on disk (as made by ``ensure_render_wav``), read by
    range: only the requested frames are read from the file (positioned
    reads, no memory map, so the process does not grow with the files).
    All files must have the same sample rate (no resampling here); one-channel
    files are played on every channel. Call ``close()`` (or use ``with``)."""

    def __init__(self, paths: Mapping[str, str | Path], sr: int | None = None,
                 channels: int | None = None):
        self._readers: dict[str, WavReader] = {}
        try:
            for cid, p in paths.items():
                self._readers[cid] = WavReader(p)
        except Exception:
            self.close()
            raise
        rates = {r.sr for r in self._readers.values()}
        if sr is not None:
            rates.add(int(sr))
        if len(rates) != 1:
            self.close()
            raise ValueError(f"all clips must be at one sample rate (no resampling here); got {sorted(rates)}")
        self.sr = rates.pop()
        self.channels = int(channels or max((r.channels for r in self._readers.values()), default=1))
        for cid, r in self._readers.items():
            if r.channels not in (1, self.channels):
                self.close()
                raise ValueError(f"clip {cid!r} has {r.channels} channels, the source {self.channels}")

    def read(self, clip_id: str, start_s: float, end_s: float) -> np.ndarray:
        return self.read_samples(clip_id, *_sample_span(start_s, end_s, self.sr))

    def read_samples(self, clip_id: str, start: int, stop: int) -> np.ndarray:
        """Source samples [start, stop) of a clip, silence outside it."""
        x = self._readers[clip_id].read(start, stop)
        if x.shape[1] != self.channels:
            x = np.repeat(x, self.channels, axis=1)
        return x

    def frames(self, clip_id: str) -> int:
        """Length of a clip in samples."""
        return self._readers[clip_id].frames

    def close(self) -> None:
        for r in self._readers.values():
            r.close()

    def __enter__(self) -> "WavSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------
# Decoding a clip for rendering
# --------------------------------------------------------------------------
def _render_codec(src: Path) -> str:
    """PCM codec for a clip's render WAV: 16-bit unless the source is deeper
    (24-bit for deeper integer audio, 32-bit float for float PCM)."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a",
           "-show_entries", "stream=codec_name,sample_fmt,bits_per_raw_sample,bits_per_sample",
           "-of", "json", str(src)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise AudioIOError(out.stderr.strip() or "ffprobe failed")
    streams = json.loads(out.stdout or "{}").get("streams", [])
    if not streams:
        raise AudioIOError(f"no audio stream in {src}")
    codec = "pcm_s16le"
    for s in streams:
        name = str(s.get("codec_name", ""))
        if name.startswith("pcm_f"):
            return "pcm_f32le"
        depth = 0
        for key in ("bits_per_raw_sample", "bits_per_sample"):
            try:
                depth = max(depth, int(s.get(key) or 0))
            except (TypeError, ValueError):
                pass
        if not name.startswith("pcm_") and s.get("sample_fmt", "").startswith(("flt", "dbl")):
            depth = min(depth, 16)  # lossy codecs decode to float; nothing deeper than 16 bits to keep
        if depth > 16:
            codec = "pcm_s24le"
    return codec


def ensure_render_wav(src: Path, dst: Path, sr: int = 48000) -> Path:
    """Decode a clip's whole audio track once to a PCM WAV at ``sr`` Hz for
    rendering (channel count kept; 16-bit unless the source is deeper).
    Skipped when ``dst`` is newer than ``src`` and already at ``sr``.

    Time zero: sample 0 is the moment of the file's first video frame (for
    audio-only files: the first audio sample), exactly as in the analysis
    audio (``ffmpeg_utils.extract_audio``): both are decoded by
    ``audio_io.decode_from_first_frame`` from the stream ffmpeg chooses on its
    own, so they agree to within a sample. A render WAV made before that
    existed is kept while it is newer than its source; for a file whose sound
    and picture start at different times it is, like that clip's analysis,
    on the old time zero (the first audio sample)."""
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise AudioIOError(f"file not found: {src}")
    if dst.exists() and dst.stat().st_mtime_ns > src.stat().st_mtime_ns:
        try:
            if wav_info(dst).sr == int(sr):
                return dst
        except AudioIOError:
            pass  # unreadable: decode again
    codec = _render_codec(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.part")
    try:
        decode_from_first_frame(src, tmp, ["-ar", str(int(sr)), "-c:a", codec, "-rf64", "auto", "-f", "wav"])
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dst)
    return dst


# --------------------------------------------------------------------------
# Layout: every position in whole samples, from the plan's exact numbers
# --------------------------------------------------------------------------
def _round_div(n: int, d: int) -> int:
    """round(n / d) exactly, halves to even (as Python's round); d > 0."""
    q, r = divmod(n, d)
    if 2 * r > d or (2 * r == d and q & 1):
        q += 1
    return q


def _seams_by_left(plan: EditPlan) -> list[Seam]:
    """The seams indexed by ``left``; exactly one between neighbours."""
    n_seams = max(len(plan.segments) - 1, 0)
    out: list[Seam | None] = [None] * n_seams
    for m in plan.seams:
        if not 0 <= m.left < n_seams:
            raise ValueError(f"seam with left={m.left}: no segments {m.left} and {m.left + 1}")
        if out[m.left] is not None:
            raise ValueError(f"two seams after segment {m.left}")
        out[m.left] = m
    missing = [j for j, m in enumerate(out) if m is None]
    if missing:
        raise ValueError(f"no seam after segment(s) {missing[:5]}")
    return out  # type: ignore[return-value]


def _tau_exact(plan: EditPlan, by_left: list[Seam]) -> list[Fraction]:
    """Output time of every audio seam (by left index), exact, seconds."""
    num, den = plan.seq_fd
    out, cum = [], 0
    for j, m in enumerate(by_left):
        cum += plan.segments[j].n
        out.append(Fraction(cum * num, den) + Fraction(m.delta))
    return out


@dataclass(frozen=True)
class _Patch:
    """A room tone patch in source samples (see the module docstring)."""

    S: int   # first source sample replaced
    E: int   # one past the last
    A: tuple  # first sample of each tone piece (A[0] = S)
    C: tuple  # source sample each piece's tone starts at
    J: int   # samples over which one piece hands over to the next
    Fi: int  # fade-in samples
    Fo: int  # fade-out samples


@dataclass(frozen=True)
class _Layout:
    sr: int
    length: int             # output samples
    clip: list[str]         # per segment
    start: list[int]        # first output sample of each segment (K_{i-1})
    end: list[int]          # one past its last (K_i)
    shift: list[int]        # source sample = output sample + shift[i]
    seam_at: list[int]      # K_j: output sample of audio seam j (by left index)
    fade_lo: list[int]      # first output sample of crossfade j
    fade_n: list[int]       # crossfade j length, samples (after fitting)
    patches: dict = field(default_factory=dict)  # clip id -> (running max of E, [_Patch] sorted by S)


def _patch_layout(plan: EditPlan, sr: int) -> dict:
    """Every seam's room tone patches in source samples, by clip, in order."""
    def at(t: float) -> int:  # round(t * sr), exactly
        n, d = float(t).as_integer_ratio()
        return _round_div(sr * n, d)

    by_clip: dict[str, list[_Patch]] = {}
    for m in plan.seams:
        for p in m.patches:
            S, E = at(p.start), at(p.end)
            if E <= S:
                continue
            fi, fo = max(at(p.fade_in), 0), max(at(p.fade_out), 0)
            if fi + fo > E - S:  # shortened in proportion
                fi, fo = (E - S) * fi // (fi + fo), (E - S) * fo // (fi + fo)
            A = [S] + [min(max(at(a), S), E) for a, _ in p.pieces]
            C = [at(p.tone)] + [at(t) for _, t in p.pieces]
            J = 0
            if len(A) > 1:  # hand-overs never overlap one another or run past the end
                J = max(0, min([at(p.join)] + [y - x for x, y in zip(A[1:], A[2:])] + [E - A[-1]]))
            by_clip.setdefault(p.clip_id, []).append(_Patch(S, E, tuple(A), tuple(C), J, fi, fo))
    out = {}
    for cid, ps in by_clip.items():
        ps.sort(key=lambda q: (q.S, q.E))
        reach = list(np.maximum.accumulate([q.E for q in ps]))  # non-decreasing: bisect finds the first
        out[cid] = (reach, ps)  # patch that ends after a point (patches of a sound plan never overlap)
    return out


def _layout(plan: EditPlan, sr: int) -> _Layout:
    if int(sr) != sr or sr <= 0:
        raise ValueError(f"bad sample rate {sr}")
    sr = int(sr)
    segs = plan.segments
    N = len(segs)
    by_left = _seams_by_left(plan)
    num, den = int(plan.seq_fd[0]), int(plan.seq_fd[1])
    total_frames = sum(int(s.n) for s in segs)
    length = max(_round_div(sr * total_frames * num, den), 0)

    # audio seams: K_j = round(tau_j * sr), tau_j = cum_j * num / den + delta_j
    taus: list[tuple[int, int]] = []  # tau_j as (numerator, denominator)
    seam_at: list[int] = []
    cum, prev = 0, 0
    for j, m in enumerate(by_left):
        cum += int(segs[j].n)
        pd, qd = float(m.delta).as_integer_ratio()
        tn, td = cum * num * qd + pd * den, den * qd
        taus.append((tn, td))
        k = min(max(_round_div(sr * tn, td), prev), length)
        seam_at.append(k)
        prev = k
    start = [0] + seam_at
    end = seam_at + [length] if N else []

    # shift_i = round((a_in_i - tau_{i-1}) * sr)
    shift: list[int] = []
    for i, s in enumerate(segs):
        pa, qa = float(s.a_in).as_integer_ratio()
        if i == 0:
            shift.append(_round_div(sr * pa, qa))
        else:
            tn, td = taus[i - 1]
            shift.append(_round_div(sr * (pa * td - tn * qa), qa * td))

    # crossfades: wanted halves, then fitted into the segments they share
    want = []
    for m in by_left:
        if m.xfade > 0:
            px, qx = float(m.xfade).as_integer_ratio()
            want.append(_round_div(sr * px, qx))
        else:
            want.append(0)
    # as in splice: the seam is F // 2 samples before the end of the overlap
    lo_half = [f - f // 2 for f in want]       # before the seam (in segment j)
    hi_half = [f // 2 for f in want]           # after it (in segment j + 1)
    room_lo = list(lo_half)  # what segment j can give seam j on its left side
    room_hi = list(hi_half)  # what segment j + 1 can give seam j on its right side
    for i in range(N):
        d = end[i] - start[i]
        r = hi_half[i - 1] if i > 0 else 0          # asked by seam i - 1
        l = lo_half[i] if i < N - 1 else 0          # asked by seam i
        if r + l > d:
            if i > 0:
                room_hi[i - 1] = (d * r) // (r + l)
            if i < N - 1:
                room_lo[i] = (d * l) // (r + l)
    fade_n, fade_lo = [], []
    for j in range(N - 1):
        F = want[j]
        if lo_half[j] > room_lo[j] or hi_half[j] > room_hi[j]:
            F = 2 * min(room_lo[j], room_hi[j])
        fade_n.append(F)
        fade_lo.append(seam_at[j] - (F - F // 2))
    return _Layout(sr, length, [s.clip_id for s in segs], start, end, shift, seam_at, fade_lo, fade_n,
                   _patch_layout(plan, sr))


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def _source_sr(source: AudioSource) -> int:
    sr = getattr(source, "sr", None)
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError(f"source has no valid sample rate: {sr!r}")
    return int(sr)


def _read_raw(source: AudioSource, clip_id: str, start: int, stop: int, sr: int) -> np.ndarray:
    """Source samples [start, stop) through the AudioSource interface."""
    x = source.read(clip_id, start / sr, stop / sr)
    if x.shape != (stop - start, source.channels):
        raise ValueError(f"source returned {x.shape} for clip {clip_id!r} samples "
                         f"[{start}, {stop}); expected {(stop - start, source.channels)}")
    return x


@functools.lru_cache(maxsize=64)
def _equal_power(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(falling, rising) gains of an equal-power fade over n samples (read only)."""
    a, b = fade_gains(n, 0.0)
    a.flags.writeable = False
    b.flags.writeable = False
    return a, b


def _read(source: AudioSource, clip_id: str, start: int, stop: int, sr: int, lay: _Layout) -> np.ndarray:
    """Source samples [start, stop) of a clip as the plan plays them: with its
    room tone patches applied (the one way every sound of a clip is read)."""
    x = _read_raw(source, clip_id, start, stop, sr)
    hit = lay.patches.get(clip_id)
    if hit is None:
        return x
    reach, ps = hit
    k = bisect.bisect_right(reach, start)  # the first patch ending after start
    own = False
    while k < len(ps) and ps[k].S < stop:
        p = ps[k]
        k += 1
        a, b = max(p.S, start), min(p.E, stop)
        if a >= b:
            continue
        if not own:  # never write into what the source handed out
            x, own = np.array(x, copy=True), True
        tone = _tone(source, clip_id, p, a, b, sr)
        u = np.arange(a - p.S, b - p.S)          # position inside the patch
        gx = np.zeros(b - a)
        gt = np.ones(b - a)
        if p.Fi:
            fall, rise = _equal_power(p.Fi)
            sel = u < p.Fi
            gx[sel], gt[sel] = fall[u[sel]], rise[u[sel]]
        if p.Fo:
            fall, rise = _equal_power(p.Fo)
            q = u - (p.E - p.S - p.Fo)
            sel = q >= 0
            gx[sel], gt[sel] = rise[q[sel]], fall[q[sel]]
        mix = x[a - start: b - start].astype(np.float64) * gx[:, None] + tone * gt[:, None]
        x[a - start: b - start] = mix.astype(x.dtype)
    return x


def _tone(source: AudioSource, clip_id: str, p: _Patch, a: int, b: int, sr: int) -> np.ndarray:
    """The room tone T of patch p over source samples [a, b) (inside [S, E)),
    in float64: its pieces, each read for the part it is heard only."""
    n = len(p.A)
    T = np.zeros((b - a, int(source.channels)))  # every sample summed the same way, whatever the window
    for k in range(n):
        lo = p.A[k]
        hi = p.A[k + 1] + p.J if k + 1 < n else p.E
        s0, s1 = max(lo, a), min(hi, b)
        if s0 >= s1:
            continue
        t = _read_raw(source, clip_id, p.C[k] + (s0 - lo), p.C[k] + (s1 - lo), sr).astype(np.float64)
        if p.J and (k > 0 or k + 1 < n):
            fall, rise = _equal_power(p.J)
            v = np.arange(s0, s1)
            g = np.ones(s1 - s0)
            if k > 0:  # taking over from the piece before
                w = v - lo
                sel = w < p.J
                g[sel] *= rise[w[sel]]
            if k + 1 < n:  # handing over to the next
                w = v - p.A[k + 1]
                sel = w >= 0
                g[sel] *= fall[w[sel]]
            t *= g[:, None]
        T[s0 - a: s1 - a] += t
    return T


def _render(lay: _Layout, source: AudioSource, k0: int, k1: int) -> np.ndarray:
    """Output samples [k0, k1) (silence outside [0, L))."""
    sr = lay.sr
    out = np.zeros((k1 - k0, int(source.channels)), dtype=np.float32)
    a, b = max(k0, 0), min(k1, lay.length)
    N = len(lay.clip)
    if a >= b or N == 0:
        return out
    first = bisect.bisect_right(lay.start, a) - 1
    i = first
    while i < N and lay.start[i] < b:  # the parts outside crossfades: plain copies
        lo = lay.fade_lo[i - 1] + lay.fade_n[i - 1] if i > 0 else 0
        hi = lay.fade_lo[i] if i < N - 1 else lay.length
        x, y = max(lo, a), min(hi, b)
        if x < y:
            out[x - k0: y - k0] = _read(source, lay.clip[i], x + lay.shift[i], y + lay.shift[i], sr, lay)
        i += 1
    for j in range(max(first - 1, 0), min(i, N - 1)):  # the crossfades touching the window
        F = lay.fade_n[j]
        lo = lay.fade_lo[j]
        x, y = max(lo, a), min(lo + F, b)
        if F <= 0 or x >= y:
            continue
        left = _read(source, lay.clip[j], lo + lay.shift[j], lo + F + lay.shift[j], sr, lay)
        right = _read(source, lay.clip[j + 1], lo + lay.shift[j + 1], lo + F + lay.shift[j + 1], sr, lay)
        # always the whole overlap: the fade law depends on its correlation
        mix, _ = crossfade_join(left, right, sr, fade_s=F / sr, search_s=0.0)
        out[x - k0: y - k0] = mix[x - lo: y - lo]
    return out


def render(plan: EditPlan, source: AudioSource, *, t0: float | None = None,
           t1: float | None = None) -> np.ndarray:
    """The soundtrack, float32 [n, channels], for output seconds [t0, t1)
    (default: all of it, ``round(total * sr)`` samples). The window is
    samples ``[round(t0 * sr), round(t1 * sr))`` of the full render, exactly;
    parts outside the plan are silence."""
    sr = _source_sr(source)
    lay = _layout(plan, sr)
    k0 = 0 if t0 is None else int(round(t0 * sr))
    k1 = lay.length if t1 is None else int(round(t1 * sr))
    if k1 < k0:
        raise ValueError(f"t1 before t0: [{t0}, {t1})")
    return _render(lay, source, k0, k1)


def render_to_wav(plan: EditPlan, source: AudioSource, path: Path, *, block_s: float = 30.0) -> dict:
    """Render the whole soundtrack to a WAV file block by block (memory does not
    grow with the length). Format: 24-bit PCM, rounded to the nearest step,
    no dither: the quantisation error (at most 2**-24 of full scale, about
    -150 dBFS) is far below any recording's noise, the result is deterministic
    (export and preview agree bit for bit), and 16- or 24-bit source samples
    pass through unchanged outside crossfades, which 16-bit with dither would
    not allow. Values beyond full scale are clipped and counted.

    Returns {"duration_s", "samples" (per channel), "peak_db" (dBFS of the
    largest absolute value before clipping; -inf for silence), "clipped"
    (sample values, all channels counted, that had to be clipped)}."""
    sr = _source_sr(source)
    lay = _layout(plan, sr)
    block = max(1, int(round(block_s * sr)))
    peak, clipped = 0.0, 0
    path = Path(path)
    try:
        with WavWriter(path, sr, int(source.channels), bits=RENDER_BITS, frames=lay.length) as w:
            for k in range(0, lay.length, block):
                y = _render(lay, source, k, min(k + block, lay.length))
                if y.size:
                    peak = max(peak, float(y.max()), -float(y.min()))
                clipped += w.write(y)
    except BaseException:
        if path.is_file():
            path.unlink()
        raise
    return {"duration_s": lay.length / sr, "samples": lay.length,
            "peak_db": float(20.0 * np.log10(peak)) if peak > 0 else float("-inf"),
            "clipped": clipped}


def audition(plan: EditPlan, source: AudioSource, seam: int, *, pre_s: float = 1.5,
             post_s: float = 1.5) -> tuple[np.ndarray, float]:
    """The output around ``plan.seams[seam]``: from ``pre_s`` before its audio
    seam to ``post_s`` after it (cut short at the ends of the soundtrack), and
    the position (seconds) of the audio seam inside the returned snippet. The
    snippet is exactly that slice of the full render."""
    sr = _source_sr(source)
    lay = _layout(plan, sr)
    K = lay.seam_at[plan.seams[seam].left]
    k0 = max(0, K - int(round(pre_s * sr)))
    k1 = min(lay.length, K + int(round(post_s * sr)))
    return _render(lay, source, k0, max(k0, k1)), (K - k0) / sr


def seam_times(plan: EditPlan) -> list[float]:
    """Output time (seconds) of every audio seam, ``T_j + delta_j``, in the
    order of ``plan.seams``. A render places seam ``j`` on sample
    ``round(seam_times(plan)[j] * sr)`` (within half a sample of it)."""
    by_left = _seams_by_left(plan)
    taus = _tau_exact(plan, by_left)
    return [float(taus[m.left]) for m in plan.seams]


def out_to_src(plan: EditPlan, t: float) -> tuple[str, float]:
    """Which clip and which source second is heard at output second ``t``
    (outside crossfades; at a seam, the incoming segment)."""
    segs = plan.segments
    if not segs:
        raise ValueError("empty plan")
    by_left = _seams_by_left(plan)
    taus = _tau_exact(plan, by_left)
    num, den = plan.seq_fd
    total = Fraction(sum(s.n for s in segs) * num, den)
    tt = Fraction(t)
    if tt < 0 or tt > total:
        raise ValueError(f"output time {t} s outside the plan [0, {float(total)}]")
    bounds, run = [], Fraction(0)
    for x in taus:  # non-decreasing, like the render's seam samples
        run = max(run, x)
        bounds.append(run)
    i = bisect.bisect_right(bounds, tt)
    start = taus[i - 1] if i > 0 else Fraction(0)
    return segs[i].clip_id, float(Fraction(segs[i].a_in) + tt - start)
