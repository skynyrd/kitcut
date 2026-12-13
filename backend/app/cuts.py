from __future__ import annotations

import uuid
from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING

from .models import (
    CutKind,
    CutMode,
    CutParams,
    CutRegion,
    CutSource,
    Project,
    ProjectStatus,
    Reel,
    Segment,
    SilenceGap,
    SilenceKind,
)

if TYPE_CHECKING:
    from .deadair import SoundMeter


def _merge(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for s, e in sorted(spans):
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def nonspeech_gaps(
    speech: list[tuple[float, float]], duration: float | None
) -> list[tuple[float, float]]:
    """Complement of VAD speech within [0, duration] = candidates to cut."""
    if not duration:
        return []
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in _merge(list(speech)):
        if s > cursor:
            gaps.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < duration:
        gaps.append((cursor, duration))
    return gaps


def classify(
    gaps: list[tuple[float, float]],
    params: CutParams,
    *,
    window: tuple[float, float] | None = None,
    meter: SoundMeter | None = None,
) -> list[SilenceGap]:
    """A non-speech gap is a speech pause if short, else b-roll — unless:

    * (`window` given, `trim_edges` on) it holds the start of the clip's source
      window and speech follows inside the window: the clip's `head`; or it
      holds the window's end after speech inside it: the clip's `tail`. A
      window without speech has no head or tail (the clip is left whole);
    * (`window` and `meter` given, `cut_dead_air` on) it is long, lies between
      speech, and the meter finds it quiet: `dead_air`. Unmeasured gaps stay
      b-roll.

    Speech the detector missed (quiet voiced material the meter hears, see
    `deadair.py`; adaptive mode) is never cut by these rules: a head ends
    `lead_in_ms` before it, a tail starts `lead_out_ms` after it, and the part
    of a gap around it (that lead-in and lead-out included) is `nonspeech`.
    What is left of a long gap on either side of it is judged on its own: dead
    air when long and quiet, else `nonspeech`.

    Without `window` and `meter`, the length rule alone (as before)."""
    broll_min = params.broll_min_ms / 1000
    lo, hi = window if window is not None else (0.0, 0.0)
    has_speech = window is not None and hi > lo and not any(s <= lo and e >= hi for s, e in gaps)
    out: list[SilenceGap] = []
    for s, e in gaps:
        long = (e - s) >= broll_min
        kind = SilenceKind.nonspeech if long else SilenceKind.speech
        if has_speech:
            at_lo, at_hi = s <= lo < e, s < hi <= e
            if (at_lo or at_hi) and params.trim_edges:
                out += _edge_gaps(s, e, at_lo, (lo, hi), params, meter)
                continue
            if not (at_lo or at_hi) and long and params.cut_dead_air and meter is not None:
                out += _long_gap(s, e, params, meter)
                continue
        out.append(SilenceGap(start=s, end=e, kind=kind))
    return out


def _edge_gaps(
    s: float,
    e: float,
    head: bool,
    window: tuple[float, float],
    params: CutParams,
    meter: SoundMeter | None,
) -> list[SilenceGap]:
    """The clip's head gap (`head`) or tail gap. In adaptive mode the meter
    looks inside the window for speech the detector missed: the head then ends
    where the first of it starts, the tail starts where the last of it ends,
    and the rest of the gap is classified around it (`_around_voice`).
    (`uniform` cuts every gap whatever it holds: nothing to look for.)"""
    lo, hi = window
    ev: list[tuple[float, float]] = []
    if meter is not None and params.mode == CutMode.adaptive:
        if head:
            ev = meter.speech_evidence(max(s, lo), e, speech_before=False, speech_after=True)
        else:
            ev = meter.speech_evidence(s, min(e, hi), speech_before=True, speech_after=False)
    if not ev:
        return [SilenceGap(start=s, end=e, kind=SilenceKind.head if head else SilenceKind.tail)]
    if head:
        at = ev[0][0]
        rest = _around_voice(at, e, ev, params, meter)
        return ([SilenceGap(start=s, end=at, kind=SilenceKind.head)] if at > s else []) + rest
    at = ev[-1][1]
    rest = _around_voice(s, at, ev, params, meter)
    return rest + ([SilenceGap(start=at, end=e, kind=SilenceKind.tail)] if at < e else [])


def _long_gap(s: float, e: float, params: CutParams, meter: SoundMeter) -> list[SilenceGap]:
    """A long gap between two stretches of detected speech (`cut_dead_air`
    on): dead air when the meter finds it quiet; b-roll when it has sound, or
    when it cannot be measured. Speech the detector missed in it (adaptive
    mode) is kept with what surrounds it, and the rest judged around it."""
    if params.mode == CutMode.adaptive:
        ev = meter.speech_evidence(s, e, speech_before=True, speech_after=True)
        if ev:
            return _around_voice(s, e, ev, params, meter)
    quiet = meter.dead_air(s, e, params.broll_min_ms / 1000)
    return [SilenceGap(start=s, end=e, kind=SilenceKind.dead_air if quiet else SilenceKind.nonspeech)]


def _around_voice(
    s: float,
    e: float,
    voice: list[tuple[float, float]],
    params: CutParams,
    meter: SoundMeter | None,
) -> list[SilenceGap]:
    """[s, e] holding speech the detector missed at `voice`: each of those, with
    the lead-in before it and the lead-out after it (its true start and end
    are not known), is `nonspeech`; what lies between is dead air when it is
    at least the b-roll length, `cut_dead_air` is on and the meter finds it
    quiet, else `nonspeech`. Dead air is cut leaving `pad_ms`, so its bounds
    are set `pad_ms` inside the margins."""
    pad = params.pad_ms / 1000
    before = max(params.lead_in_ms / 1000, pad) - pad
    after = max(params.lead_out_ms / 1000, pad) - pad
    broll_min = params.broll_min_ms / 1000
    kept = _merge([(max(s, a - before), min(e, b + after)) for a, b in voice])
    pieces: list[tuple[float, float, SilenceKind]] = []
    cur = s
    for a, b in kept + [(e, e)]:
        if a > cur:
            quiet = (
                params.cut_dead_air
                and meter is not None
                and a - cur >= broll_min
                and meter.dead_air(cur, a, broll_min)
            )
            pieces.append((cur, a, SilenceKind.dead_air if quiet else SilenceKind.nonspeech))
        if b > a:
            pieces.append((a, b, SilenceKind.nonspeech))
        cur = max(cur, b)
    out: list[SilenceGap] = []
    for a, b, kind in pieces:  # neighbours of the same kind are one gap
        if out and out[-1].kind == kind and out[-1].end == a:
            out[-1].end = b
        else:
            out.append(SilenceGap(start=a, end=b, kind=kind))
    return out


def _region(start: float, end: float, kind: SilenceKind) -> CutRegion:
    return CutRegion(
        id=f"auto-{uuid.uuid4().hex[:8]}",
        start=round(start, 3),
        end=round(end, 3),
        source=CutSource.auto,
        kind=CutKind(kind.value),
    )


def build_auto_cuts(gaps: list[SilenceGap], params: CutParams) -> list[CutRegion]:
    """Turn classified non-speech gaps into remove-regions per the params.

    A pause (and, in `uniform` mode, every gap) is cut leaving `pad_ms` next
    to the speech on both sides, dead air too; b-roll is kept, or cut down to
    `broll_keep_ms` when `keep_nonspeech` is off. The head is cut up to
    `lead_in_ms` before the first speech, the tail from `lead_out_ms` after the
    last. A gap classified under settings that are off now (dead air, head,
    tail) is handled like a gap of its length."""
    pad = params.pad_ms / 1000
    speech_min = params.speech_min_silence_ms / 1000
    broll_min = params.broll_min_ms / 1000
    broll_keep = params.broll_keep_ms / 1000
    lead_in = params.lead_in_ms / 1000
    lead_out = params.lead_out_ms / 1000

    cuts: list[CutRegion] = []
    for g in gaps:
        d = g.end - g.start
        kind = g.kind
        if kind == SilenceKind.head and params.trim_edges:
            cs, ce = g.start, g.end - lead_in
        elif kind == SilenceKind.tail and params.trim_edges:
            cs, ce = g.start + lead_out, g.end
        else:
            if kind in (SilenceKind.head, SilenceKind.tail):
                kind = SilenceKind.nonspeech if d >= broll_min else SilenceKind.speech
            elif kind == SilenceKind.dead_air and not params.cut_dead_air:
                kind = SilenceKind.nonspeech
            as_pause = params.mode == CutMode.uniform or kind in (
                SilenceKind.speech,
                SilenceKind.dead_air,
            )
            if as_pause:
                if d < speech_min:
                    continue
                cs, ce = g.start + pad, g.end - pad
            else:
                if params.keep_nonspeech or d < broll_min:
                    continue
                keep_half = broll_keep / 2
                cs, ce = g.start + keep_half, g.end - keep_half
        if ce - cs > 0.02:
            cuts.append(_region(cs, ce, kind))
    return cuts


def recompute_auto(
    project: Project,
    speech: list[tuple[float, float]],
    params: CutParams | None = None,
    meter: SoundMeter | None = None,
) -> list[SilenceGap]:
    """Classified non-speech gaps for `params` (default: the clip's current
    ones), judged within the clip's source window; `meter` (the clip's sound,
    see `deadair.py`) tells dead air from b-roll. A clip from the library
    keeps the trim it was inserted with: its edges and long gaps are classified
    by length alone. A clip that is silent by nature (`Project.no_sound`)
    has no gaps: there is nothing to tell its pauses from the rest, so it is
    kept whole under any settings (cuts made by hand stay, see
    `reconcile_cuts`)."""
    if project.no_sound is not None:
        return []
    gaps = nonspeech_gaps(speech, project.duration)
    params = params or project.cut_params
    if project.asset_id:
        return classify(gaps, params)
    return classify(gaps, params, window=project.window(), meter=meter)


# ---- Hand-edit preservation: reconcile automatic cuts with the user's edits ----
#
# The UI saves edits by replacing the whole cut list, so a hand-resized automatic
# cut keeps `source: auto` and a deleted one simply disappears. Instead of
# tracking edits as they happen, every recompute compares the CURRENT cut list
# with what the automatic cuts were before it (state-based, so undo — which
# re-sends an older full list — needs no special casing):
#   * a cut that still matches an emitted automatic span is untouched → it is
#     regenerated under the new settings (id + transition flag carried over);
#   * any other cut is a user cut → kept exactly as is (marked `manual`);
#   * anything that was cut after the last recompute and that nobody covers any
#     more is a region the user restored (deleted / shrank a cut there) →
#     remembered in `restored_spans` and never auto-cut again until an explicit
#     reset;
#   * a pause the user edited belongs to the user: a new automatic cut that runs
#     into a user cut or a restored region is dropped there, unless what is left
#     of it continues an automatic cut the user never touched (two pauses the
#     new settings merged into one).

SPAN_TOL = 0.0015  # s — bounds this close are "the same" (auto bounds are ms-rounded)
SLIVER_S = 0.15  # s — an automatic cut cut down below this by user edits is dropped
AUTO_HISTORY_MAX = 8  # recomputes whose emitted spans still read as "automatic"
ID_MATCH_IOU = 0.5  # a new auto cut inherits an old one's id at this overlap (IoU)

Span = tuple[float, float]


def _subtract(spans: list[Span], holes: list[Span]) -> list[Span]:
    """`spans` minus the union of `holes` (pieces keep exact hole bounds, so a
    piece abuts the hole that cut it — no gap, no overlap)."""
    hs = _merge(list(holes))
    ends = [e for _, e in hs]
    out: list[Span] = []
    for s, e in spans:
        if e <= s:
            continue
        cur = s
        i = bisect_right(ends, cur)
        while i < len(hs) and hs[i][0] < e:
            h0, h1 = hs[i]
            if h0 > cur:
                out.append((cur, h0))
            cur = max(cur, h1)
            if cur >= e:
                break
            i += 1
        if cur < e:
            out.append((cur, e))
    return out


class _SpanIndex:
    """Bounds lookup with tolerance over a set of spans."""

    def __init__(self, spans: list[Span]):
        self.spans = sorted(spans)
        self.starts = [s for s, _ in self.spans]

    def has(self, s: float, e: float, tol: float = SPAN_TOL) -> bool:
        i = bisect_left(self.starts, s - tol)
        while i < len(self.spans) and self.starts[i] <= s + tol:
            if abs(self.spans[i][1] - e) <= tol:
                return True
            i += 1
        return False


def _plain_auto(project: Project) -> list[Span]:
    return [(c.start, c.end) for c in build_auto_cuts(project.silences, project.cut_params)]


def auto_baselines(project: Project) -> list[list[Span]]:
    """Spans of the automatic cuts emitted by recent recomputes (most recent
    last). Projects saved before `auto_history` existed only ever had the plain
    automatic cuts of their stored silences + params, so rebuild exactly that."""
    if project.auto_history is None:
        return [_plain_auto(project)]
    return [list(h) for h in project.auto_history]


def cut_cover(project: Project) -> list[Span]:
    """Everything that was cut right after the last recompute (see
    `Project.cut_cover`); legacy projects: all of their plain automatic cuts
    (the old code emitted them unchanged)."""
    if project.cut_cover is None:
        return _merge(_plain_auto(project))
    return [tuple(sp) for sp in project.cut_cover]


def split_user_cuts(
    project: Project,
) -> tuple[list[CutRegion], list[CutRegion], list[CutRegion]]:
    """(current, stale, user): `current` match the last recompute's automatic
    cuts; `stale` match an older recompute's (an undo re-sent a list from before
    a settings change) — both are untouched automatic cuts; `user` is everything
    else (created, resized, moved, or anything marked manual).

    An older recompute counts in two cases:
      * the list as a whole reads as a snapshot of it: ≥ 2 cuts, and a majority
        of the automatic cuts that don't match the latest one, match that same
        older recompute;
      * a single cut has exactly an older automatic cut's bounds and sits where
        the latest recompute emitted no automatic cut at all (the pause was the
        user's then: deleted, resized or replaced by hand). That is the old
        automatic cut coming back — an undo of that hand edit after the
        settings changed in between — so it follows the settings again.
    A lone hand-resized cut whose edge happens to land near some old automatic
    edge stays the user's: it overlaps the latest automatic cut of its pause."""
    hist = auto_baselines(project)
    latest_spans = hist[-1] if hist else []
    latest = _SpanIndex(latest_spans)
    current: list[CutRegion] = []
    rest: list[CutRegion] = []
    for c in project.cuts:
        if c.source == CutSource.auto and latest.has(c.start, c.end):
            current.append(c)
        else:
            rest.append(c)
    cand = [c for c in rest if c.source == CutSource.auto]
    older = [_SpanIndex(h) for h in hist[:-1]]
    best: list[CutRegion] = []
    for idx in older:
        m = [c for c in cand if idx.has(c.start, c.end)]
        if len(m) > len(best):
            best = m
    stale = best if len(best) >= 2 and 2 * len(best) >= len(cand) else []
    stale_ids = {id(c) for c in stale}
    for c in cand:
        if id(c) in stale_ids:
            continue
        if any(_overlap(c.start, c.end, a, b) > SPAN_TOL for a, b in latest_spans):
            continue
        if any(idx.has(c.start, c.end) for idx in older):
            stale.append(c)
            stale_ids.add(id(c))
    user = [c for c in rest if id(c) not in stale_ids]
    return current, stale, user


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def infer_restored(project: Project, stale: list[CutRegion]) -> list[Span]:
    """Regions the user has un-cut: earlier restored spans plus everything the
    last recompute left cut (`cut_cover`: its automatic cuts and the user cuts
    it kept) — minus whatever the current cut list covers, so a region the user
    cut again stops being restored. (Bits the last recompute dropped were never
    cut, so they never count as restored.) Territory around a `stale` cut is
    skipped: there the visible cuts come from an older state (an undo), and the
    current territory's extra margins were never the user's choice."""
    territory = cut_cover(project)
    if stale:
        st = sorted((c.start, c.end) for c in stale)
        territory = [
            (s, e)
            for s, e in territory
            if not any(_overlap(s, e, a, b) > SPAN_TOL for a, b in st)
        ]
    cover = [(c.start, c.end) for c in project.cuts]
    restored = _subtract(_merge(list(project.restored_spans) + territory), cover)
    return [(s, e) for s, e in restored if e - s > SPAN_TOL]


def _auto_pieces(
    pure: list[CutRegion],
    user: list[Span],
    restored: list[Span],
    untouched: list[Span] = (),
) -> list[tuple[float, float, CutKind]]:
    """Automatic cuts minus the holes (user cuts + restored regions), with no
    slivers either way:
      * a cut that runs into a hole is in a pause the user edited, and the
        user's version of that pause stands: what the holes leave of it is
        dropped — the widened edge of a pause the user restored, the extra
        margin beside a cut the user trimmed. The one exception is a piece
        ≥ SLIVER_S that continues an `untouched` automatic cut (one the user
        never changed): the new settings merged that pause with the edited one,
        and it keeps following the settings;
      * a new automatic cut never leaves a kept island shorter than SLIVER_S
        between itself and a user cut or across a restored region — it pulls
        back (keeping more, never cutting what the user kept) and is dropped if
        that leaves less than SLIVER_S of it. Islands between two unchanged
        automatic cuts are the algorithm's own and left alone."""
    hs = _merge(user + restored)
    keep = _merge(list(untouched))
    keep_starts = [s for s, _ in keep]

    def continues(s: float, e: float) -> bool:
        i = max(bisect_right(keep_starts, s) - 1, 0)
        while i < len(keep) and keep[i][0] < e:
            if _overlap(s, e, keep[i][0], keep[i][1]) >= SLIVER_S:
                return True
            i += 1
        return False

    # [start, end, kind, start_is_pure_edge, end_is_pure_edge]
    raw: list[list] = []
    for c in pure:
        parts = _subtract([(c.start, c.end)], hs)
        whole = len(parts) == 1 and parts[0] == (c.start, c.end)
        for s, e in parts:
            if whole or (e - s >= SLIVER_S and continues(s, e)):
                raw.append([s, e, c.kind, s == c.start, e == c.end])

    ucov = _merge(list(user))
    u_starts = [s for s, _ in ucov]
    u_ends = [e for _, e in ucov]
    out: list[list] = []
    for s, e, kind, s_pure, e_pure in raw:
        s0, e0 = s, e
        # left: nearest cut edge at/before s — a user cut or the previous kept
        # automatic cut (an auto/auto island is handled here, from its right side)
        k = bisect_right(u_ends, s) - 1
        u_edge = u_ends[k] if k >= 0 else None
        a_edge = out[-1][1] if out else None
        if u_edge is not None and (a_edge is None or u_edge >= a_edge):
            edge, algorithmic = u_edge, False
        elif a_edge is not None:
            edge, algorithmic = a_edge, out[-1][4] and s_pure
        else:
            edge = None
        if edge is not None and 0 < s - edge < SLIVER_S and not algorithmic:
            s = edge + SLIVER_S
        # right: a user cut starting at/after e
        k = bisect_left(u_starts, e)
        if k < len(ucov) and 0 < u_starts[k] - e < SLIVER_S:
            e = u_starts[k] - SLIVER_S
        if (s, e) != (s0, e0):
            if e - s < SLIVER_S:
                continue
            s_pure, e_pure = s_pure and s == s0, e_pure and e == e0
        out.append([s, e, kind, s_pure, e_pure])
    return [(s, e, kind) for s, e, kind, _sp, _ep in out]


def _carry_identity(
    pieces: list[tuple[float, float, CutKind]],
    old: list[CutRegion],
    taken_ids: set[str],
) -> list[CutRegion]:
    """Build the new automatic cuts, keeping identity with the old ones they
    replace: a new cut mostly overlapping an old one (IoU ≥ ID_MATCH_IOU, best
    pairs first, one-to-one) keeps its id; an old cut's `transition` flag moves
    to the new cut it overlaps most."""
    olds = sorted(old, key=lambda c: (c.start, c.end))
    starts = [c.start for c in olds]
    maxlen = max((c.end - c.start for c in olds), default=0.0)

    def overlapping(s: float, e: float):
        i = bisect_left(starts, s - maxlen)
        j = bisect_left(starts, e)
        for k in range(i, j):
            ov = _overlap(s, e, olds[k].start, olds[k].end)
            if ov > 0:
                yield k, ov

    pairs: list[tuple[float, int, int]] = []
    best_for_old: dict[int, tuple[float, int]] = {}
    for n, (s, e, _kind) in enumerate(pieces):
        for k, ov in overlapping(s, e):
            o = olds[k]
            union = max(e, o.end) - min(s, o.start)
            iou = ov / union if union > 0 else 0.0
            if iou >= ID_MATCH_IOU:
                pairs.append((iou, n, k))
            if ov > best_for_old.get(k, (0.0, -1))[0]:
                best_for_old[k] = (ov, n)

    ids: dict[int, str] = {}
    used_old: set[int] = set()
    taken = set(taken_ids)
    for _iou, n, k in sorted(pairs, key=lambda p: -p[0]):
        if n in ids or k in used_old or olds[k].id in taken:
            continue
        ids[n] = olds[k].id
        used_old.add(k)
        taken.add(olds[k].id)
    transition = {n for k, (_ov, n) in best_for_old.items() if olds[k].transition}

    out: list[CutRegion] = []
    for n, (s, e, kind) in enumerate(pieces):
        cid = ids.get(n)
        while cid is None or (n not in ids and cid in taken):
            cid = f"auto-{uuid.uuid4().hex[:8]}"  # fresh, never clashing
        taken.add(cid)
        out.append(
            CutRegion(
                id=cid,
                start=s,
                end=e,
                source=CutSource.auto,
                kind=kind,
                transition=n in transition,
            )
        )
    return out


def reconcile_cuts(
    project: Project,
    gaps: list[SilenceGap],
    params: CutParams,
    *,
    reset: bool = False,
) -> None:
    """Move the clip to new (gaps, params): regenerate its automatic cuts while
    keeping every hand edit. Must run BEFORE silences/cut_params are replaced —
    the old state is what tells untouched automatic cuts from user edits.

    New cuts = user cuts ∪ the automatic cuts that stay clear of user cuts and
    restored regions (plus, of one that runs into them, the pieces continuing an
    untouched automatic cut — see `_auto_pieces`). `reset=True` discards all
    hand edits (user cuts, restored regions) and goes back to purely automatic
    cuts.
    """
    current, stale, user = split_user_cuts(project)
    if reset:
        restored: list[Span] = []
        user = []
        old_auto = list(project.cuts)  # any old cut may hand on its id/transition
    else:
        restored = infer_restored(project, stale)
        old_auto = current + stale
    user = [
        c if c.source == CutSource.manual else c.model_copy(update={"source": CutSource.manual})
        for c in user
    ]
    pure = build_auto_cuts(gaps, params)
    pieces = _auto_pieces(
        pure,
        [(c.start, c.end) for c in user],
        restored,
        [(c.start, c.end) for c in old_auto],
    )
    new_auto = _carry_identity(pieces, old_auto, {c.id for c in user})
    cuts = sorted(user + new_auto, key=lambda c: (c.start, c.end))

    emitted = [(c.start, c.end) for c in new_auto]
    # a no-op recompute shouldn't flush older entries; empty sets match nothing
    history = [h for h in auto_baselines(project) if h and h != emitted]
    project.auto_history = (history + [emitted])[-AUTO_HISTORY_MAX:]
    # everything cut right now: whatever of it the user later un-cuts is restored
    project.cut_cover = _merge([(c.start, c.end) for c in cuts])
    project.cuts = cuts
    project.silences = gaps
    project.cut_params = params
    project.restored_spans = restored


def merge_split_spans(left: list[Span], right: list[Span], t: float) -> list[Span]:
    """Span state (restored / auto cover) for re-joined halves: each half owns
    its side of `t`."""
    out = [(s, min(e, t)) for s, e in left if min(e, t) > s]
    out += [(max(s, t), e) for s, e in right if e > max(s, t)]
    return _merge(out)


def merge_split_history(left: Project, right: Project, t: float) -> list[list[Span]]:
    """Automatic-cut history for re-joined halves. The latest entry is both
    halves' latest spans, plus the clamped forms of spans crossing `t` —
    `merge_split_cuts` clamps such a cut at `t` unless both halves still hold
    it, and either form must still read as automatic."""
    lh, rh = auto_baselines(left), auto_baselines(right)
    l_last, r_last = (lh[-1] if lh else []), (rh[-1] if rh else [])
    latest = set(l_last) | set(r_last)
    for s, e in list(latest):
        if s < t < e:
            latest |= {(s, t), (t, e)}
    # a crossing cut whose halves were recomputed apart is stitched back (same
    # id) from the left's start and the right's end
    for ls, le in l_last:
        for rs, re_ in r_last:
            if ls < t < le and rs < t < re_:
                latest.add((ls, re_))
    older: list[list[Span]] = []
    for h in lh[:-1] + rh[:-1]:
        if h not in older:
            older.append(h)
    return (older + [sorted(latest)])[-AUTO_HISTORY_MAX:]


def _kept_from_removes(
    removes: list[tuple[float, float]], window: tuple[float, float]
) -> list[tuple[float, float]]:
    """Complement of the remove-spans within the clip's source window."""
    lo, hi = window
    if hi <= lo:
        return []
    merged = _merge([(max(lo, s), min(hi, e)) for s, e in removes])
    kept: list[tuple[float, float]] = []
    cursor = lo
    for s, e in merged:
        if s > cursor:
            kept.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < hi:
        kept.append((cursor, hi))
    return kept


def removed_word_spans(project: Project) -> list[tuple[float, float]]:
    """Spans of removed words, with consecutive removals bridged.

    A maximal run of adjacent removed words (in transcript order, with no kept
    word between them) becomes one span from the run's start to its end, so the
    inter-word gaps inside the run are cut too instead of surviving as
    fragments. A kept word breaks the run.
    """
    spans: list[tuple[float, float]] = []
    run: list[tuple[float, float]] = []

    def flush() -> None:
        valid = [(s, e) for s, e in run if e > s]
        if valid:
            spans.append((min(s for s, _ in valid), max(e for _, e in valid)))
        run.clear()

    for seg in project.segments:
        for w in seg.words:
            if w.removed:
                run.append((w.start, w.end))
            else:
                flush()
    flush()
    return spans


def project_removes(project: Project) -> list[tuple[float, float]]:
    return [(c.start, c.end) for c in project.cuts] + removed_word_spans(project)


def project_kept(project: Project) -> list[tuple[float, float]]:
    return _kept_from_removes(project_removes(project), project.window())


REMOVED_KINDS = ("manual", "words") + tuple(k.value for k in CutKind)


def removed_by_kind(project: Project) -> dict[str, float]:
    """Seconds of the clip's window removed, by what removed them: hand-made
    cuts (`manual`), removed words (`words`), then the automatic cuts by kind
    (`speech` pauses, `nonspeech` b-roll, `dead_air`, `head`, `tail`). Time
    that several remove is counted once, for the first of these, so the values
    add up to the clip's removed time. Unrounded."""
    lo, hi = project.window()
    groups: dict[str, list[Span]] = {k: [] for k in REMOVED_KINDS}
    for c in project.cuts:
        key = "manual" if c.source == CutSource.manual else c.kind.value
        groups[key].append((c.start, c.end))
    groups["words"] = removed_word_spans(project)
    claimed: list[Span] = []
    out: dict[str, float] = {}
    for key in REMOVED_KINDS:
        spans = _merge([(max(lo, s), min(hi, e)) for s, e in groups[key]])
        fresh = _subtract(spans, claimed)
        out[key] = sum(e - s for s, e in fresh)
        claimed = _merge(claimed + spans)
    return out


def project_stats(project: Project) -> dict:
    kept = project_kept(project)
    kept_total = sum(e - s for s, e in kept)
    dur = project.effective_duration()
    removed_words = sum(1 for seg in project.segments for w in seg.words if w.removed)
    return {
        "n_cuts": len(project.cuts),
        "removed_words": removed_words,
        "removed_s": round(dur - kept_total, 2),
        "final_s": round(kept_total, 2),
        "original_s": round(dur, 2),
        "removed_by_kind": {k: round(v, 2) for k, v in removed_by_kind(project).items()},
    }


def cuts_payload(project: Project) -> dict:
    return {
        "cut_params": project.cut_params.model_dump(),
        "silences": [g.model_dump() for g in project.silences],
        "cuts": [c.model_dump() for c in project.cuts],
        "word_cuts": [
            {"start": s, "end": e} for s, e in removed_word_spans(project)
        ],
        "kept": project_kept(project),
        "stats": project_stats(project),
    }


def is_transcribed(project: Project) -> bool:
    """Is there nothing left for the recogniser to do with the clip? It has
    words, or it is done without any: nothing was said in it, it is silent by
    nature (`Project.no_sound`), or it came from the library."""
    return bool(project.segments) or project.status == ProjectStatus.transcribed


def merge_split_cuts(
    left: list[CutRegion], right: list[CutRegion], t: float
) -> list[CutRegion]:
    """Cut list for re-joined split halves. Each half owns its side of `t` (both
    kept the full source-time list at split; edits since may have diverged), so
    take left's cuts clamped to [.., t] and right's clamped to [t, ..]. A cut
    that was ONE region before the split (same id on both sides, meeting exactly
    at t) is stitched back into a single region."""
    out: list[CutRegion] = []
    for c in left:
        s, e = c.start, min(c.end, t)
        if e - s > 1e-9:
            out.append(c.model_copy(update={"end": e}))
    for c in right:
        s, e = max(c.start, t), c.end
        if e - s <= 1e-9:
            continue
        twin = next((x for x in out if x.id == c.id and abs(x.end - s) < 1e-6), None)
        if twin is not None:
            twin.end = e
            continue
        # same id surviving on both sides but NOT adjacent → keep both pieces
        cid = c.id if all(x.id != c.id for x in out) else f"{c.id}-r"
        out.append(c.model_copy(update={"start": s, "id": cid}))
    return out


def merge_split_segments(
    left: list[Segment], right: list[Segment], t: float
) -> list[Segment]:
    """Per-word flags/text for re-joined halves: a word belongs to the half whose
    window held its midpoint (the same rule the UI uses to display it), so edits
    made on either half survive the merge. Falls back to left's copy when the
    halves diverged structurally (shouldn't happen — word lists are never
    rewritten)."""
    if len(left) != len(right):
        return left
    out: list[Segment] = []
    for ls, rs in zip(left, right):
        if ls.id != rs.id or len(ls.words) != len(rs.words):
            out.append(ls)
            continue
        words = [
            lw if (lw.start + lw.end) / 2 < t else rw
            for lw, rw in zip(ls.words, rs.words)
        ]
        text = "".join(w.text for w in words).strip() if words else ls.text
        out.append(Segment(id=ls.id, start=ls.start, end=ls.end, text=text, words=words))
    return out


def reel_transcript(reel: Reel, clips: list[Project]) -> dict:
    """Per-clip transcript + real detected silences for the reel-wide transcript
    editor. `clips` in running order; `offset` is the clip's cumulative original
    start (same basis as `reel_timeline`). Segments carry per-word removed/hidden;
    silences are the VAD non-speech spans; `kept` drives each silence row's state."""
    out_clips: list[dict] = []
    offset = 0.0
    for p in clips:
        lo, _hi = p.window()
        dur = p.effective_duration()
        out_clips.append(
            {
                "id": p.id,
                "name": p.name,
                "offset": round(offset, 3),
                "duration": dur,
                "src_in": round(lo, 3),
                "fps": p.fps,
                "transcribed": is_transcribed(p),
                "no_sound": p.no_sound,
                "asset_id": p.asset_id,
                "segments": [s.model_dump() for s in p.segments],
                "silences": [g.model_dump() for g in p.silences],
                "cuts": [c.model_dump() for c in p.cuts],
                "kept": project_kept(p),
            }
        )
        offset += dur
    return {"reel": reel.model_dump(), "clips": out_clips}


def reel_timeline(reel: Reel, clips: list[Project]) -> dict:
    """Unified-timeline payload: clips laid end-to-end by *original* duration.

    `clips` must already be in running order. Each clip's `offset` is its global
    start on the unified axis (cumulative original durations); cuts/word_cuts/kept
    stay clip-local — the frontend adds `offset` to place them. Totals aggregate
    across clips, with `final_s` = what the combined export will run.
    """
    out_clips: list[dict] = []
    offset = 0.0
    total_original = 0.0
    total_final = 0.0
    total_cuts = 0
    total_words = 0
    total_by_kind = dict.fromkeys(REMOVED_KINDS, 0.0)
    for p in clips:
        lo, _hi = p.window()
        dur = p.effective_duration()
        kept = project_kept(p)
        stats = project_stats(p)
        for k, v in removed_by_kind(p).items():
            total_by_kind[k] += v
        out_clips.append(
            {
                "id": p.id,
                "name": p.name,
                "duration": dur,
                "src_in": round(lo, 3),
                "offset": round(offset, 3),
                "width": p.width,
                "height": p.height,
                "fps": p.fps,
                "status": p.status.value,
                "language": p.language,
                "transcribed": is_transcribed(p),
                "no_sound": p.no_sound,
                "asset_id": p.asset_id,
                "cuts": [c.model_dump() for c in p.cuts],
                "word_cuts": [
                    {"start": s, "end": e} for s, e in removed_word_spans(p)
                ],
                "kept": kept,
                "stats": stats,
            }
        )
        offset += dur
        total_original += dur
        total_final += sum(e - s for s, e in kept)
        total_cuts += len(p.cuts)
        total_words += stats["removed_words"]
    return {
        "reel": reel.model_dump(),
        "clips": out_clips,
        "totals": {
            "n_clips": len(out_clips),
            "original_s": round(total_original, 2),
            "final_s": round(total_final, 2),
            "removed_s": round(total_original - total_final, 2),
            "n_cuts": total_cuts,
            "removed_words": total_words,
            "removed_by_kind": {k: round(v, 2) for k, v in total_by_kind.items()},
        },
    }
