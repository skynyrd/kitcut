from __future__ import annotations

import uuid

from .models import (
    CutKind,
    CutMode,
    CutParams,
    CutRegion,
    CutSource,
    Project,
    Reel,
    Segment,
    SilenceGap,
    SilenceKind,
)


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


def classify(gaps: list[tuple[float, float]], params: CutParams) -> list[SilenceGap]:
    """A non-speech gap is b-roll if long, else a speech pause."""
    broll_min = params.broll_min_ms / 1000
    return [
        SilenceGap(
            start=s,
            end=e,
            kind=SilenceKind.nonspeech if (e - s) >= broll_min else SilenceKind.speech,
        )
        for s, e in gaps
    ]


def _region(start: float, end: float, kind: SilenceKind) -> CutRegion:
    return CutRegion(
        id=f"auto-{uuid.uuid4().hex[:8]}",
        start=round(start, 3),
        end=round(end, 3),
        source=CutSource.auto,
        kind=CutKind(kind.value),
    )


def build_auto_cuts(gaps: list[SilenceGap], params: CutParams) -> list[CutRegion]:
    """Turn classified non-speech gaps into remove-regions per the params."""
    pad = params.pad_ms / 1000
    speech_min = params.speech_min_silence_ms / 1000
    broll_min = params.broll_min_ms / 1000
    broll_keep = params.broll_keep_ms / 1000

    cuts: list[CutRegion] = []
    for g in gaps:
        d = g.end - g.start
        as_pause = params.mode == CutMode.uniform or g.kind == SilenceKind.speech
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
            cuts.append(_region(cs, ce, g.kind))
    return cuts


def recompute_auto(
    project: Project, speech: list[tuple[float, float]]
) -> list[SilenceGap]:
    gaps = nonspeech_gaps(speech, project.duration)
    return classify(gaps, project.cut_params)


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
                "transcribed": bool(p.segments),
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
    for p in clips:
        lo, _hi = p.window()
        dur = p.effective_duration()
        kept = project_kept(p)
        stats = project_stats(p)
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
                "transcribed": bool(p.segments),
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
        },
    }
