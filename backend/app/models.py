from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Word(BaseModel):
    text: str
    start: float
    end: float
    removed: bool = False  # cut from the video (footage trimmed) + dropped from subtitles
    hidden: bool = False  # dropped from transcript + subtitles only; video kept untouched


class Segment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)


class CutMode(str, Enum):
    uniform = "uniform"
    adaptive = "adaptive"


class CutParams(BaseModel):
    """Configurable cut intensity over VAD speech detection.

    Speech (Silero VAD) is kept; non-speech gaps are candidates to cut.
    `adaptive` keeps long non-speech (b-roll/music); `uniform` cuts every gap.
    """

    mode: CutMode = CutMode.adaptive
    vad_threshold: float = 0.5  # Silero speech probability; higher = stricter
    speech_min_silence_ms: int = 400  # min non-speech gap to cut
    pad_ms: int = 80  # silence kept next to speech
    broll_min_ms: int = 2500  # non-speech longer than this = b-roll
    broll_keep_ms: int = 1500
    keep_nonspeech: bool = True


class SilenceKind(str, Enum):
    speech = "speech"
    nonspeech = "nonspeech"


class SilenceGap(BaseModel):
    start: float
    end: float
    kind: SilenceKind = SilenceKind.speech


class CutSource(str, Enum):
    auto = "auto"
    manual = "manual"


class CutKind(str, Enum):
    speech = "speech"
    nonspeech = "nonspeech"


class CutRegion(BaseModel):
    """A span of the source timeline to be REMOVED."""

    id: str
    start: float
    end: float
    source: CutSource = CutSource.auto
    kind: CutKind = CutKind.speech
    transition: bool = False  # add a Slide+swipe at the join this cut leaves behind


class ProjectStatus(str, Enum):
    created = "created"
    extracting = "extracting"
    transcribing = "transcribing"
    transcribed = "transcribed"
    error = "error"


class AssetKind(str, Enum):
    video = "video"
    audio = "audio"


class LibraryAsset(BaseModel):
    """A named, reusable snippet (gag clip, stinger, SFX) uploaded once into the
    global library (`media/library/<id>/`) and dropped into any reel. The library
    keeps its own COPY of the file, so it survives the original moving."""

    id: str
    name: str
    kind: AssetKind
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    audio_rate: int | None = None
    source_filename: str
    created_at: float = 0.0


class Project(BaseModel):
    id: str
    name: str
    source_filename: str
    reel_id: str | None = None
    # set when this clip is an inserted library asset (source symlinks the
    # library copy); the UI badges these and skips them in "transcribe all"
    asset_id: str | None = None
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    audio_rate: int | None = None
    proxy_ready: bool = False  # populated on read from proxy.mp4 existence (preview-only)
    # per-source ffprobe results cached for export (phase 22.2): start timecode +
    # true video frame count never change for a given file; `probe_fp` is the
    # [size, mtime] fingerprint they were probed under (None = never probed)
    start_tc: str | None = None
    nb_frames: int | None = None
    probe_fp: list[int] | None = None
    language: str | None = None
    aligned: bool = False
    align_error: str | None = None
    status: ProjectStatus = ProjectStatus.created
    error: str | None = None
    # Source-window trim (phase 21): only [src_in, src_out] of the source is
    # visible/kept. All per-clip data (words, cuts, silences, speech_regions)
    # stays in SOURCE time — the window just clamps it. A split duplicates the
    # Project (same source via symlinks) and sets the halves' windows.
    src_in: float = 0.0
    src_out: float | None = None  # None = source end
    segments: list[Segment] = Field(default_factory=list)
    silences: list[SilenceGap] = Field(default_factory=list)
    speech_regions: list[tuple[float, float]] = Field(default_factory=list)
    speech_threshold: float | None = None  # vad_threshold used for speech_regions
    # memoized VAD runs keyed by threshold (str for JSON), capped at ~8 entries —
    # slider back-and-forth over seen thresholds never re-runs Silero
    speech_regions_cache: dict[str, list[tuple[float, float]]] = Field(
        default_factory=dict
    )
    cuts: list[CutRegion] = Field(default_factory=list)
    # `silences` + `cut_params` are the state the current automatic cuts were
    # built from; they only change together, through `cuts.reconcile_cuts`.
    cut_params: CutParams = Field(default_factory=CutParams)
    # Hand-edit preservation (see `cuts.reconcile_cuts`), all in source time.
    # `restored_spans`: regions the user un-cut (deleted or shrank a cut there) —
    # a recompute never auto-cuts inside them again. Cleared only by the
    # reset-to-automatic endpoints.
    restored_spans: list[tuple[float, float]] = Field(default_factory=list)
    # spans of the automatic cuts emitted by the last few recomputes, most recent
    # last: a cut still matching one of these is untouched (regenerated on the
    # next recompute); anything else is a user edit and is kept.
    auto_history: list[list[tuple[float, float]]] | None = None
    # everything that was cut right after the last recompute (automatic cuts and
    # the user cuts it kept): whatever of it the user later leaves uncovered was
    # restored by them. For both: None = not recomputed since these fields
    # existed → rebuilt from silences + cut_params (what the old code emitted).
    cut_cover: list[tuple[float, float]] | None = None

    def window(self) -> tuple[float, float]:
        """The effective [in, out] source window, clamped to the duration."""
        dur = self.duration or 0.0
        lo = max(0.0, min(self.src_in, dur))
        hi = dur if self.src_out is None else max(lo, min(self.src_out, dur))
        return lo, hi

    def effective_duration(self) -> float:
        lo, hi = self.window()
        return hi - lo


class PlanSettings(BaseModel):
    """How the cuts of a reel are made to sound (see `engine/plan.py`)."""

    # pauses left at the cuts: "tight" (short everywhere), "balanced" (tight inside
    # a sentence, a short natural pause between sentences), "natural" (more air)
    feel: Literal["tight", "balanced", "natural"] = "balanced"
    breaths: Literal["remove", "keep"] = "remove"  # breaths in the pauses at cuts


class Reel(BaseModel):
    """An ordered collection of clips (Projects) edited and exported together.

    `clip_ids` is the running order — it drives both the unified timeline and
    the combined FCPXML spine. `default_cut_params` is the reel-wide setting
    applied when the user edits with "apply to all videos".
    """

    id: str
    name: str
    clip_ids: list[str] = Field(default_factory=list)
    default_cut_params: CutParams = Field(default_factory=CutParams)
    # left-clip ids whose *following* clip-to-clip transition is suppressed
    # (clip junctions are auto-on by default; this is the per-junction opt-out)
    disabled_junctions: list[str] = Field(default_factory=list)
    # speech-recognition language last chosen for this reel's processing run
    # (None = auto-detect); the next run without an explicit language uses it
    language: str | None = None
    plan_settings: PlanSettings = Field(default_factory=PlanSettings)
    # what the user changed about single cuts after hearing them, by the cut's
    # key (`engine.plan.Seam.key`): `engine.plan.SeamAdjust` fields
    seam_adjust: dict[str, dict] = Field(default_factory=dict)
