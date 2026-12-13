from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field
from pydantic import model_validator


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
    `adaptive` keeps long non-speech with sound in it (b-roll/music); `uniform`
    cuts every gap. A long gap that is quiet (dead air, see `deadair.py`) is
    cut like a pause while `cut_dead_air` is on, in both modes. `trim_edges`
    cuts what comes before the clip's first speech and after its last, leaving
    `lead_in_ms` / `lead_out_ms` (in adaptive mode it stops at quiet speech the
    detector missed); a clip without speech is left whole by it.
    """

    mode: CutMode = CutMode.adaptive
    vad_threshold: float = 0.5  # Silero speech probability; higher = stricter
    speech_min_silence_ms: int = 400  # min non-speech gap to cut
    pad_ms: int = 80  # silence kept next to speech
    broll_min_ms: int = 2500  # non-speech longer than this = b-roll (or dead air)
    broll_keep_ms: int = 1500
    keep_nonspeech: bool = True  # keep long gaps that have sound in them (b-roll)
    cut_dead_air: bool = True  # cut long quiet gaps like a pause
    trim_edges: bool = True  # cut before the first speech and after the last
    lead_in_ms: int = 300  # kept before the first speech when trimming
    lead_out_ms: int = 400  # kept after the last speech when trimming


class SilenceKind(str, Enum):
    speech = "speech"  # a pause between speech
    nonspeech = "nonspeech"  # a long gap with sound or missed speech in it, or not measured
    dead_air = "dead_air"  # a long quiet gap
    head = "head"  # before the first speech of the clip
    tail = "tail"  # after the last speech of the clip


class SilenceGap(BaseModel):
    start: float
    end: float
    kind: SilenceKind = SilenceKind.speech


class CutSource(str, Enum):
    auto = "auto"
    manual = "manual"


class CutKind(str, Enum):
    """What an automatic cut removes (hand-made cuts use the first two). Only
    `nonspeech` is b-roll (the planner treats its edges as free); every other
    kind is a cut next to speech."""

    speech = "speech"  # a pause
    nonspeech = "nonspeech"  # b-roll
    dead_air = "dead_air"  # a long quiet stretch
    head = "head"  # before the first speech of the clip
    tail = "tail"  # after the last speech of the clip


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
    # a still picture (PNG, JPEG, WebP, a one-frame GIF): no length, no sound
    image = "image"
    # an animated picture (GIF, animated PNG or WebP): no sound, `duration` is
    # one pass through its frames, and it plays on repeat unless told otherwise
    gif = "gif"


class AssetOrigin(BaseModel):
    """Where a library asset came from."""

    type: Literal["upload", "folder", "link"] = "upload"
    path: str | None = None  # folder: the file in the drop folder it was copied from
    url: str | None = None  # link: the address it was downloaded from
    title: str | None = None  # link: the title of the page (when the site gives one)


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
    has_audio: bool = False  # older assets: whether they have an audio rate
    tags: list[str] = Field(default_factory=list)
    favorite: bool = False
    use_count: int = 0  # times inserted as a clip or put over a video
    last_used: float | None = None  # epoch seconds of the last use
    origin: AssetOrigin = Field(default_factory=AssetOrigin)
    # default trim in seconds of the file: every use starts from this part
    trim_in: float = 0.0
    trim_out: float | None = None  # None = to the end
    # recognises the same file when it comes in again (see library.fingerprint)
    fingerprint: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _older_asset_files(cls, data):
        # assets stored before `has_audio` existed: an audio rate means sound
        if isinstance(data, dict) and "has_audio" not in data:
            data = {**data, "has_audio": data.get("audio_rate") is not None}
        return data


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
    # [size, mtime, how they were read] fingerprint they were probed under (None = never probed)
    start_tc: str | None = None
    nb_frames: int | None = None
    probe_fp: list[int] | None = None
    language: str | None = None
    aligned: bool = False
    align_error: str | None = None
    status: ProjectStatus = ProjectStatus.created
    error: str | None = None
    # silent by nature (`sources.no_sound`), found when the clip is processed:
    # "no_track" (the original has no sound stream) or "silent_track" (its
    # sound is digital silence throughout). Nothing is recognised in it and
    # nothing cuts it automatically: it is kept whole unless cut by hand.
    no_sound: Literal["no_track", "silent_track"] | None = None
    # when its words were last recognised (epoch seconds; None for a clip
    # recognised before this was kept). Proofreading counts the clip as not
    # read when this is later than its reading of it.
    transcribed_at: float | None = None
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


class ReelOverlay(BaseModel):
    """A library asset shown over a clip of a reel (see `overlays.py`)."""

    id: str
    asset_id: str
    clip_id: str                  # the clip it is attached to
    at: float                     # source seconds of that clip where it starts (so it moves with the cut)
    duration: float | None = None # seconds shown; None: the asset's own trimmed length (still images: 3 s)
    asset_in: float | None = None # where in the asset it starts; None: the asset's trim_in
    mode: Literal["over", "full"] = "over"   # in a box over the picture | covering the whole picture
    x: float = 0.5                # centre of the box, fractions of the frame (0..1)
    y: float = 0.5
    w: float = 0.4                # width of the box as a fraction of the frame width
    volume: float = 1.0           # the asset's own sound; 0 = silent
    duck_db: float = 0.0          # lower the speaker's sound by this much while it plays
    loop: bool = False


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
    # library assets shown over the clips (kept in step with splits, merges
    # and removed clips by `overlays.py`)
    overlays: list[ReelOverlay] = Field(default_factory=list)
