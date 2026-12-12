from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape as _xml_escape

from . import cuts as cutlib
from . import ffmpeg_utils
from . import storage
from .models import Project, Reel, Segment

# Built-in "Slide" transition + the auto Audio Crossfade FCP pairs with it. These
# uids are stable FCP identifiers (reverse-engineered from a real Export XML); FCP
# resolves the effect by uid, not the localized display name.
SLIDE_EFFECT_UID = "FxPlug:6AAB0D54-FCD8-4EBD-A62D-D352A5ED1648"
AUDIO_XFADE_UID = "FFAudioTransition"
TRANSITION_FRAMES = 6  # transition length, in sequence frames
SFX_FILENAME = "Air Swipe 05.wav"  # connected swipe sound, resolved in storage.BASE_DIR


_XML_FORBIDDEN = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def escape(text: str) -> str:
    """Text made safe for the document, inside an attribute or between tags.
    Besides & < >, the double quote is written as an entity: a quote in a
    transcript ("evet" dedi) or in a file name would otherwise end the
    attribute it sits in and make the whole document unreadable. Control
    characters that XML does not allow are dropped."""
    return _xml_escape(_XML_FORBIDDEN.sub("", text), {'"': "&quot;"})


def _sfx_source() -> Path | None:
    """The swipe sound file, or None when it isn't present (transitions still emit
    their video Slide; only the SFX is skipped)."""
    p = storage.BASE_DIR / SFX_FILENAME
    return p if p.exists() else None


# How the cached values were read. 2: frames hidden by an edit list are not
# counted (`ffmpeg_utils.video_frame_count`); values cached before are read
# again the next time the original is reachable.
PROBE_VERSION = 2


def _probe_meta(clip: Project, src: Path) -> tuple[str | None, int | None]:
    """Cached (start_timecode, video_frame_count) for the clip's source — these
    never change for a given file, but were ffprobed twice per clip on EVERY
    export (phase 22.2). Probes only when the [size, mtime, PROBE_VERSION]
    fingerprint is new, and persists onto the Project when it already lives on
    disk (unit-test Projects stay in-memory)."""
    try:
        st = src.stat()
        fp = [int(st.st_size), int(st.st_mtime), PROBE_VERSION]
    except OSError:
        fp = None
    if fp is None and clip.probe_fp is not None:
        # the original is unreachable (drive unplugged): the values read while
        # it was connected still describe it — probing now would return None
        # and shift every clip in the export
        return clip.start_tc, clip.nb_frames
    if fp is None or clip.probe_fp != fp:
        clip.start_tc = ffmpeg_utils.start_timecode(src)
        clip.nb_frames = ffmpeg_utils.video_frame_count(src)
        clip.probe_fp = fp
        if fp is not None and storage.project_json_path(clip.id).exists():
            # stored on the clip as it is on disk now, not on this copy: the
            # probe took a while, and an edit saved meanwhile must not be undone
            latest = storage.load_project(clip.id) or clip
            latest.start_tc, latest.nb_frames, latest.probe_fp = clip.start_tc, clip.nb_frames, fp
            storage.save_project(latest)
    return clip.start_tc, clip.nb_frames


def _segment_text(seg: Segment) -> str:
    if seg.words:
        return "".join(
            w.text for w in seg.words if not w.removed and not w.hidden
        ).strip()
    return seg.text.strip()


def _frame_duration(fps: float) -> tuple[int, int]:
    """(numerator, denominator) seconds-per-frame for FCPXML."""
    for target, fd in (
        (23.976, (1001, 24000)),
        (29.97, (1001, 30000)),
        (59.94, (1001, 60000)),
    ):
        if abs(fps - target) < 0.03:
            return fd
    f = max(1, round(fps))
    return (100, f * 100)


def _tf(frames: int, fd: tuple[int, int]) -> str:
    """Frame index -> rational time string, e.g. '2318749433/30000s'."""
    return f"{frames * fd[0]}/{fd[1]}s"


def _nearest(x: Fraction) -> int:
    """Round half up — exact and shift-invariant (nearest(x + n) == nearest(x) + n),
    so 'frames to the out point' and 'out frame − in frame' always agree."""
    return math.floor(x + Fraction(1, 2))


def _to_frames(seconds: float, fd: tuple[int, int]) -> int:
    """Nearest frame boundary to `seconds` on the `fd` grid (exact arithmetic —
    no float drift on long sources)."""
    return max(0, _nearest(Fraction(seconds) * fd[1] / fd[0]))


def _frame_s(fd: tuple[int, int]) -> Fraction:
    """One frame of the `fd` grid, in seconds (exact)."""
    return Fraction(fd[0], fd[1])


def _seq_audio_rate(hz: int) -> str:
    return "44.1k" if hz == 44100 else f"{round(hz / 1000)}k"


def _timecode_frames(tc: str, nominal_fps: int) -> tuple[int, bool]:
    """Parse 'HH:MM:SS;FF' (drop-frame) / 'HH:MM:SS:FF' (non-drop) into the
    absolute frame index Final Cut uses to anchor the media. Returns
    (frame_index, is_drop_frame)."""
    drop = ";" in tc
    parts = re.split(r"[:;.]", tc.strip())
    if len(parts) != 4:
        return 0, False
    try:
        h, m, s, f = (int(p) for p in parts)
    except ValueError:
        return 0, False
    naive = (h * 3600 + m * 60 + s) * nominal_fps + f
    if drop:
        drop_per_min = 2 if nominal_fps == 30 else (4 if nominal_fps == 60 else 0)
        total_min = h * 60 + m
        naive -= drop_per_min * (total_min - total_min // 10)
    return naive, drop


@dataclass(frozen=True)
class ClipGrid:
    """How Final Cut sees one clip's frames.

    fd:       one source frame in seconds, (num, den)
    t0:       the start timecode as a frame index on that grid (0 without one);
              Final Cut places the media there, so in points are t0 + frame
    tcfmt:    "DF" or "NDF"
    n_frames: the true number of video frames (the asset's duration)
    """

    fd: tuple[int, int]
    t0: int
    tcfmt: str
    n_frames: int


def clip_grid(project: Project, source_path: Path) -> ClipGrid:
    """The one place that decides a clip's frame grid, used by every export.

    Anchors to the source's start timecode: Final Cut places the media there,
    so clip in/out points must be timecode-relative, not 0-based. Drop-frame
    timecode only exists for 29.97/59.94; DJI &c. report a slightly off fps
    (e.g. 29.939) that would otherwise format as 30 NDF and make Final Cut
    reject tcFormat="DF", so a DF timecode selects the true 29.97/59.94 grid.
    The frame count is the video stream's own: the container duration can be
    longer (audio padding), which over-declares frames and makes Final Cut
    reject edits that reach past the last real frame ("no respective media")."""
    fps = project.fps or 25.0
    fd = _frame_duration(fps)
    tc, nb_frames = _probe_meta(project, source_path)
    if tc:
        t0, drop = _timecode_frames(tc, max(1, round(fps)))
    else:
        t0, drop = 0, False
    if drop:
        fd = (1001, 60000) if round(fps) >= 50 else (1001, 30000)
    n_frames = nb_frames or int((project.duration or 0.0) * fd[1] / fd[0])
    return ClipGrid(fd=fd, t0=t0, tcfmt="DF" if drop else "NDF", n_frames=n_frames)


# Subtitle wrapping: a single Basic Title line runs off-screen past ~60 chars at
# fontSize 60 in the 1080-based title coordinate space. Longer lines are broken at
# word boundaries into balanced lines, and the title is nudged up one line height
# per extra line so the block stays on screen.
WRAP_MAX_LINE = 60  # max chars before a subtitle is wrapped to another line
SUB_BASE_Y = -466  # title Position Y for a single line
SUB_LINE_Y = 80  # move up this much per additional line (1 line → -466, 2 → -386)


def _wrap_subtitle(text: str) -> tuple[str, int]:
    """Break an over-long subtitle into balanced word-wrapped lines (joined by a
    newline). Returns (wrapped_text, line_count). Short text is returned unchanged."""
    if len(text) <= WRAP_MAX_LINE:
        return text, 1
    words = text.split()
    n = max(1, math.ceil(len(text) / WRAP_MAX_LINE))
    target = len(text) / n  # aim for evenly-balanced lines
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        # break early once the current line reaches the balanced target, but always
        # leave enough words for the remaining lines (never exceed n lines)
        if cur and len(cand) > target and len(lines) < n - 1:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return "\n".join(lines), len(lines)


def _style_def(style_id: int) -> str:
    # White text + a soft drop shadow AND a thin dark outer stroke for contrast.
    # strokeWidth is NEGATIVE so the outline is drawn outside the glyph edge — a
    # positive width fills thin glyphs and turns them black. backgroundColor is
    # caption-only in FCP (Basic Title can't draw a box) but is kept for iTT mode.
    return (
        f'<text-style-def id="ts{style_id}">'
        '<text-style font="Helvetica" fontSize="60" fontFace="Regular" '
        'fontColor="1 1 1 1" strokeColor="0.0196078 0.00392019 4.00471e-05 1" '
        'strokeWidth="-1.5" shadowColor="0 0 0 0.9" shadowOffset="6 315" '
        'shadowBlurRadius="10" backgroundColor="0 0 0 0.5" '
        'alignment="center"/></text-style-def>'
    )


def _subtitle_piece(
    use_title: bool,
    lang: str,
    style_id: int,
    off: str,
    dur: str,
    text: str,
    effect_ref: str = "r3",
) -> str:
    """One subtitle child of an asset-clip — a Basic Title or an iTT caption.
    Over-long text is word-wrapped; titles move up one line per extra line so a
    multi-line block doesn't overflow the bottom of frame."""
    wrapped, n_lines = _wrap_subtitle(text)
    return _subtitle_lines(use_title, lang, style_id, off, dur, text, wrapped, n_lines, effect_ref)


def _subtitle_lines(
    use_title: bool,
    lang: str,
    style_id: int,
    off: str,
    dur: str,
    text: str,
    wrapped: str,
    n_lines: int,
    effect_ref: str = "r3",
) -> str:
    """`_subtitle_piece` for text already broken into `n_lines` lines
    (`wrapped`, joined by newlines); `text` is the one-line text."""
    style_def = _style_def(style_id)
    name = escape(text[:40])  # menu label: original (single-line) text
    body = escape(wrapped)  # may contain newlines → multi-line in FCP
    if use_title:
        pos_y = SUB_BASE_Y + SUB_LINE_Y * (n_lines - 1)
        return (
            f'            <title ref="{effect_ref}" lane="1" name="{name}" '
            f'offset="{off}" start="3600s" duration="{dur}">\n'
            '              <param name="Position" '
            f'key="9999/999166631/999166633/1/100/101" value="0 {pos_y}"/>\n'
            "              <text><text-style "
            f'ref="ts{style_id}">{body}</text-style></text>\n'
            f"              {style_def}\n"
            "            </title>"
        )
    return (
        f'            <caption lane="1" name="{name}" '
        f'offset="{off}" duration="{dur}" '
        f'role="iTT?captionFormat=ITT.{lang}">\n'
        '              <text placement="bottom"><text-style '
        f'ref="ts{style_id}">{body}</text-style></text>\n'
        f"              {style_def}\n"
        "            </caption>"
    )


def asset_sound(clip: Project, fmt_id: str) -> str:
    """What a clip's asset says about its sound (with its format, which sits
    between): the sound stream of the original, or none for an original
    without one (`audio_rate` was read as None when the clip was added), so
    that Final Cut is not told of sound that is not there."""
    if clip.audio_rate is None:
        return f'hasAudio="0" format="{fmt_id}"'
    return (f'hasAudio="1" format="{fmt_id}" audioSources="1" audioChannels="2" '
            f'audioRate="{clip.audio_rate or 48000}"')


def build_fcpxml(
    project: Project, source_path: Path, subtitle_mode: str = "title"
) -> str:
    width = project.width or 1920
    height = project.height or 1080
    audio_rate = project.audio_rate or 48000

    # timecode anchor, drop-frame grid and true frame count: see clip_grid
    grid = clip_grid(project, source_path)
    fd, t0, tcfmt, asset_dur_frames = grid.fd, grid.t0, grid.tcfmt, grid.n_frames

    kept = cutlib.project_kept(project)
    if not kept:
        kept = [project.window()]

    src_url = "file://" + quote(str(source_path.resolve()))
    name = escape(project.name)

    lang = project.language or "en"
    use_title = subtitle_mode == "title"
    clips: list[str] = []
    pos = 0  # cumulative timeline position, in frames
    style_id = 0
    for i, (s, e) in enumerate(kept):
        # In AND out snap to their own nearest frame boundary (rounding the start
        # and the length separately put the out point up to a frame off). Kept
        # intervals are disjoint and rounding is monotonic, so consecutive pieces
        # can abut but never overlap; a piece that rounds to nothing is dropped.
        in_frames = _to_frames(s, fd)
        # clamp so the source range can't run past the asset's media
        out_frames = min(_to_frames(e, fd), asset_dur_frames)
        len_frames = out_frames - in_frames
        if len_frames <= 0:
            continue
        open_tag = (
            f'          <asset-clip ref="r2" name="clip{i + 1}" '
            f'offset="{_tf(t0 + pos, fd)}" start="{_tf(t0 + in_frames, fd)}" '
            f'duration="{_tf(len_frames, fd)}" tcFormat="{tcfmt}"'
        )
        # One subtitle piece per kept clip the segment OVERLAPS, so a subtitle
        # that spans a cut still shows on both sides of the cut. Each piece snaps
        # the same way as the clip and never outlives it.
        subs: list[str] = []
        for seg in project.segments:
            ov_s = max(seg.start, s)
            ov_e = min(seg.end, e)
            if ov_e <= ov_s:
                continue
            sub_in = max(_to_frames(ov_s, fd), in_frames)
            sub_out = min(_to_frames(ov_e, fd), out_frames)
            if sub_out <= sub_in:
                continue
            text = _segment_text(seg)
            if not text:
                continue
            style_id += 1
            off = _tf(t0 + sub_in, fd)
            dur = _tf(sub_out - sub_in, fd)
            subs.append(_subtitle_piece(use_title, lang, style_id, off, dur, text))
        if subs:
            clips.append(open_tag + ">\n" + "\n".join(subs) + "\n          </asset-clip>")
        else:
            clips.append(open_tag + "/>")
        pos += len_frames
    spine = "\n".join(clips)

    asset_start = _tf(t0, fd)
    asset_dur = _tf(asset_dur_frames, fd)
    effect_res = (
        '    <effect id="r3" name="Basic Title" '
        'uid=".../Titles.localized/Bumper:Opener.localized/'
        'Basic Title.localized/Basic Title.moti"/>\n'
        if use_title
        else ""
    )

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE fcpxml>\n"
        '<fcpxml version="1.9">\n'
        "  <resources>\n"
        f'    <format id="r1" name="FFVideoFormatRateUndefined" '
        f'frameDuration="{fd[0]}/{fd[1]}s" width="{width}" height="{height}" '
        'colorSpace="1-1-1 (Rec. 709)"/>\n'
        f'    <asset id="r2" name="{name}" start="{asset_start}" '
        f'duration="{asset_dur}" hasVideo="1" {asset_sound(project, "r1")}>\n'
        f'      <media-rep kind="original-media" src="{src_url}"/>\n'
        "    </asset>\n"
        f"{effect_res}"
        "  </resources>\n"
        "  <library>\n"
        '    <event name="kitcut">\n'
        f'      <project name="{name} (kitcut)">\n'
        f'        <sequence format="r1" tcStart="0s" tcFormat="{tcfmt}" '
        f'audioLayout="stereo" audioRate="{_seq_audio_rate(audio_rate)}">\n'
        "          <spine>\n"
        f"{spine}\n"
        "          </spine>\n"
        "        </sequence>\n"
        "      </project>\n"
        "    </event>\n"
        "  </library>\n"
        "</fcpxml>\n"
    )


def _render_asset_clip(open_tag: str, children: list[str]) -> str:
    if children:
        return open_tag + ">\n" + "\n".join(children) + "\n          </asset-clip>"
    return open_tag + "/>"


def _render_transition(off_frames: int, seq_fd: tuple[int, int]) -> str:
    """A 6-frame built-in Slide, centered on the edit, plus the Audio Crossfade FCP
    pairs with it. The params are deliberately omitted: Final Cut *exports* popup
    params as 'index (Label)' (e.g. '2 (Right)') but its *importer* rejects that
    form ('Encountered an unexpected value'), so we let the Slide use its defaults."""
    return (
        f'          <transition name="Slide" offset="{_tf(off_frames, seq_fd)}" '
        f'duration="{_tf(TRANSITION_FRAMES, seq_fd)}">\n'
        '            <filter-video ref="rSlide" name="Slide"/>\n'
        '            <filter-audio ref="rAudX" name="Audio Crossfade"/>\n'
        "          </transition>"
    )


def _render_sfx_child(
    rec: dict, half: int, seq_fd: tuple[int, int], dur_str: str, lane: int = -1
) -> str:
    """Connected swipe sound (lane -1 unless that lane is taken), nested in the
    preceding clip and anchored at the transition's first frame (= 3 frames
    before that clip's out-point)."""
    sd = _frame_s(seq_fd)
    parent_start = (rec["t0"] + rec["in_frames"]) * _frame_s(rec["fd"])  # local time
    off_frames = _nearest((parent_start + (rec["len_frames"] - half) * sd) / sd)
    return (
        f'            <asset-clip ref="rSfx" lane="{lane}" offset="{_tf(off_frames, seq_fd)}" '
        f'name="Air Swipe 05" duration="{dur_str}" format="rSfxF" audioRole="dialogue"/>'
    )


def build_reel_fcpxml(
    reel: Reel,
    clips: list[tuple[Project, Path]],
    subtitle_mode: str = "title",
    transitions: bool = True,
) -> str:
    """One Final Cut sequence concatenating every clip's kept intervals in order.

    Each clip contributes its own `<format>`+`<asset>` (sources may differ in
    fps/resolution); the spine references them with offsets that accumulate
    across the whole reel. Timeline times (offset/duration, and subtitle offsets
    inside a clip) use the sequence frame grid; source in-points (`start`) use
    each clip's own grid + timecode anchor `t0`. Mixed frame rates are conformed
    by FCP. In points land within half a clip frame of the kept start, out
    points (start + duration) within half a sequence frame of the kept end.
    """
    if not clips:
        raise ValueError("reel has no videos to export")

    use_title = subtitle_mode == "title"
    first_clip, first_src = clips[0]
    seq_fps = first_clip.fps or 25.0
    seq_fd = _frame_duration(seq_fps)
    _tc0, _ = _probe_meta(first_clip, first_src)
    if _tc0 and ";" in _tc0:  # drop-frame → true 29.97/59.94 grid (matches format f0)
        seq_fd = (1001, 60000) if round(seq_fps) >= 50 else (1001, 30000)
    seq_audio_rate = first_clip.audio_rate or 48000

    # Master gate. Junctions need 2+ clips (implied by a junction existing); internal
    # cut-joins can occur in a single-clip reel too, so don't gate on clip count here.
    add_transitions = transitions
    half = TRANSITION_FRAMES // 2
    sfx_src = _sfx_source() if add_transitions else None
    if sfx_src is not None:
        sfx_meta = ffmpeg_utils.probe(sfx_src)
        sfx_rate = sfx_meta.get("audio_rate") or 44100
        sfx_dur_str = _tf(
            max(1, _to_frames(sfx_meta.get("duration") or 0.0, seq_fd)), seq_fd
        )
        sfx_url = "file://" + quote(str(sfx_src.resolve()))

    resources: list[str] = []
    style_id = 0
    seq_tcfmt = "NDF"
    # Pass 1: per-clip raw intervals (timeline offset + handle trimming applied
    # later, once we know where the clip-to-clip junctions are).
    clips_meta: list[dict] = []

    for idx, (clip, src) in enumerate(clips):
        width = clip.width or 1920
        height = clip.height or 1080
        lang = clip.language or "en"

        grid = clip_grid(clip, src)  # timecode anchor, DF grid, true frame count
        fd, t0, tcfmt, asset_dur_frames = grid.fd, grid.t0, grid.tcfmt, grid.n_frames
        if idx == 0:
            seq_tcfmt = tcfmt

        fmt_id, asset_id = f"f{idx}", f"a{idx}"
        src_url = "file://" + quote(str(src.resolve()))
        name = escape(clip.name)
        resources.append(
            f'    <format id="{fmt_id}" name="FFVideoFormatRateUndefined" '
            f'frameDuration="{fd[0]}/{fd[1]}s" width="{width}" height="{height}" '
            'colorSpace="1-1-1 (Rec. 709)"/>\n'
            f'    <asset id="{asset_id}" name="{name}" start="{_tf(t0, fd)}" '
            f'duration="{_tf(asset_dur_frames, fd)}" hasVideo="1" {asset_sound(clip, fmt_id)}>\n'
            f'      <media-rep kind="original-media" src="{src_url}"/>\n'
            "    </asset>\n"
        )

        kept = cutlib.project_kept(clip) or [clip.window()]
        # starts of cuts the user opted into a transition for; a kept interval whose
        # left edge sits on one of these carries an internal-join transition.
        tstarts = [c.start for c in clip.cuts if c.transition]
        prev_e: float | None = None
        intervals: list[dict] = []
        cd, sd = _frame_s(fd), _frame_s(seq_fd)
        asset_end = asset_dur_frames * cd  # media end, source seconds after t0
        ins = [_to_frames(s, fd) for s, _ in kept]
        for j, (s, e) in enumerate(kept):
            # In point: nearest frame of the CLIP's grid to s. Length: whole
            # SEQUENCE frames (it's a timeline duration), the count that puts the
            # out point nearest to e — within half a seq frame, i.e. half a source
            # frame when the grids match. (Rounding the length on its own put the
            # out point up to a frame off.)
            in_frames = ins[j]
            in_s = in_frames * cd
            raw_len = _nearest((Fraction(e) - in_s) / sd)
            # clamp so the source range can't run past the asset's media (rounding
            # can push the last kept interval ~1 frame over → FCP "no respective
            # media") nor, when the grids differ, into the next kept piece's range
            limit = asset_end if j + 1 == len(kept) else min(asset_end, ins[j + 1] * cd)
            raw_len = min(raw_len, math.floor((limit - in_s) / sd))
            if raw_len <= 0:
                continue
            trans_before = prev_e is not None and any(
                abs(prev_e - cs) < 1e-4 for cs in tstarts
            )
            prev_e = e
            # subtitle spans; rendered in pass 2 against the final (trimmed) edit
            sub_spans: list[tuple[float, float, str]] = []
            for seg in clip.segments:
                ov_s = max(seg.start, s)
                ov_e = min(seg.end, e)
                if ov_e <= ov_s:
                    continue
                text = _segment_text(seg)
                if text:
                    sub_spans.append((ov_s, ov_e, text))
            intervals.append(
                {
                    "in_frames": in_frames,
                    "raw_len": raw_len,
                    "sub_spans": sub_spans,
                    "trans_before": trans_before,
                }
            )
        clips_meta.append(
            {"fd": fd, "t0": t0, "tcfmt": tcfmt, "asset_id": asset_id,
             "name": name, "lang": lang, "intervals": intervals}
        )

    # Flatten every non-empty interval into one ordered list — each adjacent pair is
    # a "seam". A seam is a clip-to-clip junction (different clips) or an internal
    # cut-join (same clip, where a silence was removed). Both carry the SAME Slide.
    flat: list[tuple[int, dict]] = [
        (i, iv) for i, m in enumerate(clips_meta) for iv in m["intervals"]
    ]
    clip_ids = [clip.id for clip, _ in clips]
    disabled = set(reel.disabled_junctions)

    # Decide which seams get a transition + the per-record handle trims. A centered
    # transition needs `half` frames of handle on each side; whole/edge intervals
    # have none, so we trim `half` off the inside of each boundary interval — those
    # trimmed frames become the handle FCP slides into.
    seam_on = [False] * len(flat)  # seam_on[k] → transition before flat[k]
    trim_left = [0] * len(flat)
    trim_right = [0] * len(flat)
    if add_transitions:
        for k in range(1, len(flat)):
            (ai, aiv), (bi, biv) = flat[k - 1], flat[k]
            # ≥ a full transition of frames so an edge can give head+tail and stay >0
            if (
                aiv["raw_len"] < 2 * TRANSITION_FRAMES
                or biv["raw_len"] < 2 * TRANSITION_FRAMES
            ):
                continue
            if ai != bi:  # clip junction: auto-on unless this left clip opted out
                on = clip_ids[ai] not in disabled
            else:  # internal cut-join: opt-in per cut
                on = biv["trans_before"]
            if on:
                seam_on[k] = True
                trim_right[k - 1] = half
                trim_left[k] = half

    # Pass 2: lay the (trimmed) intervals end-to-end, building records with offsets.
    pos = 0  # cumulative timeline position across the whole reel, in seq frames
    records: list[dict] = []
    jcount: dict[int, int] = {}  # per-clip running interval number (for the name)
    for k, (i, iv) in enumerate(flat):
        m = clips_meta[i]
        fd, t0, tcfmt = m["fd"], m["t0"], m["tcfmt"]
        asset_id, name = m["asset_id"], m["name"]
        jn = jcount.get(i, 0) + 1
        jcount[i] = jn
        tl, tr = trim_left[k], trim_right[k]
        cd, sd = _frame_s(fd), _frame_s(seq_fd)
        # Handle trims are `tl`/`tr` SEQUENCE frames of source. The new in point
        # snaps up to the clip grid and the length down to the seq grid, so each
        # handle holds at least `half` seq frames of media whatever the two grids
        # are (exactly in + tl / len − tl − tr when they match, as before).
        in_s0 = iv["in_frames"] * cd
        out_s0 = in_s0 + iv["raw_len"] * sd
        in_f = math.ceil((in_s0 + tl * sd) / cd)
        length = max(1, math.floor((out_s0 - tr * sd - in_f * cd) / sd))
        open_tag = (
            f'          <asset-clip ref="{asset_id}" name="{name} {jn}" '
            f'offset="{_tf(pos, seq_fd)}" start="{_tf(t0 + in_f, fd)}" '
            f'duration="{_tf(length, seq_fd)}" tcFormat="{tcfmt}"'
        )
        # Subtitles are timeline items: align offset/duration to the SEQUENCE
        # frame grid (anchored at the clip's source time t0), not the clip's own
        # grid. Otherwise FCP rejects them as "not on an edit frame boundary"
        # whenever a clip's fps differs from the seq's. Start and end snap
        # separately (like the clip's edit points) and stay inside this clip's
        # emitted range, so pieces either side of a (transition) edit never overlap.
        t0_s = t0 * cd
        lo = math.ceil((t0_s + in_f * cd) / sd)
        hi = math.floor((t0_s + in_f * cd + length * sd) / sd)
        subs: list[str] = []
        for ov_s, ov_e, text in iv["sub_spans"]:
            a = max(_nearest((t0_s + Fraction(ov_s)) / sd), lo)
            b = min(_nearest((t0_s + Fraction(ov_e)) / sd), hi)
            if b <= a:
                continue
            style_id += 1
            subs.append(
                _subtitle_piece(
                    use_title, m["lang"], style_id, _tf(a, seq_fd), _tf(b - a, seq_fd), text
                )
            )
        records.append(
            {
                "open_tag": open_tag,
                "subs": subs,
                "extra": [],
                "pos": pos,
                "len_frames": length,
                "fd": fd,
                "t0": t0,
                "in_frames": in_f,
            }
        )
        pos += length

    # A Slide at each enabled seam (centered on the trimmed edit) + the swipe SFX hung
    # off the preceding interval, anchored to the transition's first frame.
    transition_before: dict[int, str] = {}
    used_transition = used_sfx = False
    for k in range(1, len(flat)):
        if not seam_on[k]:
            continue
        transition_before[k] = _render_transition(records[k]["pos"] - half, seq_fd)
        used_transition = True
        if sfx_src is not None:
            ar = records[k - 1]
            ar["extra"].append(_render_sfx_child(ar, half, seq_fd, sfx_dur_str))
            used_sfx = True

    spine_parts: list[str] = []
    for k, rec in enumerate(records):
        if k in transition_before:
            spine_parts.append(transition_before[k])
        spine_parts.append(_render_asset_clip(rec["open_tag"], rec["subs"] + rec["extra"]))

    effect_res = (
        '    <effect id="r3" name="Basic Title" '
        'uid=".../Titles.localized/Bumper:Opener.localized/'
        'Basic Title.localized/Basic Title.moti"/>\n'
        if use_title
        else ""
    )
    if used_transition:
        effect_res += (
            f'    <effect id="rSlide" name="Slide" uid="{SLIDE_EFFECT_UID}"/>\n'
            f'    <effect id="rAudX" name="Audio Crossfade" uid="{AUDIO_XFADE_UID}"/>\n'
        )
    if used_sfx:
        effect_res += (
            '    <format id="rSfxF" name="FFVideoFormatRateUndefined"/>\n'
            f'    <asset id="rSfx" name="Air Swipe 05" start="0s" '
            f'duration="{sfx_dur_str}" hasAudio="1" audioSources="1" '
            f'audioChannels="2" audioRate="{sfx_rate}">\n'
            f'      <media-rep kind="original-media" src="{sfx_url}"/>\n'
            "    </asset>\n"
        )
    resources_xml = "".join(resources) + effect_res
    spine_xml = "\n".join(spine_parts)
    reel_name = escape(reel.name)

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE fcpxml>\n"
        '<fcpxml version="1.9">\n'
        "  <resources>\n"
        f"{resources_xml}"
        "  </resources>\n"
        "  <library>\n"
        '    <event name="kitcut">\n'
        f'      <project name="{reel_name} (kitcut)">\n'
        f'        <sequence format="f0" tcStart="0s" tcFormat="{seq_tcfmt}" '
        f'audioLayout="stereo" audioRate="{_seq_audio_rate(seq_audio_rate)}">\n'
        "          <spine>\n"
        f"{spine_xml}\n"
        "          </spine>\n"
        "        </sequence>\n"
        "      </project>\n"
        "    </event>\n"
        "  </library>\n"
        "</fcpxml>\n"
    )
