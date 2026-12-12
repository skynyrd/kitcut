#!/usr/bin/env python3
"""Final Cut Pro import test: how Final Cut takes the sound constructs kitcut writes.

Run it once on the Mac that has Final Cut Pro:

    python3 tools/fcp_import_kit.py --out ~/Desktop/kitcut-fcp-test

It needs Python 3.8 or newer and ffmpeg (for example `brew install ffmpeg`);
nothing else. Into the folder it writes

* media/clip_25.mov, media/clip_2997.mov: a 12-second test clip at 25 and at
  29.97 fps: colour bars with the source frame number, timecode and time
  burned in; sound: tone A (440 Hz) for 6 s, then tone B (587 Hz), and a
  sharp click exactly on every whole second of the source;
* media/soundtrack_25.wav, media/soundtrack_2997.wav: the soundtrack kitcut
  would render for the test edit (for question 5);
* one small .fcpxml per question: the same three-piece edit, once per frame
  rate, differing from the baseline (what kitcut exports today) in one thing;
* README.txt: what to look at in each file and an answer sheet to send back.

The .fcpxml files point at the media with absolute paths: if the folder is
moved, run the script again with the new place.

The constructs and numbers are those `backend/app/fcpxml_plan.py` writes for
the same edit; `backend/tests/test_fcpxml_plan_kit.py` keeps the two in step.
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import wave
from array import array
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

SAMPLE_RATE = 48000
CLIP_SECONDS = 12
TONE_A_HZ, TONE_B_HZ = 440.0, 587.0
TONE_B_FROM_S = 6           # tone B from this source second on
TONE_LEVEL = 0.25           # about -12 dBFS
CLICK_LEVEL = 0.9           # a two-sample click (+, -) on every whole second
VIDEO_SIZE = "640x360"

# The test edit, in source seconds; each piece snaps to the nearest frame of
# the clip's own grid (round half up, like kitcut).
PIECES_S = [(Fraction(0), Fraction(4)), (Fraction(7), Fraction(48, 5)), (Fraction(52, 5), Fraction(58, 5))]

# Per frame rate: file key, label, frame duration as Final Cut writes it.
RATES = [
    ("25", "25 fps", (100, 2500)),
    ("2997", "29.97 fps", (1001, 30000)),
]

AUDIO_XFADE_UID = "FFAudioTransition"  # Final Cut's built-in Audio Crossfade

# What differs from the baseline in each file.
#   kind  plain | fades | split | rendered | audio_transition
QUESTIONS = [
    dict(file="q1_baseline", tag="Q1", title="baseline: plain cuts, no fades", kind="plain"),
    dict(file="q2a_fades_10ms", tag="Q2a", title="10 ms fades on both sides of each cut",
         kind="fades", xfade=Fraction(1, 50)),
    dict(file="q2b_fades_100ms", tag="Q2b", title="100 ms fades on both sides of each cut",
         kind="fades", xfade=Fraction(1, 5)),
    dict(file="q3_split_2_frames", tag="Q3", title="split edits of 2 whole frames",
         kind="split", delta_frames=(-2, 2), xfade=Fraction(0), fades=False),
    dict(file="q4_split_7ms_crossfade", tag="Q4", title="sound seam 7 ms after the cut, 10 ms crossfade",
         kind="split", delta=Fraction(7, 1000), xfade=Fraction(1, 100), fades=True),
    dict(file="q5_rendered_soundtrack", tag="Q5", title="picture-only pieces + rendered soundtrack",
         kind="rendered", xfade=Fraction(1, 100)),
    dict(file="q6_audio_crossfade_transition", tag="Q6", title="audio-only crossfade transition",
         kind="audio_transition", frames=6),
    dict(file="q7a_version_1_10", tag="Q7a", title="baseline declared as version 1.10",
         kind="plain", version="1.10"),
    dict(file="q7b_version_1_11", tag="Q7b", title="baseline declared as version 1.11",
         kind="plain", version="1.11"),
]


# ── the edit ────────────────────────────────────────────────────────────────

def nearest(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


def pieces_for(fd) -> list:
    """[(first source frame, frames)] of the test edit on this frame grid."""
    f = Fraction(*fd)
    out = []
    for a, b in PIECES_S:
        v = nearest(a / f)
        out.append((v, nearest(b / f) - v))
    return out


def tf(frames: int, fd) -> str:
    """Whole frames -> time, written like kitcut writes it ('10000/2500s')."""
    return "%d/%ds" % (frames * fd[0], fd[1])


def ts(t: Fraction) -> str:
    t = Fraction(t)
    return "%ds" % t.numerator if t.denominator == 1 else "%d/%ds" % (t.numerator, t.denominator)


def samples(t: Fraction) -> Fraction:
    """Nearest whole sample of the timeline's audio rate (half up)."""
    return Fraction(nearest(Fraction(t) * SAMPLE_RATE), SAMPLE_RATE)


# ── the sound ───────────────────────────────────────────────────────────────

def tone(t: float) -> float:
    hz = TONE_A_HZ if t < TONE_B_FROM_S else TONE_B_HZ
    return TONE_LEVEL * math.sin(2 * math.pi * hz * t)


def to_pcm(values) -> array:
    return array("h", (max(-32767, min(32767, int(round(v * 32767)))) for v in values))


def clip_audio() -> array:
    """The test clip's sound, mono, one value per sample."""
    n = CLIP_SECONDS * SAMPLE_RATE
    out = [tone(j / SAMPLE_RATE) for j in range(n)]
    for k in range(CLIP_SECONDS):
        out[k * SAMPLE_RATE] += CLICK_LEVEL
        out[k * SAMPLE_RATE + 1] -= CLICK_LEVEL
    return to_pcm(out)


def timeline_length(fd) -> Fraction:
    return sum(n for _v, n in pieces_for(fd)) * Fraction(*fd)


def soundtrack_audio(fd, xfade: Fraction) -> array:
    """What kitcut renders for the test edit: each piece's own sound, with a
    linear crossfade of `xfade` centred on each cut (the sound seams sit on the
    picture cuts here). Clicks land on the sample where their source second
    falls, so they keep their exact place relative to the picture."""
    f = Fraction(*fd)
    spans = []  # (timeline start, timeline end, source start), exact
    pos = Fraction(0)
    for v, n in pieces_for(fd):
        spans.append((pos, pos + n * f, v * f))
        pos += n * f
    total = nearest(pos * SAMPLE_RATE)
    half = xfade / 2
    last = len(spans) - 1
    out = [0.0] * total

    for i, (a, b, src) in enumerate(spans):
        fade_in, fade_out = i > 0, i < last
        lo = a - half if fade_in else a     # this piece sounds over [lo, hi)
        hi = b + half if fade_out else b
        edges = (float(a), float(b), float(half), float(xfade), fade_in, fade_out)
        j0 = max(0, math.ceil(lo * SAMPLE_RATE))
        j1 = min(total, math.ceil(hi * SAMPLE_RATE))
        fsrc = float(src)
        for j in range(j0, j1):
            t = j / SAMPLE_RATE
            out[j] += crossfade_weight(t, *edges) * tone(fsrc + t - edges[0])
        # the clicks of this piece's source seconds
        for k in range(math.ceil(src + (lo - a)), math.ceil(src + (hi - a))):
            if not 0 <= k < CLIP_SECONDS:
                continue
            j = math.ceil((a + (k - src)) * SAMPLE_RATE)
            for jj, level in ((j, CLICK_LEVEL), (j + 1, -CLICK_LEVEL)):
                if j0 <= jj < j1:
                    out[jj] += crossfade_weight(jj / SAMPLE_RATE, *edges) * level
    return to_pcm(out)


def crossfade_weight(t: float, a: float, b: float, half: float, xfade: float,
                     fade_in: bool, fade_out: bool) -> float:
    """Gain of a piece that plays [a, b) on the timeline at time t, with
    linear crossfades of `xfade` centred on its edges."""
    w = 1.0
    if fade_in and t < a + half:
        w = (t - (a - half)) / xfade
    if fade_out and t >= b - half:
        w = min(w, (b + half - t) / xfade)
    return w


def write_wav(path: Path, pcm: array) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        data = pcm if sys.byteorder == "little" else array("h", pcm)
        if sys.byteorder != "little":
            data.byteswap()
        w.writeframes(data.tobytes())


# ── the picture (ffmpeg) ────────────────────────────────────────────────────

FONTS = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def overlay(fps: str, font: str | None) -> str:
    """Burned-in frame number, timecode, time and which tone is playing."""
    ff = "fontfile='%s':" % font.replace(":", "\\:") if font else ""
    box = ":fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=8:x=(w-tw)/2"
    return ",".join([
        "drawtext=%stext='frame %%{frame_num}':fontsize=34:y=h*0.30%s" % (ff, box),
        "drawtext=%stext='TC\\ ':timecode='00\\:00\\:00\\:00':timecode_rate=%s:fontsize=34:y=h*0.44%s" % (ff, fps, box),
        "drawtext=%stext='%%{pts\\:hms}':fontsize=34:y=h*0.58%s" % (ff, box),
        "drawtext=%stext='tone A 440 Hz':enable='lt(t,%d)':fontsize=26:y=h*0.72%s" % (ff, TONE_B_FROM_S, box),
        "drawtext=%stext='tone B 587 Hz':enable='gte(t,%d)':fontsize=26:y=h*0.72%s" % (ff, TONE_B_FROM_S, box),
    ])


def make_clip(ffmpeg: str, fd, wav: Path, out: Path) -> str:
    """Encode the test clip; returns a note on what was burned in."""
    fps = "%d/%d" % (fd[1], fd[0])
    font = next((f for f in FONTS if Path(f).exists()), None)
    src = ["-f", "lavfi", "-i", "testsrc2=size=%s:rate=%s:duration=%d" % (VIDEO_SIZE, fps, CLIP_SECONDS),
           "-i", str(wav)]
    pictures = [(overlay(fps, font), "burned in"), (overlay(fps, None), "burned in"),
                (None, "shown only small, in the top-left corner (this ffmpeg cannot draw text)")]
    encoders = [["-c:v", "libx264", "-preset", "veryfast", "-crf", "32", "-pix_fmt", "yuv420p"],
                ["-c:v", "h264_videotoolbox", "-b:v", "1500k", "-pix_fmt", "yuv420p"],
                ["-c:v", "mpeg4", "-q:v", "6"]]
    errors = []
    for vf, note in pictures:
        for enc in encoders:
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"] + src
            if vf:
                cmd += ["-vf", vf]
            cmd += ["-map", "0:v", "-map", "1:a"] + enc + ["-c:a", "pcm_s16le", str(out)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                return note
            errors.append(r.stderr.strip().splitlines()[-1:] or ["?"])
    raise SystemExit("ffmpeg could not make the test clip:\n" + "\n".join(e[0] for e in errors))


def frame_count(ffprobe: str | None, path: Path, fd) -> int:
    """The clip's true video frame count (what kitcut declares as its length)."""
    if ffprobe:
        r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_frames", "-of", "default=nw=1:nk=1", str(path)],
                           capture_output=True, text=True)
        if r.stdout.strip().isdigit():
            return int(r.stdout.strip())
    return math.ceil(CLIP_SECONDS / Fraction(*fd))


# ── the XML ─────────────────────────────────────────────────────────────────

def url(path: Path) -> str:
    return "file://" + quote(str(path.resolve()))


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def fade_xml(fade_in: Fraction, fade_out: Fraction, indent: str) -> str:
    lines = [indent + "<adjust-volume>", indent + '  <param name="amount">']
    if fade_in:
        lines.append(indent + '    <fadeIn type="easeIn" duration="%s"/>' % ts(fade_in))
    if fade_out:
        lines.append(indent + '    <fadeOut type="easeOut" duration="%s"/>' % ts(fade_out))
    lines += [indent + "  </param>", indent + "</adjust-volume>"]
    return "\n".join(lines)


def project_xml(q: dict, key: str, label: str, fd) -> str:
    """One project: the three pieces of clip `key` as question `q` writes them."""
    f = Fraction(*fd)
    pieces = pieces_for(fd)
    kind = q["kind"]
    last = len(pieces) - 1
    parts = []
    pos = 0
    plan_pos = Fraction(0)
    for i, (v, n) in enumerate(pieces):
        start, dur = v * f, n * f
        attrs = ""
        children = []
        left, right = i > 0, i < last
        if kind == "fades":
            fade = samples(q["xfade"] / 2)
            children.append(fade_xml(fade if left else 0, fade if right else 0, " " * 12))
        elif kind == "split":
            if "delta_frames" in q:
                deltas = [d * f for d in q["delta_frames"]]
            else:
                deltas = [samples(q["delta"])] * last
            ext = samples(q["xfade"] / 2) if q.get("fades") else Fraction(0)
            a0 = start + (deltas[i - 1] - ext if left else 0)
            a1 = start + dur + (deltas[i] + ext if right else 0)
            attrs = ' audioStart="%s" audioDuration="%s"' % (ts(a0), ts(a1 - a0))
            if q.get("fades"):
                children.append(fade_xml(2 * ext if left else 0, 2 * ext if right else 0, " " * 12))
        elif kind == "rendered":
            attrs = ' srcEnable="video"'
            children.append(
                '            <asset-clip ref="s%s" lane="-1" offset="%s" name="soundtrack_%s %d" '
                'start="%s" duration="%s" format="rSndF" audioRole="dialogue"/>'
                % (key, ts(start), key, i + 1, ts(plan_pos), ts(dur)))
        elif kind == "audio_transition" and left:
            half = q["frames"] // 2
            parts.append(
                '          <transition name="Audio Crossfade" offset="%s" duration="%s">\n'
                '            <filter-audio ref="rAudX" name="Audio Crossfade"/>\n'
                "          </transition>" % (tf(pos - half, fd), tf(q["frames"], fd)))
        tag = ('          <asset-clip ref="a%s" name="clip_%s %d" offset="%s" start="%s" duration="%s" '
               'tcFormat="NDF"%s' % (key, key, i + 1, tf(pos, fd), tf(v, fd), tf(n, fd), attrs))
        if children:
            parts.append(tag + ">\n" + "\n".join(children) + "\n          </asset-clip>")
        else:
            parts.append(tag + "/>")
        pos += n
        plan_pos += dur
    return (
        '      <project name="%s %s - %s">\n'
        '        <sequence format="f%s" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">\n'
        "          <spine>\n%s\n          </spine>\n"
        "        </sequence>\n"
        "      </project>\n" % (q["tag"], esc(q["title"]), label, key, "\n".join(parts))
    )


def document(q: dict, media: dict) -> str:
    """The .fcpxml for question `q`. `media[key]` holds the paths ("clip",
    "soundtrack") and the clip's frame count ("frames") for each rate."""
    res = []
    for key, _label, fd in RATES:
        m = media[key]
        res.append(
            '    <format id="f%s" name="FFVideoFormatRateUndefined" frameDuration="%d/%ds" '
            'width="%s" height="%s" colorSpace="1-1-1 (Rec. 709)"/>\n'
            '    <asset id="a%s" name="clip_%s" start="%s" duration="%s" hasVideo="1" hasAudio="1" '
            'format="f%s" audioSources="1" audioChannels="1" audioRate="%d">\n'
            '      <media-rep kind="original-media" src="%s"/>\n'
            "    </asset>\n"
            % ((key, fd[0], fd[1]) + tuple(VIDEO_SIZE.split("x"))
               + (key, key, tf(0, fd), tf(m["frames"], fd), key, SAMPLE_RATE, esc(url(m["clip"])))))
    if q["kind"] == "rendered":
        res.append('    <format id="rSndF" name="FFVideoFormatRateUndefined"/>\n')
        for key, _label, fd in RATES:
            res.append(
                '    <asset id="s%s" name="soundtrack_%s" start="0s" duration="%s" hasAudio="1" '
                'audioSources="1" audioChannels="1" audioRate="%d">\n'
                '      <media-rep kind="original-media" src="%s"/>\n'
                "    </asset>\n"
                % (key, key, ts(timeline_length(fd)), SAMPLE_RATE, esc(url(media[key]["soundtrack"]))))
    if q["kind"] == "audio_transition":
        res.append('    <effect id="rAudX" name="Audio Crossfade" uid="%s"/>\n' % AUDIO_XFADE_UID)
    projects = "".join(project_xml(q, key, label, fd) for key, label, fd in RATES)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!DOCTYPE fcpxml>\n"
        '<fcpxml version="%s">\n'
        "  <resources>\n%s  </resources>\n"
        "  <library>\n"
        '    <event name="kitcut %s %s">\n%s    </event>\n'
        "  </library>\n"
        "</fcpxml>\n" % (q.get("version", "1.9"), "".join(res), q["tag"], esc(q["title"]), projects)
    )


# ── README ──────────────────────────────────────────────────────────────────

def readme(notes: str) -> str:
    def cuts(fd):
        f = Fraction(*fd)
        p = pieces_for(fd)
        c1, c2 = p[0][1], p[0][1] + p[1][1]
        return "%.3f s (timeline frame %d)" % (c1 * f, c1), "%.3f s (frame %d)" % (c2 * f, c2), p[1][0], p
    c25 = cuts(RATES[0][2])
    c30 = cuts(RATES[1][2])
    files = "\n".join("  %-36s %s: %s" % (q["file"] + ".fcpxml", q["tag"], q["title"]) for q in QUESTIONS)
    return README.format(files=files, notes=notes, cut1_25=c25[0], cut2_25=c25[1], f2_25=c25[2],
                         cut1_30=c30[0], cut2_30=c30[1], f2_30=c30[2])


README = """\
kitcut: Final Cut Pro import test
=================================

kitcut can now write smoother sound at its cuts into the Final Cut file
(fades, split edits, a rendered soundtrack). That export was written without
access to Final Cut, from Apple's FCPXML description alone, so these small
files check, in one sitting, which ways of writing the sound Final Cut
accepts and what it does with them. Each file differs from today's export in
one thing only; the notes below say what kitcut means it to do, so anything
Final Cut does differently is worth a line on the answer sheet.

What is in this folder
----------------------
{files}

  media/clip_25.mov, media/clip_2997.mov   the test clip at 25 and 29.97 fps
  media/soundtrack_25.wav, ..._2997.wav    the soundtrack kitcut renders (Q5)

Each .fcpxml makes ONE event with TWO projects: the same edit at 25 fps and
at 29.97 fps. Please look at the 25 fps project first (all numbers below are
for it); then open the 29.97 one and only note if it looks different.

The .fcpxml files point at the media by its full path: do not move or rename
the folder (if you did, run the script again with the new place).

The test clip: colour bars with the source frame number, timecode and time
{notes}. Sound: a steady tone A (440 Hz) for the first 6 s
of the clip, tone B (587 Hz, a little higher) for the last 6 s, and a sharp
click exactly on every whole second of the clip (0, 1, 2 ... 11 s).

The edit in every project, three pieces of that clip:
  piece 1: clip 0.0 - 4.0 s   (tone A)
  piece 2: clip 7.0 - 9.6 s   (tone B; the clip's click at 7.000 s is its very first sound)
  piece 3: clip 10.4 - 11.6 s (tone B)
  25 fps:    cut 1 at {cut1_25}, cut 2 at {cut2_25};
             piece 2 starts with source frame {f2_25}
  29.97 fps: cut 1 at {cut1_30}, cut 2 at {cut2_30};
             piece 2 starts with source frame {f2_30}
At cut 1 tone A changes to tone B; at cut 2 tone B is joined to itself.

How to import and look
----------------------
1. In Final Cut: File > Import > XML..., choose the file (if it asks for a
   library, any will do; a new empty one keeps things tidy). Note whether a
   warning or error appears, and what it says (a screenshot is perfect).
2. In the Libraries list, open the new event "kitcut Q..." and double-click
   the "... 25 fps" project.
3. Select all clips in the timeline (Cmd-A), then Clip > Expand Audio
   (Ctrl-S), so you see the sound under each picture. Make the waveforms
   big: the clip appearance button (bottom right of the timeline).
4. Put the playhead on cut 1 (4 s) and zoom in (Cmd-+), as far as it goes;
   View > Zoom to Samples zooms further, into a single frame.
5. Play across both cuts and listen.
6. Most useful of all: File > Export XML... of the imported project (any
   version), saved next to this README. Final Cut writes there how it
   understood the file. Please send those back with the answer sheet.

What to look at, file by file (25 fps numbers)
----------------------------------------------
Q1 baseline (what kitcut exports today): plain cuts.
   Expect: tone A changes to tone B exactly at the cut at 4 s, no fade.
   The click at 4.000 s (piece 2's first sound) is there at full height.
   At cut 2 (6.6 s) there may be a small tick: two parts of tone B meet.

Q2a / Q2b fades: each side of each cut fades out / in, 10 ms (Q2a) or
   100 ms (Q2b; 2.5 frames, easy to see).
   Expect: fade handles (the small marks at the top corners of the audio)
   moved in from the cut; the waveform narrows to nothing at the cut; the
   click at 4.000 s is gone (it is the first sample of the fade-in); no tick
   at 6.6 s; in Q2b a short dip in the sound you can hear.
   Also: Control-click a fade handle: which shape has the tick mark
   (Linear, S-curve, +3dB, -3dB)?

Q3 split edits, whole frames: at cut 1 the sound changes 2 frames BEFORE the
   picture (a J-cut), at cut 2 it changes 2 frames AFTER it (an L-cut).
   Expect: with audio expanded, piece 2's sound starts 2 frames before its
   picture and ends 2 frames after it; tone B starts at 3.920 s; the click at
   4.000 s is still at full height exactly under piece 2's first frame
   (frame {f2_25} in the counter): the sound stays in sync with its picture.

Q4 split edit, part of a frame: the sound changes over 7 ms after each
   picture cut, as a 10 ms crossfade (piece 1's sound runs on to 4.012 s,
   fading out from 4.002 s; piece 2's sound fades in from 4.002 to 4.012 s).
   Expect: at most a hair of a J/L shape (7 ms is a sixth of a frame); a
   short crossfade instead of a hard change; the click at 4.000 s at full
   height (now it is piece 1's own click at clip 4.000 s, kept because its
   sound runs on). Zoom to samples: do the sound edges sit between frame
   lines, or did Final Cut move them onto whole frames?

Q5 rendered soundtrack: the three pictures carry no sound of their own;
   kitcut's soundtrack is attached under each of them, one piece each.
   Expect: no waveform in the picture clips; under each a separate audio
   clip exactly as long as its picture; playing across the cuts: no gap,
   no doubled sound, no tick; a click exactly at the cut at 4.000 s (the
   soundtrack crossfades over 10 ms there). Drag piece 2 to the end of the
   timeline: does its sound go with it? (Undo after.)

Q6 audio-only crossfade transition: a transition between the pieces that
   holds only an audio crossfade, 6 frames long, centred on each cut.
   Expect (unknown): is a transition there at all? Does the picture still
   cut hard, or did Final Cut add a dissolve or another video effect? Does
   tone A crossfade into tone B over about a quarter of a second?

Q7a / Q7b: the baseline again, declared as FCPXML version 1.10 / 1.11.
   Expect: imports like Q1.

Answer sheet (copy into a mail, fill in yes / no, send back)
------------------------------------------------------------
Final Cut Pro version (Final Cut Pro > About): ______   macOS: ______

Q1.1  imported without a warning ......................... yes / no
Q1.2  tone changes exactly at the cut at 4 s ............. yes / no
Q1.3  click at 4.000 s at full height .................... yes / no
Q1.4  tick heard at cut 2 (6.6 s) ........................ yes / no

Q2a.1 imported without a warning ......................... yes / no
Q2a.2 fade handles visible at the cuts ................... yes / no
Q2a.3 click at 4.000 s gone or much smaller .............. yes / no
Q2a.4 no tick at 6.6 s ................................... yes / no
Q2b.1 imported without a warning ......................... yes / no
Q2b.2 fade handles visible, about 2.5 frames long ........ yes / no
Q2b.3 short dip heard at both cuts ....................... yes / no
Q2.5  fade shape ticked: Linear / S-curve / +3dB / -3dB (circle one)

Q3.1  imported without a warning ......................... yes / no
Q3.2  J-cut at cut 1 and L-cut at cut 2 visible .......... yes / no
Q3.3  tone B starts 2 frames before the picture cut ...... yes / no
Q3.4  click at 4.000 s still under piece 2's first frame . yes / no

Q4.1  imported without a warning ......................... yes / no
Q4.2  short crossfade (no hard change) at cut 1 .......... yes / no
Q4.3  click at 4.000 s at full height .................... yes / no
Q4.4  sound edges between frame lines (not moved) ........ yes / no

Q5.1  imported without a warning ......................... yes / no
Q5.2  separate audio clip under each picture ............. yes / no
Q5.3  no gap / double / tick when playing across cuts .... yes / no
Q5.4  moving piece 2 moves its sound too ................. yes / no

Q6.1  imported without a warning ......................... yes / no
Q6.2  a transition shows between the pieces .............. yes / no
Q6.3  the picture still cuts hard ........................ yes / no
Q6.4  the sound crossfades over about 1/4 s .............. yes / no

Q7a.1 version 1.10 imported like Q1 ...................... yes / no
Q7b.1 version 1.11 imported like Q1 ...................... yes / no

29.97 fps projects looked the same as the 25 fps ones .... yes / no
   (if not: which file, what was different)

Warning texts, anything odd:
"""


# ── main ────────────────────────────────────────────────────────────────────

def build(out: Path, ffmpeg: str) -> list:
    """Write everything into `out`; returns the files written."""
    media_dir = out / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    ffprobe = shutil.which("ffprobe") or None
    tmp_wav = media_dir / "_clip_sound.wav"
    write_wav(tmp_wav, clip_audio())
    media = {}
    notes = set()
    written = []
    try:
        for key, label, fd in RATES:
            clip = media_dir / ("clip_%s.mov" % key)
            print("making %s (%s) ..." % (clip.name, label))
            notes.add(make_clip(ffmpeg, fd, tmp_wav, clip))
            snd = media_dir / ("soundtrack_%s.wav" % key)
            write_wav(snd, soundtrack_audio(fd, Fraction(1, 100)))
            media[key] = {"clip": clip, "soundtrack": snd, "frames": frame_count(ffprobe, clip, fd)}
            written += [clip, snd]
    finally:
        tmp_wav.unlink()
    for q in QUESTIONS:
        p = out / (q["file"] + ".fcpxml")
        p.write_text(document(q, media), encoding="utf-8")
        written.append(p)
    note = "burned in" if notes == {"burned in"} else sorted(notes)[-1]
    p = out / "README.txt"
    p.write_text(readme(note), encoding="utf-8")
    written.append(p)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="~/Desktop/kitcut-fcp-test", help="folder to write (default: %(default)s)")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg to use (default: the one on PATH)")
    args = ap.parse_args(argv)
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg:
        print("ffmpeg was not found. Install it (for example: brew install ffmpeg) and run this again.")
        return 1
    out = Path(args.out).expanduser().resolve()
    written = build(out, ffmpeg)
    size = sum(p.stat().st_size for p in written)
    print("\nwrote %d files (%.1f MB) to %s" % (len(written), size / 1e6, out))
    print("next: open %s and follow it" % (out / "README.txt"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
