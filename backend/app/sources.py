"""A clip's original file, which may be on a drive that is not plugged in, and
the 16 kHz WAV extracted from it.

Clips added from disk are symlinks (`media/<clip>/source.<ext>` → the user's
original; nothing is copied), so the original can sit on an external drive
that is later unplugged. `storage.find_source` still returns the link then,
which keeps the bookkeeping that only needs the path working (split, merge,
delete, the paths written into an FCPXML). Code that has to READ the media
asks here first, and gets one clear error ("source missing: reconnect the
drive") instead of an ffmpeg failure or a 500.

Everything that needs a clip's audio (transcription, the processing pipeline,
the waveform, speech detection for cut settings) goes through `ensure_audio`,
which extracts it at most once at a time per clip: the pipeline and a
waveform request asking for the same clip at the same moment share one
ffmpeg run instead of both writing the same file.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, TypeVar

from fastapi import HTTPException

from . import ffmpeg_utils, storage

MISSING = "source missing: reconnect the drive"

T = TypeVar("T")


class SourceError(HTTPException):
    """The clip's original cannot be read. Inside a request it answers with
    its status code; in a background job `str(exc)` is the plain message that
    ends up as the clip's error text."""

    def __str__(self) -> str:
        return str(self.detail)


class SourceMissing(SourceError):
    """The source link exists but its target does not (drive unplugged,
    folder moved or renamed)."""

    def __init__(self, link: Path):
        super().__init__(status_code=409, detail=f"{MISSING} ({link_target(link)})")


def link_target(link: Path) -> str:
    """Where a source link points, for messages (the link itself is a path
    inside kitcut's media folder, which tells the user nothing)."""
    try:
        target = Path(os.readlink(link))
    except OSError:
        return str(link)
    return str(target if target.is_absolute() else (link.parent / target))


def is_missing(project_id: str) -> bool:
    """True when the clip has a source link whose original is unreachable."""
    src = storage.find_source(project_id)
    return src is not None and not src.exists()


def require(project_id: str) -> Path:
    """The clip's readable source path, or a SourceError."""
    src = storage.find_source(project_id)
    if src is None:
        raise SourceError(status_code=404, detail="source not found")
    if not src.exists():
        raise SourceMissing(src)
    return src


def check_exportable(project, src: Path) -> None:
    """An FCPXML only references the original by path, so a clip can be
    exported while its drive is unplugged, as long as the source's start
    timecode and frame count were read earlier (they are cached on the clip;
    the processing pipeline reads them while the drive is connected). Without
    them the export would be silently wrong, so refuse it with the reason."""
    if not src.exists() and project.probe_fp is None:
        raise SourceError(
            status_code=409,
            detail=f"{MISSING} to export “{project.name}” ({link_target(src)})",
        )


class SoundUnreadable(SourceError, ffmpeg_utils.FFmpegError):
    """The original has a sound stream that cannot be decoded. A source
    problem like the others (a reel-wide request leaves the clip as it is, the
    waveform draws silence for it, a request for this clip alone answers with
    the message), and still the ffmpeg failure that sound extraction raises."""

    def __init__(self, message: str):
        super().__init__(status_code=422, detail=message)


def skip_missing(fn: Callable[[T], object]) -> Callable[[T], None]:
    """Wrap a per-clip action of a reel-wide request so a clip whose source
    is unreachable (or whose sound cannot be read) is left as it is instead
    of failing the whole request."""

    def run(item: T) -> None:
        try:
            fn(item)
        except SourceError:
            pass

    return run


# ---- extracted audio ----------------------------------------------------------------

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def audio_lock(project_id: str) -> threading.Lock:
    with _locks_guard:
        lock = _locks.get(project_id)
        if lock is None:
            lock = _locks[project_id] = threading.Lock()
        return lock


def audio_fresh(audio: Path, src: Path) -> bool:
    """The extracted WAV exists and is newer than the source it came from."""
    try:
        return audio.exists() and audio.stat().st_mtime >= src.stat().st_mtime
    except OSError:
        return False


def ensure_audio(project_id: str, fresh: bool = False) -> Path:
    """The clip's extracted WAV, extracting it when needed.

    fresh=False: any existing WAV will do (waveform, cut settings).
    fresh=True: also re-extract a WAV that is older than its source (before a
    transcription, in case the original was replaced).
    When the source is unreachable an existing WAV is used as it is: the audio
    is all that transcription and speech detection need."""
    with audio_lock(project_id):
        audio = storage.audio_path(project_id)
        # a split half shares its sibling's audio via symlink; if the sibling's
        # dir was deleted the link dangles — drop it and re-extract
        if audio.is_symlink() and not audio.exists():
            audio.unlink()
        src = storage.find_source(project_id)
        if src is None or not src.exists():
            if audio.exists():
                return audio
            if src is None:
                raise SourceError(status_code=404, detail="source not found")
            raise SourceMissing(src)
        if audio.exists() and (not fresh or audio_fresh(audio, src)):
            return audio
        try:
            ffmpeg_utils.extract_audio(src, audio)
        except ffmpeg_utils.FFmpegError as exc:
            # a sound stream that cannot be decoded: said in plain words, on one line
            p = storage.load_project(project_id)
            name = p.name if p is not None else src.name
            raise SoundUnreadable(
                f"The sound of “{name}” cannot be read: {ffmpeg_utils.ffmpeg_reason(str(exc))}") from exc
        return audio


def no_sound(project, audio: Path) -> str | None:
    """What a clip that is silent by nature is: "no_track" (its original has
    no sound stream: `audio_rate` was read as None when it was added, and its
    extracted sound is digital silence), "silent_track" (its sound stream is
    digital silence from start to end, a camera with its microphone off), or
    None for every clip with sound in it, however quiet. A clip that is silent
    by nature has nothing to recognise and nothing to tell a cut by: it is
    kept whole. A sound file that cannot be read counts as sound (whatever
    reads it next reports why)."""
    from .engine import audio_io

    try:
        silent = audio_io.is_digital_silence(audio)
    except (audio_io.AudioIOError, OSError):
        return None
    if not silent:
        return None
    return "no_track" if project.audio_rate is None else "silent_track"


def audio_if_available(project_id: str) -> Path | None:
    """`ensure_audio`, or None when the clip has no reachable source and no
    earlier extraction, or its sound cannot be read (the waveform draws
    silence for it)."""
    try:
        return ensure_audio(project_id)
    except SourceError:
        return None
