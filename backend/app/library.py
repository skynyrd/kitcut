"""The media library: what kind of file an asset is, recognising a file that
is already in it, finding assets quickly, and keeping their details.

Kinds (decided from the file's content, never from its name):

* ``audio``  sound only. An embedded cover picture (MP3, M4A artwork) does
  not make it a video; the cover becomes its thumbnail.
* ``image``  one still picture: PNG, JPEG, WebP, BMP, TIFF, and a GIF or
  animated PNG that has a single frame. No length, no sound.
* ``gif``    an animated picture: a GIF, animated PNG or animated WebP with
  more than one frame. These never carry sound (``has_audio`` is false),
  ``duration`` is the length of one pass through the frames, and they are
  meant to play on repeat (an overlay made from one loops unless told
  otherwise). A short silent MP4, as some sites serve instead of GIFs,
  stays a ``video``: it is a real video file and inserts as a clip.
* ``video``  everything else with a moving picture, with or without sound.

Fingerprint (``fingerprint``): the file's size and a SHA-256 of its bytes;
files above 3 MiB are hashed from three 1 MiB samples (start, middle, end)
instead of whole. Small files, which most memes are, are therefore compared
exactly. For larger ones a different file would have to have exactly the
same size and the same bytes at the start (container header, for MP4
often the index), the middle and the end; any edit, re-encode or different
download changes bytes throughout, so in practice that only happens for the
same file. It costs at most 3 MiB of reading per file, so recognising a
1 GB video is as quick as a 1 MB one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import unicodedata
import uuid
from pathlib import Path

from . import ffmpeg_utils, storage
from .models import AssetKind, AssetOrigin, LibraryAsset


class MediaError(Exception):
    """The file is not media kitcut can use; the message says why."""


# file name endings worth looking at in the drop folder (anything else there
# is ignored without being opened); the kind is still decided by the content
VIDEO_EXTENSIONS = frozenset({
    ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".mpg",
    ".mpeg", ".3gp", ".flv", ".wmv", ".ogv",
})
AUDIO_EXTENSIONS = frozenset({
    ".mp3", ".m4a", ".aac", ".wav", ".aif", ".aiff", ".flac", ".ogg", ".oga",
    ".opus", ".caf", ".wma",
})
IMAGE_EXTENSIONS = frozenset({
    ".gif", ".png", ".apng", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff",
})
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS | IMAGE_EXTENSIONS

STILL_IMAGE_SECONDS = 3.0  # how long a still image is shown when nothing says otherwise
MIN_TRIM_SECONDS = 0.1
MAX_TAGS = 30
MAX_TAG_LENGTH = 40

# containers that hold one picture (ffprobe's format names)
_IMAGE_FORMATS = ("image2", "_pipe")
# containers whose many frames make an animation without sound
_ANIMATED_FORMATS = frozenset({"gif", "apng", "webp_pipe"})

# every read-modify-write of an asset (edits, use counts, fingerprints) holds
# this, so two requests never undo each other's change
_lock = threading.RLock()


def new_asset_id() -> str:
    return "asset_" + uuid.uuid4().hex[:10]


# ---- recognising files -------------------------------------------------------------

FULL_HASH_LIMIT = 3 * 1024 * 1024
SAMPLE = 1024 * 1024


def fingerprint(path: Path) -> str:
    """Size plus a SHA-256 of the whole file (up to 3 MiB) or of 1 MiB at
    its start, middle and end (see the module notes)."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        if size <= FULL_HASH_LIMIT:
            for chunk in iter(lambda: f.read(SAMPLE), b""):
                h.update(chunk)
        else:
            for offset in (0, size // 2 - SAMPLE // 2, size - SAMPLE):
                f.seek(offset)
                h.update(f.read(SAMPLE))
    return f"v1:{size}:{h.hexdigest()[:40]}"


def asset_fingerprint(asset: LibraryAsset) -> str | None:
    """The asset's fingerprint, worked out from its stored copy (and saved)
    for assets added before fingerprints existed."""
    if asset.fingerprint:
        return asset.fingerprint
    src = storage.find_asset_source(asset.id)
    if src is None:
        return None
    try:
        fp = fingerprint(src)
    except OSError:
        return None
    with _lock:
        current = storage.load_asset(asset.id)
        if current is not None and not current.fingerprint:
            current.fingerprint = fp
            storage.save_asset(current)
    asset.fingerprint = fp
    return fp


def fingerprint_index() -> dict[str, str]:
    """fingerprint -> asset id for every asset in the library."""
    index: dict[str, str] = {}
    for a in storage.list_library():
        fp = asset_fingerprint(a)
        if fp and fp not in index:
            index[fp] = a.id
    return index


# ---- what kind of media a file is --------------------------------------------------


def _picture_details(path: Path) -> dict | None:
    """Container and picture-stream details ffprobe gives beyond
    `ffmpeg_utils.probe`: format name, codec, frame count, whether the
    picture is only cover art. None when ffprobe cannot read the file."""
    cmd = [
        "ffprobe", "-v", "error", "-count_packets",
        "-show_entries",
        "format=format_name,duration:stream=index,codec_type,codec_name,nb_read_packets,"
        "avg_frame_rate:stream_disposition=attached_pic",
        "-of", "json", str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    try:
        data = json.loads(out.stdout or "{}")
    except ValueError:
        return None
    streams = data.get("streams") or []
    pictures = [s for s in streams if s.get("codec_type") == "video"]
    moving = [s for s in pictures if not (s.get("disposition") or {}).get("attached_pic")]
    main = moving[0] if moving else None
    frames = None
    if main is not None:
        try:
            frames = int(main.get("nb_read_packets"))
        except (TypeError, ValueError):
            frames = None
    return {
        "format": (data.get("format") or {}).get("format_name") or "",
        "codec": main.get("codec_name") if main else None,
        "frames": frames,
        "cover_only": bool(pictures) and not moving,
    }


def _packet_seconds(path: Path) -> float | None:
    """Length of an animation from its frames' own durations (animated PNGs
    report no overall duration)."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=duration_time", "-of", "csv=p=0", str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    total = 0.0
    for line in out.stdout.split():
        try:
            total += float(line.strip(","))
        except ValueError:
            continue
    return round(total, 3) or None


def _animated_webp(path: Path) -> dict | None:
    """Width, height and length of an animated WebP, read from its chunks
    (ffprobe before 7.1 cannot read those). None for anything else."""
    try:
        with path.open("rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WEBP":
                return None
            data = f.read(64 * 1024 * 1024)
    except OSError:
        return None
    pos = 0
    width = height = None
    animated = False
    frames = 0
    total_ms = 0
    while pos + 8 <= len(data):
        tag = data[pos:pos + 4]
        size = int.from_bytes(data[pos + 4:pos + 8], "little")
        body = data[pos + 8:pos + 8 + size]
        if tag == b"VP8X" and len(body) >= 10:
            animated = bool(body[0] & 0x02)
            width = int.from_bytes(body[4:7], "little") + 1
            height = int.from_bytes(body[7:10], "little") + 1
        elif tag == b"ANMF" and len(body) >= 16:
            frames += 1
            total_ms += int.from_bytes(body[12:15], "little")
        pos += 8 + size + (size & 1)
    if not animated or frames < 2:
        return None
    return {"width": width, "height": height, "duration": total_ms / 1000 or None, "frames": frames}


def describe(path: Path) -> dict:
    """Kind, length, picture size and sound of a media file, and whether it
    has a picture to make a thumbnail of (`thumb`).

    Raises MediaError when it is not media kitcut can use."""
    webp = _animated_webp(path)
    if webp is not None:
        return {
            "kind": AssetKind.gif, "duration": webp["duration"], "width": webp["width"],
            "height": webp["height"], "fps": None, "has_audio": False, "audio_rate": None,
            "thumb": True,  # ffmpeg before 7.1 cannot decode these: then there is none
        }
    try:
        meta = ffmpeg_utils.probe(path)
    except ffmpeg_utils.FFmpegError as exc:
        text = str(exc).strip()
        reason = (text.splitlines()[-1] if text else "").replace(f"{path}: ", "")
        plain = "not a picture, video or sound file kitcut can read"
        raise MediaError(f"{plain} ({reason})" if reason else plain) from None
    has_audio = bool(meta.get("has_audio", meta.get("audio_rate") is not None))
    info = {
        "duration": meta.get("duration"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "fps": meta.get("fps"),
        "has_audio": has_audio,
        "audio_rate": meta.get("audio_rate"),
    }
    details = _picture_details(path)
    if details is None:
        # ffprobe answered `probe` but not the details: decide as before
        info["kind"] = AssetKind.video if info["width"] is not None else AssetKind.audio
        info["thumb"] = info["kind"] == AssetKind.video
        return info
    info["thumb"] = True
    if details["cover_only"]:
        info.update(kind=AssetKind.audio, width=None, height=None, fps=None)
    elif info["width"] is None or details["codec"] is None:
        info["kind"] = AssetKind.audio
        info["thumb"] = False
    else:
        fmt = details["format"]
        frames = details["frames"]
        if fmt in _ANIMATED_FORMATS or details["codec"] in ("gif", "apng"):
            info["kind"] = AssetKind.gif if (frames or 0) > 1 else AssetKind.image
        elif fmt == "image2" or fmt.endswith("_pipe"):
            info["kind"] = AssetKind.image
        else:
            info["kind"] = AssetKind.video
    if info["kind"] in (AssetKind.image, AssetKind.gif):
        info["has_audio"] = False
        info["audio_rate"] = None
    if info["kind"] == AssetKind.image:
        info["duration"] = None
        info["fps"] = None
    if info["kind"] == AssetKind.gif and not info["duration"]:
        info["duration"] = _packet_seconds(path)
    if info["kind"] == AssetKind.audio and not has_audio:
        raise MediaError("no picture or sound in the file")
    return info


def _make_thumb(asset_id: str, src: Path, kind: AssetKind, duration: float | None) -> None:
    """A small JPEG for the library card: a frame a quarter of the way in for
    videos; the first frame of animations, the picture itself, or an audio
    file's cover art for the rest. Cosmetic: a failure leaves the asset
    without one."""
    dst = storage.asset_thumb_path(asset_id)
    try:
        if kind == AssetKind.video:
            ffmpeg_utils.extract_thumb(src, dst, (duration or 0.0) * 0.25)
        else:
            # no seeking: on a single picture it finds no frame at all
            out = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-frames:v", "1",
                 "-vf", "scale=-2:270", str(dst)],
                capture_output=True, text=True, timeout=60,
            )
            if out.returncode != 0:
                raise ffmpeg_utils.FFmpegError(out.stderr.strip())
        if not dst.exists() or dst.stat().st_size == 0:
            raise ffmpeg_utils.FFmpegError("no frame")
    except Exception:  # noqa: BLE001 - thumbnail is cosmetic, never fatal
        dst.unlink(missing_ok=True)


def register(
    asset_id: str,
    path: Path,
    *,
    name: str,
    origin: AssetOrigin | None = None,
    tags: list[str] | None = None,
    trim: tuple[float | None, float | None] | None = None,
    fingerprint_value: str | None = None,
) -> LibraryAsset:
    """Make an asset of a file already stored as its `source.<ext>`: work out
    what it is, make its thumbnail and save it. On failure the asset's
    folder is removed and MediaError raised."""
    try:
        info = describe(path)
        fp = fingerprint_value or fingerprint(path)
    except (MediaError, OSError) as exc:
        storage.delete_asset(asset_id)
        raise MediaError(str(exc)) from None
    asset = LibraryAsset(
        id=asset_id,
        name=clean_name(name) or asset_id,
        kind=info["kind"],
        duration=info["duration"],
        width=info["width"],
        height=info["height"],
        fps=info["fps"],
        audio_rate=info["audio_rate"],
        has_audio=info["has_audio"],
        source_filename=path.name,
        created_at=time.time(),
        tags=normalize_tags(tags or []),
        origin=origin or AssetOrigin(),
        fingerprint=fp,
    )
    if trim is not None and asset.kind != AssetKind.image:
        try:
            _apply_trim(asset, trim[0], trim[1], {"trim_in", "trim_out"})
        except ValueError:
            pass  # a part outside the file: keep the whole file
    storage.save_asset(asset)
    if info.get("thumb"):
        _make_thumb(asset_id, path, info["kind"], info["duration"])
    return asset


def add_file(
    src: Path,
    *,
    name: str,
    origin: AssetOrigin,
    tags: list[str] | None = None,
    move: bool = False,
    trim: tuple[float | None, float | None] | None = None,
    fingerprint_value: str | None = None,
) -> LibraryAsset:
    """Bring a file into the library as a new asset: copied (or moved, for
    our own downloads) into the asset's folder, then registered."""
    asset_id = new_asset_id()
    storage.ensure_asset_dir(asset_id)
    suffix = src.suffix.lower() or ".bin"
    dst = storage.asset_source_path(asset_id, suffix)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        if move:
            shutil.move(str(src), str(tmp))
        else:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except OSError as exc:
        storage.delete_asset(asset_id)
        raise MediaError(f"could not copy the file: {exc.strerror or exc}") from None
    return register(
        asset_id, dst, name=name, origin=origin, tags=tags, trim=trim,
        fingerprint_value=fingerprint_value,
    )


# ---- names and tags -------------------------------------------------------------------


def clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", name or "").strip()[:200]


def normalize_tags(tags: list[str]) -> list[str]:
    """Tags as typed, trimmed: commas split one entry into several, a leading
    `#` is dropped, the same tag twice (ignoring case and Turkish/accented
    letters) is kept once, in the first spelling."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        for part in str(raw).split(","):
            tag = re.sub(r"\s+", " ", part).strip().lstrip("#").strip()[:MAX_TAG_LENGTH].strip()
            key = fold(tag)
            if not tag or key in seen:
                continue
            seen.add(key)
            out.append(tag)
            if len(out) >= MAX_TAGS:
                return out
    return out


# ---- search ---------------------------------------------------------------------------

# Turkish has a dotted and a dotless i in both cases (i/İ, ı/I). Plain
# lower-casing gets them wrong ("I" -> "i" is wrong in Turkish, "İ" turns
# into "i" plus a dot), so all four become a plain "i" first. Accents are
# then dropped (ş -> s, ğ -> g, ü -> u, é -> e), so a search typed on any
# keyboard finds the name: "ISIK" finds "ışık", "İYİ" finds "iyi", "isik"
# finds "IŞIK".
_I_FORMS = str.maketrans({"İ": "i", "I": "i", "ı": "i", "i": "i"})


def fold(text: str) -> str:
    text = (text or "").translate(_I_FORMS)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.casefold()


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^\w]+", fold(text)) if w]


def _match_score(asset: LibraryAsset, terms: list[str]) -> int | None:
    """None when the asset does not match every search term; otherwise lower
    is better: the name starts with the search, a word of the name or a tag
    starts with each term, or the terms only appear inside words."""
    name = fold(asset.name)
    tags = [fold(t) for t in asset.tags]
    hay = " ".join([name, *tags])
    if not all(t in hay for t in terms):
        return None
    query = " ".join(terms)
    if name == query:
        return 0
    if name.startswith(query):
        return 1
    words = set(_words(asset.name))
    for t in tags:
        words.update(_words(t))
    if all(any(w.startswith(t) for w in words) for t in terms):
        return 2
    return 3


SORTS = ("recent", "used", "name", "added")


def _natural(text: str) -> tuple:
    return tuple(
        (0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", fold(text)) if p
    )


def _recent_key(a: LibraryAsset) -> tuple:
    # used ones first (latest use first), then never-used ones, newest first
    return (0, -(a.last_used or 0.0), -a.created_at) if a.last_used else (1, 0.0, -a.created_at)


def query(
    q: str | None = None,
    kind: AssetKind | str | None = None,
    tag: str | None = None,
    favorite: bool | None = None,
    sort: str | None = None,
) -> list[LibraryAsset]:
    """The library, filtered and sorted. Without arguments: every asset,
    oldest first (as the library has always been listed).

    `q`: every word must appear in the name or a tag (case, Turkish i forms
    and accents ignored); without `sort` the best matches come first. `tag`:
    one tag, or several separated by commas (all must be present).
    `sort`: recent (last used, then newest), used (most used), name, added
    (newest first)."""
    assets = storage.list_library()
    if kind:
        k = AssetKind(kind)
        assets = [a for a in assets if a.kind == k]
    if favorite is not None:
        assets = [a for a in assets if a.favorite == favorite]
    if tag:
        wanted = [fold(t) for t in normalize_tags([tag])]
        assets = [a for a in assets if all(w in {fold(x) for x in a.tags} for w in wanted)]
    scores: dict[str, int] = {}
    if q and q.strip():
        terms = fold(q).split()
        kept = []
        for a in assets:
            s = _match_score(a, terms)
            if s is not None:
                scores[a.id] = s
                kept.append(a)
        assets = kept
    if sort == "recent":
        assets.sort(key=_recent_key)
    elif sort == "used":
        assets.sort(key=lambda a: (-a.use_count, -(a.last_used or 0.0), -a.created_at))
    elif sort == "name":
        assets.sort(key=lambda a: (_natural(a.name), a.created_at))
    elif sort == "added":
        assets.sort(key=lambda a: -a.created_at)
    elif scores:
        assets.sort(key=lambda a: (scores[a.id], _recent_key(a)))
    return assets


def tag_counts() -> list[dict]:
    """Every tag in the library with how many assets carry it, most used
    first. Spellings that differ only in case or accents count as one, shown
    in the most common spelling (on a tie, the one added first)."""
    counts: dict[str, int] = {}
    spellings: dict[str, dict[str, int]] = {}
    for a in storage.list_library():  # oldest first
        for t in a.tags:
            key = fold(t)
            counts[key] = counts.get(key, 0) + 1
            seen = spellings.setdefault(key, {})
            seen[t] = seen.get(t, 0) + 1
    out = []
    for key in sorted(counts, key=lambda k: (-counts[k], k)):
        seen = spellings[key]
        best = max(seen, key=lambda t: seen[t])  # max keeps the first of equals
        out.append({"tag": best, "count": counts[key]})
    return out


# ---- changing assets ----------------------------------------------------------------------


class UpdateError(ValueError):
    """A change that cannot be made; the message says why."""


def _apply_trim(asset: LibraryAsset, trim_in, trim_out, fields: set[str]) -> None:
    if asset.kind == AssetKind.image:
        raise UpdateError("a still image has no length to trim")
    lo = asset.trim_in
    hi = asset.trim_out
    if "trim_in" in fields:
        lo = 0.0 if trim_in is None else float(trim_in)
    if "trim_out" in fields:
        hi = None if trim_out is None else float(trim_out)
    if not math.isfinite(lo) or (hi is not None and not math.isfinite(hi)):
        raise UpdateError("the trim must be given in seconds")
    dur = asset.duration
    if lo < 0:
        raise UpdateError("the start of the trim cannot be before the start of the file")
    if dur is not None:
        if hi is not None and hi > dur + 0.05:
            raise UpdateError(f"the end of the trim is after the end of the file ({dur:.2f} s)")
        if hi is not None and hi >= dur - 0.01:
            hi = None  # to the end
        if lo >= dur - MIN_TRIM_SECONDS / 2:
            raise UpdateError(f"the start of the trim is at or after the end of the file ({dur:.2f} s)")
    end = hi if hi is not None else dur
    if end is not None and end - lo < MIN_TRIM_SECONDS - 1e-9:
        raise UpdateError(f"the trimmed part must be at least {MIN_TRIM_SECONDS} s long")
    asset.trim_in = round(lo, 3)
    asset.trim_out = None if hi is None else round(hi, 3)


def update(asset_id: str, changes: dict) -> LibraryAsset | None:
    """Apply `changes` (any of name, tags, favorite, trim_in, trim_out; a
    trim value of None means the start / the end of the file). Returns the
    saved asset, or None when it does not exist. Raises UpdateError."""
    with _lock:
        asset = storage.load_asset(asset_id)
        if asset is None:
            return None
        if "name" in changes and changes["name"] is not None:
            asset.name = clean_name(changes["name"]) or asset.name
        if "tags" in changes and changes["tags"] is not None:
            asset.tags = normalize_tags(changes["tags"])
        if "favorite" in changes and changes["favorite"] is not None:
            asset.favorite = bool(changes["favorite"])
        trim_fields = {f for f in ("trim_in", "trim_out") if f in changes}
        if trim_fields:
            _apply_trim(asset, changes.get("trim_in"), changes.get("trim_out"), trim_fields)
        storage.save_asset(asset)
        return asset


def mark_used(asset_id: str) -> None:
    """Count one use of the asset (inserted as a clip, put over a video)."""
    with _lock:
        asset = storage.load_asset(asset_id)
        if asset is None:
            return
        asset.use_count += 1
        asset.last_used = time.time()
        storage.save_asset(asset)


def trimmed_length(asset: LibraryAsset, start: float | None = None) -> float:
    """Seconds an asset plays for from `start` (default: its trim start) to
    its trim end; still images (and files of unknown length) count as
    STILL_IMAGE_SECONDS."""
    if asset.kind == AssetKind.image or not asset.duration:
        return STILL_IMAGE_SECONDS
    lo = asset.trim_in if start is None else start
    hi = asset.trim_out if asset.trim_out is not None else asset.duration
    return max(0.0, hi - lo)
