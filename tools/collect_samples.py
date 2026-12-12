#!/usr/bin/env python3
"""Collect small, shareable samples of real footage for tuning kitcut's cut engine.

Nothing is uploaded by this script: it only writes files into an output folder
(meant to be a clone of a PRIVATE git repository), which you then commit and push
yourself. Raw video never leaves your machine — only audio extracts, kitcut's
project.json files and Final Cut XML exports (plus small picture proxies if you
pass --video).

    # clips you have already processed in kitcut (transcripts + cuts + audio)
    python3 tools/collect_samples.py --out ~/kitcut-samples --kitcut

    # a video you finished by hand in Final Cut: File > Export XML..., then
    python3 tools/collect_samples.py --out ~/kitcut-samples --fcpxml ~/Desktop/MyVideo.fcpxml

Needs only Python 3.9+ and ffmpeg/ffprobe on the PATH (kitcut needs them anyway).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlparse

GITHUB_FILE_LIMIT = 95 * 1024 * 1024  # GitHub rejects files of 100 MB and more
MEDIA_EXT = {
    ".mov", ".mp4", ".m4v", ".mxf", ".mts", ".avi", ".mkv",
    ".wav", ".aif", ".aiff", ".mp3", ".m4a", ".aac", ".caf", ".flac",
}


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def _seconds(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):  # missing or "N/A"
        return None


def probe(path: Path) -> dict:
    """Duration and stream facts via ffprobe ({} when the file can't be read).
    ``start_time`` is where the stream starts on the file's timeline, in
    seconds (None if unknown): the audio extract's sample 0 is the audio
    stream's start, so a sound that starts later or earlier than the picture
    shows up as a difference between the two."""
    r = run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,codec_name,sample_rate,channels,r_frame_rate,width,height,"
        "start_time",
        "-of", "json", str(path),
    ])
    if r.returncode != 0:
        return {}
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        return {}
    out: dict = {"duration": float(data.get("format", {}).get("duration") or 0.0)}
    for s in data.get("streams", []):
        if s.get("codec_type") == "audio" and "audio" not in out:
            out["audio"] = {
                "codec": s.get("codec_name"),
                "sample_rate": int(s.get("sample_rate") or 0),
                "channels": int(s.get("channels") or 0),
                "start_time": _seconds(s.get("start_time")),
            }
        if s.get("codec_type") == "video" and "video" not in out:
            out["video"] = {
                "codec": s.get("codec_name"),
                "fps": s.get("r_frame_rate"),
                "width": s.get("width"),
                "height": s.get("height"),
                "start_time": _seconds(s.get("start_time")),
            }
    return out


def extract_audio(src: Path, dst: Path, force: bool) -> str:
    """First audio stream → FLAC (lossless, original rate and channels, 16-bit).
    Falls back to mono when the result would be too large for GitHub."""
    if dst.exists() and not force:
        return "exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    base = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn", "-map", "0:a:0",
            "-c:a", "flac", "-sample_fmt", "s16"]
    r = run(base + [str(dst)])
    if r.returncode != 0:
        dst.unlink(missing_ok=True)
        return f"failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'ffmpeg error'}"
    if dst.stat().st_size > GITHUB_FILE_LIMIT:
        r = run(base + ["-ac", "1", str(dst)])
        if r.returncode != 0 or dst.stat().st_size > GITHUB_FILE_LIMIT:
            dst.unlink(missing_ok=True)
            return "skipped: too large even as mono (over 95 MB)"
        return "ok (mono: stereo was too large)"
    return "ok"


def make_proxy(src: Path, dst: Path, force: bool) -> str:
    """Small 360p picture proxy without sound (for frame-selection tests)."""
    if dst.exists() and not force:
        return "exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    common = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-an", "-vf", "scale=-2:360"]
    for enc in (["-c:v", "h264_videotoolbox", "-b:v", "700k"],
                ["-c:v", "libx264", "-preset", "veryfast", "-crf", "30"]):
        r = run(common + enc + ["-pix_fmt", "yuv420p", str(dst)])
        if r.returncode == 0 and dst.exists():
            if dst.stat().st_size > GITHUB_FILE_LIMIT:
                dst.unlink()
                return "skipped: proxy over 95 MB"
            return "ok"
    dst.unlink(missing_ok=True)
    return "failed"


# --------------------------------------------------------------- kitcut media

def collect_kitcut(repo: Path, out: Path, reel_filter: str | None, limit_min: float,
                   video: bool, force: bool) -> list[dict]:
    media = repo / "media"
    if not media.is_dir():
        sys.exit(f"no media folder at {media} — pass the kitcut folder with --kitcut PATH")
    reels = []
    for rj in sorted((media / "reels").glob("*.json")) if (media / "reels").is_dir() else []:
        try:
            reels.append(json.loads(rj.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    if reel_filter:
        reels = [r for r in reels if reel_filter.lower() in (r.get("name", "").lower(), r.get("id", "").lower())
                 or reel_filter.lower() in r.get("name", "").lower()]
        if not reels:
            sys.exit(f"no reel matches {reel_filter!r}")
    # clips in reel order first, then anything not in a reel (unless filtering)
    ordered: list[str] = []
    for r in reels:
        ordered += [c for c in r.get("clip_ids", []) if c not in ordered]
    if not reel_filter:
        ordered += [d.name for d in sorted(media.iterdir())
                    if (d / "project.json").exists() and d.name not in ordered]

    dest = out / "kitcut"
    for r in reels:
        (dest / "reels").mkdir(parents=True, exist_ok=True)
        (dest / "reels" / f"{r['id']}.json").write_text(json.dumps(r, indent=2))

    rows: list[dict] = []
    used = 0.0
    for cid in ordered:
        pj = media / cid / "project.json"
        if not pj.exists():
            continue
        try:
            proj = json.loads(pj.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        row = {"clip": cid, "name": proj.get("name"), "status": "", "minutes": 0.0}
        rows.append(row)
        if proj.get("asset_id"):
            row["status"] = "skipped: library clip"
            continue
        if not proj.get("segments"):
            row["status"] = "skipped: not transcribed yet"
            continue
        dur = float(proj.get("duration") or 0.0)
        if used + dur > limit_min * 60 and used > 0:
            row["status"] = f"skipped: over the {limit_min:g}-minute limit (raise with --limit-minutes)"
            continue
        src = next(iter(sorted((media / cid).glob("source.*"))), None)
        cdir = dest / cid
        cdir.mkdir(parents=True, exist_ok=True)
        if src is not None and src.exists():  # symlink whose target is still there
            status = extract_audio(src, cdir / "audio.flac", force)
        elif (media / cid / "audio.wav").exists():
            shutil.copy2(media / cid / "audio.wav", cdir / "audio_16k.wav")
            status = "ok (original missing: copied kitcut's 16 kHz audio instead)"
        else:
            status = "skipped: source file not found"
        row["status"] = status
        if status.startswith(("ok", "exists")):
            shutil.copy2(pj, cdir / "project.json")
            used += dur
            row["minutes"] = round(dur / 60, 2)
            if video:
                proxy = media / cid / "proxy.mp4"
                if proxy.exists() and proxy.stat().st_size <= GITHUB_FILE_LIMIT:
                    shutil.copy2(proxy, cdir / "proxy.mp4")
                    row["video"] = "ok (kitcut proxy)"
                elif src is not None and src.exists():
                    row["video"] = make_proxy(src, cdir / "proxy360.mp4", force)
    return rows


# --------------------------------------------------------------------- fcpxml

def _fcpxml_file(path: Path) -> Path:
    """A .fcpxmld bundle is a folder with Info.fcpxml inside."""
    if path.is_dir():
        inner = path / "Info.fcpxml"
        if not inner.exists():
            sys.exit(f"{path} is a folder without Info.fcpxml")
        return inner
    return path


def _asset_sources(root: ET.Element) -> list[dict]:
    assets = []
    for a in root.iter("asset"):
        src = a.get("src")
        if not src:
            rep = a.find("media-rep[@kind='original-media']")
            if rep is None:
                rep = a.find("media-rep")
            src = rep.get("src") if rep is not None else None
        assets.append({
            "id": a.get("id"), "name": a.get("name"), "src": src,
            "duration": a.get("duration"), "start": a.get("start"),
            "hasVideo": a.get("hasVideo"), "hasAudio": a.get("hasAudio"),
        })
    return assets


def collect_fcpxml(xml_path: Path, out: Path, limit_min: float, video: bool,
                   force: bool) -> list[dict]:
    xml_file = _fcpxml_file(xml_path)
    try:
        root = ET.parse(xml_file).getroot()
    except ET.ParseError as e:
        sys.exit(f"could not parse {xml_file}: {e}")
    stem = xml_path.stem
    dest = out / "fcp" / stem
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(xml_file, dest / f"{stem}.fcpxml")

    rows: list[dict] = []
    manifest: list[dict] = []
    seen: dict[str, str] = {}  # source path -> output stem (same file used by many assets)
    used_names: set[str] = set()
    for a in _asset_sources(root):
        entry = dict(a)
        manifest.append(entry)
        src_url = a["src"]
        if not src_url:
            entry["collected"] = "no source url"
            continue
        parsed = urlparse(src_url)
        path = Path(unquote(parsed.path)) if parsed.scheme in ("file", "") else None
        row = {"asset": a["name"] or a["id"], "status": "", "minutes": 0.0}
        rows.append(row)
        if path is None or not path.exists():
            row["status"] = entry["collected"] = "skipped: file not found on this machine"
            continue
        if path.suffix.lower() not in MEDIA_EXT:
            row["status"] = entry["collected"] = "skipped: not audio/video"
            continue
        key = str(path.resolve())
        if key in seen:
            entry["audio"] = f"audio/{seen[key]}.flac"
            row["status"] = entry["collected"] = "same file as another asset"
            continue
        info = probe(path)
        entry["probe"] = info
        if "audio" not in info:
            row["status"] = entry["collected"] = "skipped: no audio stream"
            continue
        minutes = info.get("duration", 0.0) / 60
        if minutes > limit_min:
            row["status"] = entry["collected"] = (
                f"skipped: {minutes:.0f} min long (over --limit-minutes {limit_min:g})")
            continue
        name = path.stem
        n = 2
        while name in used_names:  # two different files with the same name
            name = f"{path.stem}_{n}"
            n += 1
        used_names.add(name)
        status = extract_audio(path, dest / "audio" / f"{name}.flac", force)
        row["status"] = entry["collected"] = status
        if status.startswith(("ok", "exists")):
            seen[key] = name
            entry["audio"] = f"audio/{name}.flac"
            row["minutes"] = round(minutes, 2)
            if video and "video" in info:
                row["video"] = make_proxy(path, dest / "video" / f"{name}.mp4", force)
                if row["video"] in ("ok", "exists"):
                    entry["video"] = f"video/{name}.mp4"
    (dest / "assets.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return rows


# ----------------------------------------------------------------------- main

def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*")
               if f.is_file() and ".git" not in f.parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path,
                    help="output folder: your clone of the PRIVATE samples repository")
    ap.add_argument("--kitcut", nargs="?", const=str(Path(__file__).resolve().parent.parent),
                    help="collect clips already processed in kitcut (optional path to the kitcut folder)")
    ap.add_argument("--reel", help="only this reel (name or id) from kitcut")
    ap.add_argument("--fcpxml", action="append", default=[], type=Path,
                    help="a Final Cut XML export (.fcpxml or .fcpxmld) of a finished video; repeatable")
    ap.add_argument("--limit-minutes", type=float, default=30.0,
                    help="kitcut: total minutes of audio to collect; Final Cut: skip single files longer than this (default 30)")
    ap.add_argument("--video", action="store_true", help="also add small picture proxies (no sound)")
    ap.add_argument("--force", action="store_true", help="re-create files that already exist")
    args = ap.parse_args()

    if not args.kitcut and not args.fcpxml:
        ap.error("nothing to do: pass --kitcut and/or --fcpxml FILE")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found on the PATH")
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.kitcut:
        print(f"\nkitcut clips from {args.kitcut}")
        for r in collect_kitcut(Path(args.kitcut).expanduser().resolve(), out, args.reel,
                                args.limit_minutes, args.video, args.force):
            extra = f"  video: {r['video']}" if "video" in r else ""
            print(f"  {str(r['name'])[:40]:40}  {r['minutes']:6.2f} min  {r['status']}{extra}")
    for x in args.fcpxml:
        x = x.expanduser()
        if not x.exists():
            sys.exit(f"not found: {x}")
        print(f"\nFinal Cut project {x.name}")
        for r in collect_fcpxml(x, out, args.limit_minutes, args.video, args.force):
            extra = f"  video: {r['video']}" if "video" in r else ""
            print(f"  {str(r['asset'])[:40]:40}  {r['minutes']:6.2f} min  {r['status']}{extra}")

    size = folder_size(out)
    print(f"\n{out} now holds {size / 1e6:.0f} MB.")
    if size > 900e6:
        print("That is a lot for a git repository (GitHub recommends under 1 GB): "
              "consider a smaller --limit-minutes or --reel.")
    print("Next:\n"
          f"  cd {out}\n"
          "  git add -A && git commit -m \"samples\" && git push")


if __name__ == "__main__":
    main()
