"""Phase 10 benchmark: ASR candidates for kitcut (dev-only, not shipped).

Transcribes the repo's `sample_tr.MP4` audio through each candidate and prints
wall time, xRT (audio seconds per wall second — higher is faster), word counts
and a similarity score against the large-v3 baseline text. whisperx alignment
is timed separately (it may dominate once ASR is fast).

Usage:
    .venv/bin/python bench_transcribe.py [--skip mlx] [--audio path.wav]

Results are recorded in .plan/phase-10-transcription-speed.md.
"""
from __future__ import annotations

import argparse
import difflib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app import ffmpeg_utils  # noqa: E402
from app.models import Segment, Word  # noqa: E402
from app.storage import BASE_DIR, MODEL_DIR  # noqa: E402

SAMPLE = BASE_DIR / "sample_tr.MP4"
OUT_DIR = Path(__file__).parent / "bench_out"


def extract_sample_audio() -> Path:
    wav = OUT_DIR / "sample_tr.wav"
    if not wav.exists():
        OUT_DIR.mkdir(exist_ok=True)
        ffmpeg_utils.extract_audio(SAMPLE, wav)
    return wav


def to_app_segments(rows: list[dict]) -> list[Segment]:
    return [
        Segment(
            id=i,
            start=r["start"],
            end=r["end"],
            text=r["text"].strip(),
            words=[Word(text=w["word"], start=w["start"], end=w["end"]) for w in r["words"]],
        )
        for i, r in enumerate(rows)
    ]


def bench_faster_whisper(audio: Path, model_size: str, batched: bool) -> dict:
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(
        model_size, device="cpu", compute_type="int8", download_root=str(MODEL_DIR)
    )
    load_s = time.perf_counter() - t0

    runner = BatchedInferencePipeline(model) if batched else model
    # batched REQUIRES VAD chunking (vad_filter=True) — a production caveat:
    # the plain path deliberately keeps vad_filter=False so music/b-roll spans
    # still transcribe.
    kwargs = {"batch_size": 8, "vad_filter": True} if batched else {"vad_filter": False}
    t0 = time.perf_counter()
    seg_gen, info = runner.transcribe(
        str(audio), language=None, word_timestamps=True, **kwargs
    )
    rows = [
        {
            "start": s.start,
            "end": s.end,
            "text": s.text,
            "words": [
                {"word": w.word, "start": w.start, "end": w.end}
                for w in (s.words or [])
                if w.start is not None and w.end is not None
            ],
        }
        for s in seg_gen
    ]
    wall = time.perf_counter() - t0
    name = f"faster-whisper {model_size}{' (batched)' if batched else ''}"
    return {
        "name": name,
        "load_s": load_s,
        "wall_s": wall,
        "audio_s": info.duration,
        "language": info.language,
        "rows": rows,
    }


def bench_mlx(audio: Path, repo: str) -> dict:
    import mlx_whisper

    # first call downloads + loads; time a tiny warmup separately so wall_s is inference
    t0 = time.perf_counter()
    result = mlx_whisper.transcribe(
        str(audio), path_or_hf_repo=repo, word_timestamps=True
    )
    wall = time.perf_counter() - t0
    rows = [
        {
            "start": s["start"],
            "end": s["end"],
            "text": s["text"],
            "words": [
                {"word": w["word"], "start": w["start"], "end": w["end"]}
                for w in s.get("words", [])
            ],
        }
        for s in result["segments"]
    ]
    return {
        "name": f"mlx-whisper {repo.split('/')[-1]}",
        "load_s": 0.0,  # folded into wall on the first run; re-run for steady state
        "wall_s": wall,
        "audio_s": max((r["end"] for r in rows), default=0.0),
        "language": result.get("language"),
        "rows": rows,
    }


def bench_alignment(audio: Path, rows: list[dict], language: str) -> float:
    from app.align import align_segments

    segs = to_app_segments(rows)
    t0 = time.perf_counter()
    refined, err = align_segments(audio, segs, language)
    wall = time.perf_counter() - t0
    if refined is None:
        print(f"  (alignment failed: {err})")
    return wall


def text_of(res: dict) -> str:
    return " ".join(r["text"].strip() for r in res["rows"]).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", type=Path, default=None)
    ap.add_argument("--skip", nargs="*", default=[], help="candidates to skip (e.g. mlx baseline)")
    ap.add_argument("--align", action="store_true", help="also time whisperx alignment")
    args = ap.parse_args()

    audio = args.audio or extract_sample_audio()
    print(f"audio: {audio}")

    candidates = []
    if "baseline" not in args.skip:
        candidates.append(lambda: bench_faster_whisper(audio, "large-v3", batched=False))
    if "turbo" not in args.skip:
        candidates.append(lambda: bench_faster_whisper(audio, "large-v3-turbo", batched=False))
    if "batched" not in args.skip:
        candidates.append(lambda: bench_faster_whisper(audio, "large-v3-turbo", batched=True))
    if "mlx" not in args.skip:
        candidates.append(lambda: bench_mlx(audio, "mlx-community/whisper-large-v3-turbo"))

    results = []
    for cand in candidates:
        try:
            res = cand()
        except Exception as exc:  # noqa: BLE001 - report and continue benching
            print(f"FAILED: {exc!r}")
            continue
        res["text"] = text_of(res)
        res["n_words"] = sum(len(r["words"]) for r in res["rows"])
        results.append(res)
        xrt = res["audio_s"] / res["wall_s"] if res["wall_s"] else 0
        print(
            f"{res['name']:44s} load {res['load_s']:6.1f}s  wall {res['wall_s']:6.1f}s  "
            f"xRT {xrt:5.1f}  words {res['n_words']:4d}  lang {res['language']}"
        )
        (OUT_DIR / f"{res['name'].replace(' ', '_').replace('/', '-')}.txt").write_text(
            res["text"]
        )

    if len(results) > 1:
        base = results[0]
        print("\nsimilarity vs", base["name"])
        for res in results[1:]:
            ratio = difflib.SequenceMatcher(None, base["text"], res["text"]).ratio()
            print(f"  {res['name']:44s} {ratio:.3f}")

    if args.align and results:
        base = results[0]
        wall = bench_alignment(audio, base["rows"], base["language"] or "tr")
        print(f"\nwhisperx alignment on {base['name']}: {wall:.1f}s")


if __name__ == "__main__":
    main()
