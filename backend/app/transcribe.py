from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from .models import Segment, Word
from .storage import MODEL_DIR

DEFAULT_MODEL = os.environ.get("KITCUT_MODEL", "small")
# ASR backend: "mlx" (Apple-GPU via mlx-whisper — benchmarked 6.0× realtime on
# an M3 Max vs 1.0× for the CPU large-v3 baseline, comparable TR quality; see
# .plan/phase-10-transcription-speed.md) or "faster-whisper" (CPU). The mlx
# path falls back to faster-whisper automatically when the package is missing
# (non-Apple hardware), so "mlx" is a safe default.
ASR_BACKEND = os.environ.get("KITCUT_ASR_BACKEND", "mlx")

# UI model sizes → mlx-community repos (mlx-whisper loads by HF repo, not size)
_MLX_REPOS = {
    "tiny": "mlx-community/whisper-tiny",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}

_model_cache: dict[tuple[str, str, str], object] = {}


def get_model(size: str, device: str = "cpu", compute_type: str = "int8"):
    """Load (and cache) a faster-whisper model. Downloads on first use."""
    from faster_whisper import WhisperModel

    key = (size, device, compute_type)
    model = _model_cache.get(key)
    if model is None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model = WhisperModel(
            size,
            device=device,
            compute_type=compute_type,
            download_root=str(MODEL_DIR),
        )
        _model_cache[key] = model
    return model


def _asr_faster_whisper(
    audio_path: Path,
    model_size: str,
    language: str | None,
    progress: Callable[[float, str], None] | None,
) -> tuple[list[Segment], str | None]:
    model = get_model(model_size)
    segments_gen, info = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=True,
        vad_filter=False,
    )
    total = info.duration or 0.0
    segments: list[Segment] = []
    for i, seg in enumerate(segments_gen):
        words = [
            Word(text=w.word, start=w.start, end=w.end)
            for w in (seg.words or [])
            if w.start is not None and w.end is not None
        ]
        segments.append(
            Segment(
                id=i,
                start=seg.start,
                end=seg.end,
                text=seg.text.strip(),
                words=words,
            )
        )
        if progress and total:
            progress(min(seg.end / total, 0.9), f"{seg.end:.0f}s / {total:.0f}s")
    return segments, info.language


def _asr_mlx(
    audio_path: Path,
    model_size: str,
    language: str | None,
    progress: Callable[[float, str], None] | None,
) -> tuple[list[Segment], str | None]:
    """Apple-GPU Whisper via mlx-whisper. No per-segment progress callback is
    available, so progress is coarse — the run is fast enough (~20× realtime on
    M-series) that this barely shows."""
    import mlx_whisper

    if progress:
        progress(0.1, "transcribing (Apple GPU)")
    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=_MLX_REPOS.get(model_size, _MLX_REPOS["large-v3-turbo"]),
        language=language,
        word_timestamps=True,
        # keep decoding window-local: conditioning on previous text makes Whisper
        # spiral into repetition loops on quiet/music spans (seen on the TR sample)
        condition_on_previous_text=False,
    )
    segments: list[Segment] = []
    for i, seg in enumerate(result["segments"]):
        words = [
            Word(text=w["word"], start=float(w["start"]), end=float(w["end"]))
            for w in seg.get("words", [])
            if w.get("start") is not None and w.get("end") is not None
        ]
        segments.append(
            Segment(
                id=i,
                start=float(seg["start"]),
                end=float(seg["end"]),
                text=str(seg["text"]).strip(),
                words=words,
            )
        )
    if progress:
        progress(0.9, "transcribed")
    return segments, result.get("language")


def transcribe(
    audio_path: Path,
    model_size: str = DEFAULT_MODEL,
    language: str | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Transcribe audio with word-level timestamps.

    `language` None → auto-detect (handles Turkish/English).
    Returns {"language": str, "segments": list[Segment]}.
    """
    if progress:
        progress(0.0, "loading model")

    backend = ASR_BACKEND
    if backend == "mlx":
        try:
            segments, detected = _asr_mlx(audio_path, model_size, language, progress)
        except ImportError:
            backend = "faster-whisper"  # mlx-whisper not installed → CPU path
    if backend != "mlx":
        segments, detected = _asr_faster_whisper(
            audio_path, model_size, language, progress
        )

    # Refine word timestamps with forced alignment (tight boundaries are what
    # make false-start detection work). Falls back to Whisper timing on failure.
    if progress:
        progress(0.95, "aligning words")
    aligned = False
    align_error: str | None = None
    try:
        from .align import align_segments

        refined, align_error = align_segments(audio_path, segments, detected or "en")
        if refined:
            segments = refined
            aligned = True
    except Exception as exc:
        align_error = f"alignment crashed: {exc!r}"

    return {
        "language": detected,
        "segments": segments,
        "aligned": aligned,
        "align_error": align_error,
    }
