"""Shared stand-ins for the folder-ingest and pipeline tests: storage in a
temp dir, and fake media tools so no test needs real footage, a speech
model, or the `claude` CLI."""

from __future__ import annotations

import struct
import threading
import time
import wave
from pathlib import Path

from app import ffmpeg_utils, llm, storage
from app import main as main_mod
from app.models import Segment, Word


def isolate_storage(monkeypatch, tmp_path: Path) -> Path:
    media = tmp_path / "media"
    monkeypatch.setattr(storage, "MEDIA_DIR", media)
    monkeypatch.setattr(storage, "REELS_DIR", media / "reels")
    monkeypatch.setattr(storage, "LIBRARY_DIR", media / "library")
    monkeypatch.setattr(storage, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setenv("KITCUT_LLM", "off")  # never reach the real `claude`
    monkeypatch.setattr(llm, "_status_cache", None)
    return media


def write_wav(path: Path, seconds: float = 1.0, *, sound: bool = False) -> Path:
    """A 16 kHz mono WAV: digital silence, or with `sound` a faint hiss a few
    steps above it (the quietest a clip with sound gets: only a clip without
    any sound is all zeros, see `sources.no_sound`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(16000 * seconds)
    hiss = struct.pack("<6h", 3, -2, 1, -3, 2, -1)
    data = (hiss * (n // 6 + 1))[: 2 * n] if sound else b"\x00\x00" * n
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(data)
    return path


class Tracker:
    """Counts how many calls of one kind run at the same time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.calls: list[str] = []
        self.spans: list[tuple[str, float, float]] = []

    def enter(self, key: str) -> float:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append(key)
        return time.monotonic()

    def leave(self, key: str, t0: float) -> None:
        with self.lock:
            self.active -= 1
            self.spans.append((key, t0, time.monotonic()))


def fake_media(monkeypatch, *, audio_s: float = 0.05, probe=None):
    """Replace ffprobe/ffmpeg/VAD with quick fakes. Returns the audio tracker."""
    audio = Tracker()

    def extract_audio(src, dst, sample_rate=16000):
        t0 = audio.enter(Path(dst).parent.name)
        try:
            time.sleep(audio_s)
            write_wav(Path(dst), sound=True)
        finally:
            audio.leave(Path(dst).parent.name, t0)
        return dst

    meta = {"duration": 10.0, "width": 1280, "height": 720, "fps": 30.0,
            "has_audio": True, "audio_rate": 48000, "creation_time": None}
    monkeypatch.setattr(ffmpeg_utils, "probe", probe or (lambda src: dict(meta)))
    monkeypatch.setattr(ffmpeg_utils, "extract_audio", extract_audio)
    monkeypatch.setattr(ffmpeg_utils, "start_timecode", lambda src: "00:00:00:00")
    monkeypatch.setattr(ffmpeg_utils, "video_frame_count", lambda src: 300)
    monkeypatch.setattr(main_mod.vad, "detect_speech", lambda audio, threshold=0.5: [(1.0, 4.0), (5.0, 9.0)])
    return audio


def segments(text: str = "merhaba bu bir deneme") -> list[Segment]:
    words = [Word(text=" " + w, start=1.0 + i * 0.5, end=1.4 + i * 0.5) for i, w in enumerate(text.split())]
    return [Segment(id=0, start=words[0].start, end=words[-1].end, text=text, words=words)]


class FakeASR:
    """Stands in for `transcribe.transcribe` (patched as `main.transcribe`)."""

    def __init__(self, seconds: float = 0.05, fail: set[str] | None = None):
        self.seconds = seconds
        self.fail = fail or set()
        self.tracker = Tracker()
        self.prompts: list[str | None] = []
        self.languages: list[str | None] = []
        self.models: list[str] = []
        self.gates: dict[str, threading.Event] = {}  # clip id → wait for this
        self.started: dict[str, threading.Event] = {}

    def __call__(self, audio_path, model_size="small", language=None, progress=None, initial_prompt=None):
        clip = Path(audio_path).parent.name
        self.started.setdefault(clip, threading.Event()).set()
        t0 = self.tracker.enter(clip)
        try:
            self.prompts.append(initial_prompt)
            self.languages.append(language)
            self.models.append(model_size)
            if progress:
                progress(0.5, "half way")
            gate = self.gates.get(clip)
            if gate is not None:
                gate.wait(10)
            time.sleep(self.seconds)
            if clip in self.fail:
                raise RuntimeError(f"recogniser exploded on {clip}")
            return {"language": language or "tr", "segments": segments(), "aligned": False}
        finally:
            self.tracker.leave(clip, t0)
