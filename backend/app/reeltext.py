"""Shared building blocks of the language passes over a reel's transcript
(`autoclean`, `proofread`):

- the reel as one numbered word list (`build_transcript`),
- chunks of about MAX_CHUNK_WORDS words with read-only context (`make_chunks`),
- the model runner that sends chunks to Claude and validates the answers
  (`run_chunks`),
- telling which stored items are about words a run did not read, so they
  survive a failed part (`unread_words`, `about_unread`),
- sidecar files next to the reel JSON (`sidecar_path`, `write_json_atomic`),
- keeping stored word references valid when a pass changes words
  (`WordEdit`, `follow_edit`).

A word reference ("ref") is a `[segment_id, word_index]` pair inside one clip.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import llm, storage
from .models import Project, Word

PAUSE_S = 0.3  # gaps at least this long are shown to the model as pauses
MAX_CHUNK_WORDS = 2500  # numbered words per model request (split at clip boundaries)
CONTEXT_WORDS = 60  # read-only words shown from each neighbouring chunk
CHUNK_TIMEOUT_S = 600

ProgressFn = Callable[[float, str], None]

# One lock for every read-modify-write of clips and sidecars done by the
# language passes, so auto-clean and proofreading never interleave.
LOCK = threading.RLock()


class Cancelled(RuntimeError):
    pass


# ---- text helpers ---------------------------------------------------------------------

_TR_UPPER = str.maketrans({"I": "ı", "İ": "i"})
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")


def fold(text: str) -> str:
    """Lower case with Turkish casing (I→ı, İ→i), unless the text is plain
    ASCII (so the English "I" or roman "II" stay i/ii)."""
    return text.lower() if text.isascii() else text.translate(_TR_UPPER).lower()


def _lowers(ch: str) -> set[str]:
    """A letter lower-cased the English way and the Turkish way."""
    return {ch.lower(), ch.translate(_TR_UPPER).lower()}


def same_but_case(a: str, b: str) -> bool:
    """The same letters apart from case, compared letter by letter: equal,
    or equal after English or after Turkish lower-casing. So "I" pairs with
    both "ı" and "i" and "İ" with "i", but "ı" never pairs with "i" (that is
    a different letter). Lengths must match."""
    if len(a) != len(b):
        return False
    return all(x == y or _lowers(x) & _lowers(y) for x, y in zip(a, b))


def normalize(text: str) -> str:
    """Lower-case (see `fold`) and strip edge punctuation."""
    return _EDGE_PUNCT.sub("", fold(text.strip()))


def item_id(prefix: str, *parts: Any) -> str:
    raw = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=False)
    return f"{prefix}_" + hashlib.sha1(raw.encode()).hexdigest()[:12]


def as_int(v: Any) -> int | None:
    """An integer from a model answer (2 or 2.0; never True/"2")."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def one_line(v: Any, limit: int) -> str:
    return " ".join(str(v or "").split())[:limit]


# ---- transcript -----------------------------------------------------------------------


@dataclass
class WordRef:
    clip_pos: int  # position of the clip in the reel's running order
    clip_id: str
    seg_id: int
    word_idx: int
    text: str
    start: float
    end: float
    removed: bool
    gidx: int = -1  # global index among numbered words; -1 for the others
    hidden: bool = False

    @property
    def ref(self) -> list[int]:
        return [self.seg_id, self.word_idx]


@dataclass
class ClipWords:
    pos: int
    clip_id: str
    words: list[WordRef]  # transcript order, unnumbered words included

    @property
    def live(self) -> list[WordRef]:
        return [w for w in self.words if w.gidx >= 0]


@dataclass
class Transcript:
    clips: list[ClipWords]
    live: list[WordRef]  # live[gidx] is the word with that global index
    n_clips: int = 0  # clips in the reel (headers say "Clip k of n")


def clip_window(p: Project) -> tuple[float, float]:
    """Bounds for word ownership: a word belongs to the clip when its midpoint
    m satisfies lo <= m < hi. Split clips keep the full source transcript, so
    this is what tells the two halves' words apart (merge uses the same rule)."""
    lo = p.src_in if p.src_in > 0 else float("-inf")
    hi = p.src_out if p.src_out is not None else float("inf")
    return lo, hi


def owns(window: tuple[float, float], start: float, end: float) -> bool:
    mid = (start + end) / 2
    return window[0] <= mid < window[1]


def clip_word_refs(p: Project, pos: int) -> list[WordRef]:
    """The clip's words in transcript order (blank tokens skipped)."""
    window = clip_window(p)
    out: list[WordRef] = []
    for seg in p.segments:
        for i, w in enumerate(seg.words):
            if not w.text.strip():
                continue
            if owns(window, w.start, w.end):
                out.append(
                    WordRef(pos, p.id, seg.id, i, w.text, w.start, w.end, w.removed,
                            hidden=w.hidden)
                )
    return out


def build_transcript(
    clips: list[Project], numbered: Callable[[WordRef], bool] | None = None
) -> Transcript:
    """`clips` in running order. Words for which `numbered` is true (default:
    not removed) get consecutive global indices; the others keep gidx -1."""
    numbered = numbered or (lambda w: not w.removed)
    out: list[ClipWords] = []
    live: list[WordRef] = []
    for pos, p in enumerate(clips):
        words = clip_word_refs(p, pos)
        for w in words:
            if numbered(w):
                w.gidx = len(live)
                live.append(w)
        out.append(ClipWords(pos, p.id, words))
    return Transcript(out, live, len(clips))


def fmt_pause(gap: float) -> str:
    return f"(pause {gap:.1f}s)"


def plain_text(words: list[WordRef]) -> str:
    """Read-only rendering: the given words, inline pause markers, no indices."""
    parts: list[str] = []
    prev: WordRef | None = None
    for w in words:
        if prev is not None and w.start - prev.end >= PAUSE_S:
            parts.append(fmt_pause(w.start - prev.end))
        parts.append(w.text.strip())
        prev = w
    return " ".join(parts)


def join_words(words: list[WordRef]) -> str:
    return " ".join(w.text.strip() for w in words)


def load_clips(reel_id: str) -> list[Project]:
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise ValueError(f"reel {reel_id} not found")
    return [p for cid in reel.clip_ids if (p := storage.load_project(cid)) is not None]


# ---- chunking -------------------------------------------------------------------------


@dataclass
class Piece:
    clip_pos: int
    words: list[WordRef]  # unnumbered words included
    continued: bool = False  # a later piece of a clip too long for one chunk

    @property
    def live(self) -> list[WordRef]:
        return [w for w in self.words if w.gidx >= 0]


@dataclass
class Chunk:
    pieces: list[Piece]
    before: list[WordRef] = field(default_factory=list)  # read-only context
    after: list[WordRef] = field(default_factory=list)  # read-only context
    lo: int = 0  # editable global index range, inclusive
    hi: int = -1

    @property
    def n_live(self) -> int:
        return self.hi - self.lo + 1


def split_long(words: list[WordRef], max_words: int) -> list[list[WordRef]]:
    """Split one over-long clip into pieces of ≤ max_words numbered words,
    cutting at the longest gap within the last 30% of each piece."""
    if sum(1 for w in words if w.gidx >= 0) <= max_words:
        return [words]
    pieces: list[list[WordRef]] = []
    cur: list[WordRef] = []
    n = 0
    for w in words:
        cur.append(w)
        n += w.gidx >= 0
        if n >= max_words:
            first = max(1, int(len(cur) * 0.7))
            best_i, best_gap = len(cur), float("-inf")
            for i in range(first, len(cur)):
                gap = cur[i].start - cur[i - 1].end
                if gap > best_gap:
                    best_i, best_gap = i, gap
            pieces.append(cur[:best_i])
            cur = cur[best_i:]
            n = sum(1 for x in cur if x.gidx >= 0)
    if cur:
        pieces.append(cur)
    return [p for p in pieces if p]


def make_chunks(
    t: Transcript, max_words: int = MAX_CHUNK_WORDS, context_words: int = CONTEXT_WORDS
) -> list[Chunk]:
    """Group clips (in order) into chunks of ≤ max_words numbered words,
    splitting only at clip boundaries (a single over-long clip is split at a
    pause). Each chunk gets the end of the previous chunk and the start of the
    next one as read-only context."""
    pieces: list[Piece] = []
    for c in t.clips:
        if not c.live:
            continue
        for j, ws in enumerate(split_long(c.words, max_words)):
            if any(w.gidx >= 0 for w in ws):
                pieces.append(Piece(c.pos, ws, continued=j > 0))

    groups: list[list[Piece]] = []
    cur: list[Piece] = []
    n = 0
    for pc in pieces:
        k = len(pc.live)
        if cur and n + k > max_words:
            groups.append(cur)
            cur, n = [], 0
        cur.append(pc)
        n += k
    if cur:
        groups.append(cur)

    chunks: list[Chunk] = []
    for i, g in enumerate(groups):
        live = [w for pc in g for w in pc.live]
        before = groups[i - 1][-1].live[-context_words:] if i > 0 else []
        after = groups[i + 1][0].live[:context_words] if i + 1 < len(groups) else []
        chunks.append(Chunk(g, before, after, live[0].gidx, live[-1].gidx))
    return chunks


# ---- model runner -----------------------------------------------------------------------


def run_chunks(
    chunks: list[Chunk],
    *,
    request: Callable[[int, Chunk], tuple[str, str]],
    system: str,
    schema: dict,
    validate: Callable[[Any, Chunk], tuple[Any, list[str]]],
    progress: ProgressFn,
    cancelled: Callable[[], bool],
    name: str,
    timeout_s: float = CHUNK_TIMEOUT_S,
) -> tuple[dict[int, Any], dict]:
    """Send chunks to Claude (≤ llm.MAX_CONCURRENT at once).

    `request(i, chunk)` gives (prompt, input_text); `validate(data, chunk)`
    turns the structured answer into (payload, notes on rejected items).
    Returns {chunk index: payload} for the chunks that succeeded, and a report
    (tokens, cost, failures). An unavailable CLI stops the remaining chunks."""
    info: dict[str, Any] = {
        "used": False,
        "error": None,
        "chunks": len(chunks),
        "chunks_ok": 0,
        "chunks_failed": 0,
        "errors": [],
        "rejected_items": [],
        "usage": {"input_tokens": 0, "output_tokens": 0,
                  "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        "cost_usd_estimate": 0.0,
        "duration_s": 0.0,
        "models": [],
        "model_fallback": False,
    }
    stop = threading.Event()

    def halted() -> bool:
        return stop.is_set() or cancelled()

    def one(i: int, ch: Chunk) -> tuple[llm.LLMResult, Any, list[str]]:
        if halted():
            raise llm.LLMCancelled("skipped")
        prompt, input_text = request(i, ch)
        res = llm.run_json(
            prompt,
            schema,
            system=system,
            input_text=input_text,
            timeout_s=timeout_s,
            is_cancelled=halted,
        )
        payload, bad = validate(res.data, ch)
        return res, payload, bad

    payloads: dict[int, Any] = {}
    models: set[str] = set()
    done = 0
    progress(0.1, f"asking Claude (0/{len(chunks)} parts)")
    with ThreadPoolExecutor(max_workers=llm.MAX_CONCURRENT) as pool:
        futs = {pool.submit(one, i, ch): i for i, ch in enumerate(chunks)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                res, payload, bad = fut.result()
            except llm.LLMCancelled:
                pass
            except llm.LLMUnavailable as exc:
                stop.set()
                info["error"] = str(exc)
            except llm.LLMFailed as exc:
                info["chunks_failed"] += 1
                info["errors"].append(f"part {i + 1}: {exc}")
            except Exception as exc:  # noqa: BLE001 - one bad part must not sink the rest
                info["chunks_failed"] += 1
                info["errors"].append(f"part {i + 1}: {exc}")
            else:
                payloads[i] = payload
                info["rejected_items"].extend(f"part {i + 1}: {b}" for b in bad)
                for k in info["usage"]:
                    v = res.usage.get(k)
                    if isinstance(v, (int, float)):
                        info["usage"][k] += v
                if res.cost_usd is not None:
                    info["cost_usd_estimate"] += res.cost_usd
                info["duration_s"] += res.duration_s
                models.update(res.models)
                info["model_fallback"] |= res.model_fallback
            done += 1
            progress(0.1 + 0.85 * done / len(chunks), f"asking Claude ({done}/{len(chunks)} parts)")
    if cancelled():
        raise Cancelled(f"{name} cancelled")
    info["chunks_ok"] = len(payloads)
    info["used"] = bool(payloads)
    info["models"] = sorted(models)
    info["cost_usd_estimate"] = round(info["cost_usd_estimate"], 4)
    info["duration_s"] = round(info["duration_s"], 1)
    if not payloads and info["error"] is None and info["errors"]:
        info["error"] = info["errors"][0]
    return payloads, info


# ---- words a run did not read --------------------------------------------------------------

WordKey = tuple[str, int, int]  # (clip_id, seg_id, word_idx)


def word_keys(t: Transcript) -> set[WordKey]:
    """The numbered words of `t`."""
    return {(w.clip_id, w.seg_id, w.word_idx) for w in t.live}


def unread_words(t: Transcript, chunks: list[Chunk], ok: set[int]) -> set[WordKey]:
    """The numbered words of `t` in the chunks without a valid answer."""
    return {
        (w.clip_id, w.seg_id, w.word_idx)
        for i, ch in enumerate(chunks) if i not in ok
        for w in t.live[ch.lo : ch.hi + 1]
    }


def about_unread(
    item: dict, unread: set[WordKey], changed: set[str], numbered: set[WordKey]
) -> bool:
    """True when a stored item is about words this run did not read (one of
    its words is in `unread`, or its clip changed while the run was reading)
    and all its words are still numbered (`numbered`: the transcript as it is
    now). What it says still stands: nothing new was said about those words."""
    cid = item.get("clip_id")
    refs = [(cid, int(s), int(i)) for s, i in item.get("words") or []]
    if not refs or not all(r in numbered for r in refs):
        return False
    return cid in changed or any(r in unread for r in refs)


def unique_ids(items: list[dict], reserved: set[str], new_id: Callable[[dict], str]) -> None:
    """Give each item whose id is in `reserved` (or taken by an earlier item)
    a new one from `new_id`, in place."""
    taken = set(reserved)
    for it in items:
        while it["id"] in taken:
            it["id"] = new_id(it)
        taken.add(it["id"])


# ---- sidecars ---------------------------------------------------------------------------


def sidecar_path(reel_id: str, kind: str) -> Path:
    """`media/reels/<reel_id>.<kind>.json`. Sidecars have no top-level "id" or
    "name" key, so `storage.list_reels` never parses one as a reel, and
    `storage.delete_reel` removes them with the reel (`<reel_id>.*`)."""
    return storage.reel_json_path(reel_id).with_name(f"{reel_id}.{kind}.json")


def read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - unreadable file = no data
        return None


def write_json_atomic(path: Path, data: Any) -> None:
    """Write to a temporary file next to `path`, then rename over it, so a
    reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


# ---- following word edits -----------------------------------------------------------------


@dataclass
class WordEdit:
    """`seg.words[at : at + old_n]` of one clip were replaced by words with
    `new_texts` (spanning `start`..`end` seconds). old_n == len(new_texts)
    means the same words got new texts."""

    clip_id: str
    seg_id: int
    at: int
    old_n: int
    new_texts: list[str]
    start: float
    end: float

    @property
    def delta(self) -> int:
        return len(self.new_texts) - self.old_n

    def covers(self, ref: list[int] | tuple[int, int]) -> bool:
        return ref[0] == self.seg_id and self.at <= ref[1] < self.at + self.old_n


def covers_part(items: list[dict], edit: WordEdit, keys: tuple[str, ...]) -> bool:
    """True when an item refers to some but not all of the edited words."""
    for it in items:
        if it.get("clip_id") != edit.clip_id:
            continue
        for key in keys:
            n = sum(1 for ref in it.get(key) or [] if edit.covers(ref))
            if 0 < n < edit.old_n:
                return True
    return False


def follow_edit(
    items: list[dict],
    edit: WordEdit,
    *,
    keys: tuple[str, ...] = ("words",),
    texts: str = "follow",
) -> list[dict]:
    """Keep the refs stored in `items` (lists of [seg_id, word_idx] under
    `keys`; "words" may come with parallel "word_texts") pointing at the same
    words after `edit`. Returns the items that changed.

    - Refs after the edited words in the same segment move by `edit.delta`.
    - Same number of words: each edited ref keeps pointing at its word.
    - Different number: an item that referred to any edited word now refers
      to all the new words, and its time span ("start"/"end") covers them.
    - texts="follow": word_texts of edited refs take the new texts (the item
      still means these words, whatever they are spelled now).
      texts="keep": word_texts stay as they were (None for added words), so
      an exact-text check finds the item stale: right for a correction that
      was computed from the old text."""
    changed: list[dict] = []
    same_count = edit.delta == 0
    follow = texts == "follow"
    for it in items:
        if it.get("clip_id") != edit.clip_id:
            continue
        touched = False
        widened = False
        for key in keys:
            refs = it.get(key)
            if not refs:
                continue
            old_texts = it.get("word_texts") if key == "words" else None
            if old_texts is not None and len(old_texts) != len(refs):
                old_texts = None  # malformed: leave the texts alone
            new_refs: list[list[int]] = []
            new_texts: list[str | None] = []
            inserted = False
            for k, ref in enumerate(refs):
                s, i = int(ref[0]), int(ref[1])
                txt = old_texts[k] if old_texts is not None else None
                if edit.covers((s, i)):
                    if same_count:
                        new_refs.append([s, i])
                        new_texts.append(edit.new_texts[i - edit.at] if follow else txt)
                    elif not inserted:
                        inserted = widened = True
                        for j, nt in enumerate(edit.new_texts):
                            new_refs.append([s, edit.at + j])
                            new_texts.append(nt if follow else None)
                    continue
                if s == edit.seg_id and i >= edit.at + edit.old_n:
                    i += edit.delta
                new_refs.append([s, i])
                new_texts.append(txt)
            if new_refs != [[int(r[0]), int(r[1])] for r in refs]:
                it[key] = new_refs
                touched = True
            if old_texts is not None and new_texts != list(old_texts):
                it["word_texts"] = new_texts
                touched = True
        if widened and "start" in it and "end" in it:
            it["start"] = round(min(float(it["start"]), edit.start), 3)
            it["end"] = round(max(float(it["end"]), edit.end), 3)
        if touched:
            changed.append(it)
    return changed


def clip_shape(p: Project) -> list[tuple[int, int]]:
    """(segment id, word count) per segment. It changes when words are split
    or joined (stored refs shift), not when a word is retyped."""
    return [(seg.id, len(seg.words)) for seg in p.segments]


def resolve_refs(project: Project, refs: list[list[int]]) -> list[Word] | None:
    """The words at `refs`, or None when any of them no longer exists."""
    segs = {seg.id: seg for seg in project.segments}
    out: list[Word] = []
    for seg_id, wi in refs:
        seg = segs.get(seg_id)
        if seg is None or not (0 <= wi < len(seg.words)):
            return None
        out.append(seg.words[wi])
    return out
