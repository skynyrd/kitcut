"""Translation of subtitle cues with Claude (through `llm.run_json`).

One translated text per cue, same count and order, so the translated track
reuses the source cues' times. The model sees the cues numbered, in chunks,
with read-only context before and after (and read-only cues inside a chunk
that are already translated), so the subtitles read as one talk rather than
isolated lines. Each numbered cue carries its own character budget: what fits
on screen (`max_lines` x `max_chars`) and what can be read in the time the cue
has at `max_cps`.

The answer is validated strictly: every requested number exactly once, no
empty text, nothing unknown. Translations that do not fit, and cues the answer
missed, are asked for once more (one request per chunk, "shorter" for the
misfits). What still does not fit is kept, wrapped as well as possible and
flagged; what is still missing stays untranslated and is flagged.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Sequence

from . import glossary as glossary_file
from . import llm
from .subtitles import CueRules, fits, wrap

log = logging.getLogger("kitcut.subtitles")

MAX_CHUNK_CUES = 60  # numbered cues per request
CONTEXT_CUES = 4  # read-only cues shown before and after a chunk
CHUNK_TIMEOUT_S = 600

LANG_NAMES = {
    "tr": "Turkish",
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
    "ar": "Arabic",
    "az": "Azerbaijani",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
}

ProgressFn = Callable[[float, str], None]


def lang_name(code: str) -> str:
    return LANG_NAMES.get(code, code)


# ---- glossary -------------------------------------------------------------------------


@dataclass
class GlossaryTerm:
    term: str
    aliases: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return {"term": self.term, "aliases": list(self.aliases), "note": self.note}


def glossary_path() -> Path:
    return glossary_file.path()


def load_glossary(path: Path | None = None) -> list[GlossaryTerm]:
    """The user's glossary (the file `glossary.py` owns: `media/glossary.json`,
    `{"terms": [{"term", "aliases", "note"}]}`), read leniently: a missing or
    unreadable file is no glossary, items without a usable term are skipped,
    a bare string is a term, odd aliases and notes are ignored."""
    path = path or glossary_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except Exception as exc:  # noqa: BLE001 - another module owns this file
        log.warning("glossary %s unreadable (%s); translating without it", path, exc)
        return []
    items = data.get("terms") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    out: list[GlossaryTerm] = []
    for it in items:
        if isinstance(it, str):
            it = {"term": it}
        if not isinstance(it, dict):
            continue
        term = it.get("term")
        if not isinstance(term, str) or not term.strip():
            continue
        aliases = it.get("aliases")
        aliases = [a.strip() for a in aliases if isinstance(a, str) and a.strip()] if isinstance(aliases, list) else []
        note = it.get("note") if isinstance(it.get("note"), str) else ""
        out.append(GlossaryTerm(" ".join(term.split()), aliases, " ".join(note.split())))
    return out


def relevant_terms(glossary: Sequence[GlossaryTerm], text: str) -> list[GlossaryTerm]:
    """Glossary entries whose term or an alias occurs in `text` as whole
    words. Compared as proofreading compares them (`glossary.key`): case does
    not matter, I/İ/ı/i are one letter, punctuation counts as a space (so a
    suffix after an apostrophe does not hide a term: "Final Cut Pro'da")."""
    if not glossary or not text:
        return []
    hay = f" {glossary_file.key(text)} "
    out = []
    for g in glossary:
        for cand in [g.term, *g.aliases]:
            c = glossary_file.key(cand)
            if c and f" {c} " in hay:
                out.append(g)
                break
    return out


# ---- prompt -------------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a professional subtitle translator. You translate the subtitles of a talking-head YouTube video from {src} into {tgt}. The speaker talks to the camera in a relaxed, personal tone.

INPUT
- Every cue to translate is numbered, for example: [7] (max 52) text. Translate every numbered cue.
- "max N" is the longest the translation of that cue may be, in characters including spaces. It comes from the space on screen (at most {lines} lines of {chars} characters) and from the time the cue is shown (viewers read about {cps} characters per second). Stay within it: shorten by leaving out filler and repetition, never by dropping content that matters.
- Lines marked "read-only" and the READ-ONLY CONTEXT are only there to help you understand. Do not translate them and do not repeat their content.
- The source text comes from speech recognition and may contain small errors. Translate what the speaker meant.

HOW TO TRANSLATE
- Write natural, idiomatic {tgt} subtitles, as a professional subtitler would: translate the meaning, not word for word, and keep the speaker's tone.
- The cues are consecutive parts of one talk, and a sentence often runs over several cues. Translate so that the cues read naturally one after another in {tgt}. When {tgt} needs another word order, you may move words to the neighbouring cue of the same sentence, but every cue must get its own text and together they must say everything the source says.
- Keep names, brands, product and model names, numbers, units and technical terms. Numbers the source writes with digits stay digits.
- Terms in the GLOSSARY have fixed spellings: write them exactly as given.

OUTPUT
Return "translations": one item {{"n": number, "text": translation}} for every numbered cue, each number exactly once. The text is plain, on one line: no line breaks, no quotation marks around it, no notes."""

TASK_PROMPT = "Translate the {k} numbered cues below from {src} into {tgt}."

RETRY_PROMPT = """\
Some translations were too long for their cue or were missing. Translate each numbered cue below again from {src} into {tgt}. A cue marked "too long" shows your earlier translation and its length: write a shorter version that keeps the meaning and stays within the cue's max. Return "translations" for exactly these numbers."""

SCHEMA: dict = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "minimum": 1},
                    "text": {"type": "string"},
                },
                "required": ["n", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["translations"],
    "additionalProperties": False,
}


# ---- cues to translate ------------------------------------------------------------------------


@dataclass
class SourceCue:
    """What translation needs to know about one cue."""

    text: str
    budget: int  # most characters the translation may have
    lang: str = ""  # the language spoken in this cue ("" = the source language)


def _get(c: Any, key: str, default: Any = None) -> Any:
    if isinstance(c, dict):
        return c.get(key, default)
    return getattr(c, key, default)


def char_budget(cue: Any, rules: CueRules) -> int:
    """Characters a translation of `cue` may use: what fits on screen and can
    be read at `max_cps` in the time the cue may stay (up to its slot end).
    A cue whose spoken text is already faster than that is not asked to be
    read faster than the original: its own length is the budget then."""
    if isinstance(cue, SourceCue):
        return cue.budget
    capacity = rules.max_lines * rules.max_chars + rules.max_lines - 1
    start = float(_get(cue, "start", 0.0) or 0.0)
    slot = _get(cue, "slot_end", None)
    end = float(slot if slot is not None else _get(cue, "end", start))
    shown = min(max(end - start, 0.0), rules.max_duration)
    by_time = int(math.floor(shown * rules.max_cps))
    text = _get(cue, "text", "") or ""
    return max(1, min(capacity, max(by_time, len(text))))


def as_source(cues: Sequence[Any], rules: CueRules, source_lang: str) -> list[SourceCue]:
    out = []
    for c in cues:
        if isinstance(c, SourceCue):
            out.append(c)
            continue
        text = " ".join(str(_get(c, "text", "") or "").split())
        out.append(SourceCue(text, char_budget(c, rules), _get(c, "lang", "") or source_lang))
    return out


@dataclass
class Chunk:
    numbered: list[int]  # cue indices to translate, in order
    lo: int  # first cue index shown inside the chunk
    hi: int  # last cue index shown inside the chunk


def make_chunks(
    todo: Sequence[int], max_cues: int = MAX_CHUNK_CUES, context: int = CONTEXT_CUES
) -> list[Chunk]:
    """Group the cue indices to translate (sorted) into chunks of at most
    `max_cues`. Indices close together share a chunk (the cues between them
    are shown read-only); farther apart they start a new one."""
    chunks: list[Chunk] = []
    cur: list[int] = []
    for i in todo:
        if cur and (len(cur) >= max_cues or i - cur[-1] > 2 * context + 1):
            chunks.append(Chunk(cur, cur[0], cur[-1]))
            cur = []
        cur.append(i)
    if cur:
        chunks.append(Chunk(cur, cur[0], cur[-1]))
    return chunks


def _quote(text: str) -> str:
    return '"' + text.replace('"', "'") + '"'


def render_chunk(
    chunk: Chunk,
    src: Sequence[SourceCue],
    known: dict[int, str],
    glossary: Sequence[GlossaryTerm],
    *,
    context: int = CONTEXT_CUES,
    retry: dict[int, str] | None = None,
) -> tuple[str, dict[int, int]]:
    """The chunk as the model sees it, and the map number -> cue index.
    `retry` (index -> earlier translation) marks misfits in a retry round."""
    numbers: dict[int, int] = {}
    want = set(chunk.numbered)
    out: list[str] = []

    def readonly(i: int) -> str:
        line = src[i].text
        if i in known:
            line += f"  → {_quote(known[i])}"
        return line

    before = [i for i in range(max(0, chunk.lo - context), chunk.lo)]
    if before:
        out.append("READ-ONLY CONTEXT (the subtitles just before; do not translate):")
        out.extend(readonly(i) for i in before)
        out.append("")
    out.append("CUES:")
    for i in range(chunk.lo, chunk.hi + 1):
        if i in want:
            n = len(numbers) + 1
            numbers[n] = i
            mark = ""
            if retry is not None and i in retry:
                mark = f" too long (yours had {len(retry[i])} characters: {_quote(retry[i])})"
            out.append(f"[{n}] (max {src[i].budget}){mark} {src[i].text}")
        else:
            out.append(f"(read-only) {readonly(i)}")
    after = [i for i in range(chunk.hi + 1, min(len(src), chunk.hi + 1 + context))]
    if after:
        out.append("")
        out.append("READ-ONLY CONTEXT (the subtitles just after; do not translate):")
        out.extend(readonly(i) for i in after)
    shown = " ".join(src[i].text for i in range(max(0, chunk.lo - context), min(len(src), chunk.hi + 1 + context)))
    terms = relevant_terms(glossary, shown)
    if terms:
        out.append("")
        out.append("GLOSSARY (fixed spellings):")
        for g in terms:
            line = f"- {g.term}"
            if g.aliases:
                line += f" (speech recognition may write it as: {', '.join(g.aliases)})"
            if g.note:
                line += f" — {g.note}"
            out.append(line)
    return "\n".join(out).rstrip() + "\n", numbers


# ---- validation ----------------------------------------------------------------------------------


def validate_translations(data: Any, numbers: Sequence[int]) -> tuple[dict[int, str], list[str]]:
    """Strict check of the model's answer: an item per requested number,
    exactly once, with non-empty text. Returns the accepted texts (number ->
    text, whitespace collapsed) and a note per problem. A number answered
    twice is rejected altogether, as are unknown numbers."""
    if not isinstance(data, dict) or not isinstance(data.get("translations"), list):
        return {}, ["answer had no 'translations' list"]
    want = set(numbers)
    seen: dict[int, str] = {}
    twice: set[int] = set()
    bad: list[str] = []
    for item in data["translations"]:
        if not isinstance(item, dict):
            bad.append("non-object item")
            continue
        n = item.get("n")
        if isinstance(n, float) and n.is_integer():
            n = int(n)
        if isinstance(n, bool) or not isinstance(n, int):
            bad.append(f"bad cue number {n!r}")
            continue
        if n not in want:
            bad.append(f"unknown cue number {n}")
            continue
        text = item.get("text")
        text = " ".join(text.split()) if isinstance(text, str) else ""
        text = text.strip("\"“”")
        if not text:
            bad.append(f"empty text for cue {n}")
            twice.add(n)  # never accept another item for it either
            continue
        if n in seen:
            twice.add(n)
            continue
        seen[n] = text
    for n in sorted(twice & set(seen)):
        bad.append(f"cue {n} answered more than once")
    for n in twice:
        seen.pop(n, None)
    for n in sorted(want - set(seen) - twice):
        bad.append(f"cue {n} missing")
    return seen, bad


def misfit(text: str, budget: int, rules: CueRules, lang: str) -> str | None:
    """Why a translation does not fit its cue, or None: "too_long" when it
    cannot be wrapped into the cue's lines, "fast" when it is longer than the
    cue's character budget (reading speed)."""
    if not fits(wrap(text, rules, lang), rules):
        return "too_long"
    if len(text) > budget:
        return "fast"
    return None


# ---- translation ------------------------------------------------------------------------------------


class Cancelled(RuntimeError):
    """Translation was cancelled; `partial` holds what was translated."""

    def __init__(self, message: str, partial: "TranslationResult | None" = None):
        super().__init__(message)
        self.partial = partial


@dataclass
class TranslationResult:
    texts: list[str | None]  # one per cue; None = not translated
    flags: list[list[str]]  # per cue: "too_long", "fast", "untranslated"
    info: dict = field(default_factory=dict)  # model usage and problems


def _new_info(n_chunks: int) -> dict:
    return {
        "used": False,
        "error": None,
        "chunks": n_chunks,
        "chunks_ok": 0,
        "chunks_failed": 0,
        "calls": 0,
        "retried": 0,
        "errors": [],
        "rejected_items": [],
        "usage": {"input_tokens": 0, "output_tokens": 0,
                  "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        "cost_usd_estimate": 0.0,
        "duration_s": 0.0,
        "models": [],
        "model_fallback": False,
    }


def translate_cues(
    cues: Sequence[Any],
    source_lang: str,
    target_lang: str,
    *,
    glossary: Sequence[GlossaryTerm] | None = None,
    known: dict[int, str] | None = None,
    rules: CueRules | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    progress: ProgressFn | None = None,
    max_chunk_cues: int = MAX_CHUNK_CUES,
    only: Collection[int] | None = None,
) -> TranslationResult:
    """Translate every cue that is not in `known` (index -> translation already
    available, shown to the model as read-only context) and not already in
    the target language (copied as is). With `only`, just those cue indices
    are translated; other cues without a translation are shown as read-only
    context and stay None (not flagged). `cues` are `subtitles.Cue`s, cue
    dicts or `SourceCue`s. Raises `llm.LLMUnavailable` when Claude cannot be
    used at all (nothing was translated) and `Cancelled` (with the partial
    result)."""
    rules = rules or CueRules()
    known = dict(known or {})
    glossary = list(glossary or [])
    progress = progress or (lambda v, m="": None)
    cancelled = is_cancelled or (lambda: False)
    src = as_source(cues, rules, source_lang)
    n = len(src)
    texts: list[str | None] = [None] * n
    flags: list[list[str]] = [[] for _ in range(n)]
    for i, t in known.items():
        if 0 <= i < n:
            texts[i] = t
    wanted = set(only) if only is not None else None
    todo = []
    for i, c in enumerate(src):
        if texts[i] is not None:
            continue
        if (c.lang or source_lang) == target_lang:
            texts[i] = c.text  # already spoken in the target language
            known[i] = c.text
        elif c.text and (wanted is None or i in wanted):
            todo.append(i)
    chunks = make_chunks(todo, max_cues=max_chunk_cues)
    info = _new_info(len(chunks))
    info["requested"] = len(todo)
    if not chunks:
        return TranslationResult(texts, flags, info)
    system = SYSTEM_PROMPT.format(
        src=lang_name(source_lang), tgt=lang_name(target_lang),
        lines=rules.max_lines, chars=rules.max_chars, cps=round(rules.max_cps),
    )
    stop = threading.Event()
    lock = threading.Lock()
    models: set[str] = set()

    def halted() -> bool:
        return stop.is_set() or cancelled()

    def call(prompt: str, body: str) -> Any:
        res = llm.run_json(prompt, SCHEMA, system=system, input_text=body,
                           timeout_s=CHUNK_TIMEOUT_S, is_cancelled=halted)
        with lock:
            info["calls"] += 1
            for k in info["usage"]:
                v = res.usage.get(k)
                if isinstance(v, (int, float)):
                    info["usage"][k] += v
            if res.cost_usd is not None:
                info["cost_usd_estimate"] += res.cost_usd
            info["duration_s"] += res.duration_s
            models.update(res.models)
            info["model_fallback"] |= res.model_fallback
        return res.data

    def ask(prompt: str, body: str, numbers: dict[int, int], label: str, errs: list[str]) -> dict[int, str]:
        """One request; the accepted texts by cue index (problems go to errs)."""
        try:
            data = call(prompt, body)
        except llm.LLMCancelled:
            raise
        except llm.LLMFailed as exc:
            errs.append(f"{label}: {exc}")
            return {}
        accepted, bad = validate_translations(data, list(numbers))
        with lock:
            info["rejected_items"].extend(f"{label}: {b}" for b in bad)
        if not accepted:
            errs.append(f"{label}: no usable translation in the answer ({'; '.join(bad[:3]) or 'empty'})")
        return {numbers[num]: text for num, text in accepted.items()}

    def one(ci: int, chunk: Chunk) -> dict[int, tuple[str, str | None]]:
        """index -> (text, misfit reason) for the cues of this chunk."""
        if halted():
            raise llm.LLMCancelled("skipped")
        tgt, srcn = lang_name(target_lang), lang_name(source_lang)
        errs: list[str] = []
        body, numbers = render_chunk(chunk, src, known, glossary)
        first = ask(TASK_PROMPT.format(k=len(numbers), src=srcn, tgt=tgt), body, numbers, f"part {ci + 1}", errs)
        got = {i: (t, misfit(t, src[i].budget, rules, target_lang)) for i, t in first.items()}
        again = [i for i in chunk.numbered if i not in got or got[i][1] is not None]
        if again and not halted():
            with lock:
                info["retried"] += len(again)
            earlier = {i: got[i][0] for i in again if i in got}
            fine = {i: t for i, (t, reason) in got.items() if reason is None}
            body2, numbers2 = render_chunk(
                Chunk(again, chunk.lo, chunk.hi), src, {**known, **fine}, glossary, retry=earlier
            )
            second = ask(RETRY_PROMPT.format(src=srcn, tgt=tgt), body2, numbers2, f"part {ci + 1} (retry)", errs)
            for i, text in second.items():
                reason = misfit(text, src[i].budget, rules, target_lang)
                old = got.get(i)
                # keep the new one when it fits, or at least is shorter
                if old is None or reason is None or len(text) < len(old[0]):
                    got[i] = (text, reason)
        with lock:
            info["errors"].extend(errs)
        if not got:
            raise llm.LLMFailed(errs[-1])
        return got

    done = 0
    unavailable: llm.LLMUnavailable | None = None
    progress(0.0, f"translating into {lang_name(target_lang)} (0/{len(chunks)} parts)")
    with ThreadPoolExecutor(max_workers=llm.MAX_CONCURRENT) as pool:
        futs = {pool.submit(one, ci, ch): ci for ci, ch in enumerate(chunks)}
        for fut in as_completed(futs):
            ci = futs[fut]
            try:
                got = fut.result()
            except llm.LLMCancelled:
                pass
            except llm.LLMUnavailable as exc:
                stop.set()
                unavailable = exc
                info["error"] = str(exc)
            except Exception as exc:  # noqa: BLE001 - one bad part must not sink the rest
                info["chunks_failed"] += 1
                if not isinstance(exc, llm.LLMFailed):  # LLMFailed is in the errors already
                    info["errors"].append(f"part {ci + 1}: {exc}")
            else:
                info["chunks_ok"] += 1
                for i, (text, reason) in got.items():
                    texts[i] = text
                    if reason:
                        flags[i].append(reason)
            done += 1
            progress(done / len(chunks), f"translating into {lang_name(target_lang)} ({done}/{len(chunks)} parts)")
    for i in todo:
        if texts[i] is None:
            flags[i].append("untranslated")
    info["used"] = info["chunks_ok"] > 0
    info["models"] = sorted(models)
    info["cost_usd_estimate"] = round(info["cost_usd_estimate"], 4)
    info["duration_s"] = round(info["duration_s"], 1)
    info["translated"] = sum(1 for i in todo if texts[i] is not None)
    if info["error"] is None and not info["used"] and info["errors"]:
        info["error"] = info["errors"][0]
    result = TranslationResult(texts, flags, info)
    if cancelled():
        raise Cancelled("translation cancelled", result)
    if unavailable is not None and not info["used"]:
        raise unavailable
    return result
