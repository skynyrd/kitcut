"""Proofreading of a reel's transcript: fix what the speech recogniser got
wrong (punctuation, casing, spelling, word boundaries, names and terms,
plainly misheard words), never what the speaker said. Subtitles show what
was said, and the cut planner reads the punctuation to size pauses.

Pipeline (`analyze_reel`):
  1. The kept words of every clip (neither removed nor hidden) are numbered in
     running order; removed and hidden words are shown to the model only as
     context ("(removed: ...)") and are never corrected.
  2. Chunks of about MAX_CHUNK_WORDS words, with read-only context from the
     neighbouring chunks and the user's glossary, go to Claude.
  3. The answer is validated strictly (`validate_answer`): ranges inside the
     chunk, the kind consistent with the actual change, no deleted words, no
     changed numbers, no overlapping corrections, a split or join only
     between adjacent words of one segment.
  4. Stored as `media/reels/<reel_id>.proofread.json`: corrections, spots the
     model could not make sense of ("unclear", for the user to listen to) and
     names worth adding to the glossary. Nothing in the clips changes yet.
     Words this run did not read (a failed part; every word when Claude was
     not used; the other clips when only some are read, `clip_ids`) keep
     what the previous result said about them.

A result names the clips it has read completely, with the time the reading
started (`read_clips`). The processing pipeline reads only the clips that
are new since then, or that were transcribed again: a second run does not ask
Claude about words it has read, and leaves alone what the user decided about
them. A correction the user undid is marked `reverted`; found again on the
same words, it stays marked, and automatic mode never applies it again (as a
rejection carries over).

`apply_corrections` changes word texts. When the number of words changes (a
split or a join), the words of the range are rebuilt inside the same time
span (`spread_times`). Every applied correction records what it replaced, so
`revert_corrections` restores the exact previous words. Stored refs of the
other corrections, of the unclear spots and of the reel's auto-clean
suggestions are kept on the same words (`reeltext.follow_edit`); undoing a
split or join also gives the other corrections back exactly what they said
about its words before (`_under`), so a stack of corrections unwinds.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, Callable, Collection

from . import autoclean, glossary, reeltext, storage
from .models import Project, Word
from .reeltext import (
    LOCK,
    MAX_CHUNK_WORDS,
    PAUSE_S,
    Chunk,
    ProgressFn,
    Transcript,
    WordEdit,
    WordRef,
    as_int,
    fmt_pause,
    item_id,
    join_words,
    make_chunks,
    one_line,
    plain_text,
    same_but_case,
)

# Ordered from the least to the most consequential.
KINDS = ("punctuation", "casing", "spacing", "spelling", "term", "spoken_form", "misheard")

# Lowest confidence at which automatic mode applies a correction, per kind.
# Punctuation, casing, word boundaries, spelling and glossary terms change how
# a word is written, not which word it is; "misheard" replaces the word, so it
# has to be nearly certain.
AUTO_THRESHOLDS: dict[str, float] = {
    "punctuation": 0.8,
    "casing": 0.8,
    "spacing": 0.85,
    "spelling": 0.85,
    "term": 0.8,  # the spelling is in the user's glossary
    "spoken_form": 0.85,  # only proposed when normalize_spoken was asked for
    "misheard": 0.95,
}
TERM_UNLISTED_THRESHOLD = 0.9  # a name the model knows that is not in the glossary

MAX_RANGE_WORDS = 8  # longest run of words one correction may replace
MAX_WORD_DELTA = 2  # a split or join changes the word count by at most this
MAX_UNCLEAR_WORDS = 12
MAX_CANDIDATES = 40
MIN_WORD_S = 0.02  # shortest word a split may produce
CONTEXT = 6  # words of context shown around each item
RESULT_VERSION = 1

LANGUAGE_NAMES = {
    "tr": "Turkish", "en": "English", "de": "German", "fr": "French", "es": "Spanish",
    "it": "Italian", "nl": "Dutch", "pt": "Portuguese", "ru": "Russian", "ar": "Arabic",
    "az": "Azerbaijani", "el": "Greek", "pl": "Polish", "uk": "Ukrainian",
}


# ---- prompt -----------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You proofread the speech-recognition transcript of a YouTube video before it is used for subtitles and editing. The speaker mostly talks Turkish, sometimes English; the language of the video is given with each request (for another language, apply the same rules with that language's spelling and punctuation). The transcript must show exactly what the speaker SAID. Fix what the speech recogniser got wrong; never improve what the speaker said.

INPUT
- Every editable word carries its index: [57]bugün. Punctuation the recogniser attached belongs to the word. Refer to words only by these indices.
- "### Clip k of n" starts a recorded clip. Clips play in the order shown, so a sentence can continue from one clip into the next.
- "(pause 1.4s)" is silence between words. A long pause often ends a sentence, but speakers also stop to think in the middle of one: decide punctuation by grammar and meaning, not by pauses alone.
- "(removed: ...)" shows words the editor took out of the video or the subtitles. They have no index and cannot be corrected; the words on either side of them now follow each other.
- Text under READ-ONLY CONTEXT has no indices. Use it only to understand what comes before or after.
- GLOSSARY lists the speaker's own names and terms, with spellings the recogniser tends to produce for them. Its spellings are authoritative.

WHAT TO CORRECT (kind)
- punctuation: missing or wrong sentence ends (. ? !), commas, question marks. A Turkish question with mı/mi/mu/mü or a question word ends with "?". Add commas only where a reader needs them; do not add colons, semicolons, dashes, quotation marks or ellipses for style. Punctuation is part of the word before it: [12]gittik becomes "gittik."
- casing: a capital letter at the start of every sentence and for proper names, lower case elsewhere. In Turkish use Turkish casing (i/İ, ı/I).
- spacing: tokens wrongly split or joined: "her kes" → "herkes", "birşey" → "bir şey", "hiç bir" → "hiçbir", the conjunctions de/da and ki and the question particle mı/mi/mu/mü written apart, suffixes written together. Decide by meaning: "ben de geldim" (me too) but "bende kalsın" (with me).
- spelling: misspelled words, missing Turkish characters (ç ğ ı ö ş ü), wrong suffix spelling, the apostrophe between a proper name and its suffix (Türkiye'de, YouTube'a, iPhone'un).
- term: a name, brand or technical term written as it sounds ("faynıl kat pro" → "Final Cut Pro"). Use the glossary spelling when the glossary has the term; otherwise correct only well-known names you are sure of.
- misheard: the recogniser wrote a different word from the one plainly said, and the sentence makes the real word unmistakable (for example "mikrofonun kablosunu baktım" in a sentence about plugging it in → "taktım"). If you cannot tell which word was said, report it as unclear instead.
<<SPOKEN_KIND>>
RULES
1. Keep the speaker's words and their order. Never rephrase, shorten, complete or reorder; never fix the speaker's grammar or choice of words; never translate.
2. <<SPOKEN_RULE>>
3. Never add or delete words. The number of words changes only when you split or join wrongly split tokens, or join a name the recogniser broke into pieces.
4. Numbers stay as transcribed: never turn digits into words or words into digits, and never change a number.
5. English words inside Turkish speech stay English and keep their English spelling ("feedback", "setup", "workflow"); do not translate them or write them the Turkish way. A Turkish suffix on them takes an apostrophe ("setup'ı").
6. Filler sounds (ııı, eee, hmm), stutters, repeated words and false starts are handled by another step: leave them as they are, apart from punctuation and casing around them.
7. When you are unsure, give a lower confidence. When you cannot tell what was said, do not guess: report the words as unclear.

OUTPUT
- corrections: a list of {start, end, text, kind, confidence, note}.
  - start, end: inclusive indices of the smallest run of words that contains the change, usually one word. Corrections must not overlap: when one word needs several fixes, make one correction and use the kind of the most important one (<<ORDER>>, in that order).
  - text: the corrected text of exactly those words, words separated by spaces, punctuation attached to its word.
  - confidence: 0 to 1, how sure you are that the correction is right. Around 0.9 or more: obvious. 0.6 to 0.8: likely. Below 0.5: doubtful.
  - note: a few words in English saying what was wrong.
- unclear: a list of {start, end, note} for words that are probably wrong but where you cannot tell what was said. The editor will listen to those spots.
- glossary_candidates: a list of {term, heard_as, note} for names and terms in this part that are not in the glossary and that the speaker is likely to use again (products, people, places, channels). term: the correct spelling; heard_as: how the transcript writes it.
Return empty lists when there is nothing to report."""

_SPOKEN_KEEP = (
    'Keep colloquial spoken forms exactly as spoken: "yapıcam", "gelicem", "napıyorsun", '
    '"bi", "şey", "di mi", "ya", "işte". They are what was said, not spelling mistakes.'
)
_SPOKEN_NORMALIZE = (
    "The editor asked for written forms: write colloquial spoken forms in their standard "
    'written form ("yapıcam" → "yapacağım", "bi" → "bir", "napıyorsun" → "ne yapıyorsun") '
    'with kind "spoken_form". Change nothing else about them.'
)
_SPOKEN_KIND = (
    "- spoken_form: a colloquial spoken form written in its standard written form "
    "(only because the editor asked for written forms, see rule 2).\n"
)

TASK_PROMPT = """\
This is part {part} of {parts} of the video. Language: {language}. Proofread the transcript below and return the corrections, the unclear words and the glossary candidates. Use only word indices from {lo} to {hi}."""


def system_prompt(normalize_spoken: bool) -> str:
    order = ", ".join(k for k in reversed(KINDS) if normalize_spoken or k != "spoken_form")
    return (
        SYSTEM_PROMPT.replace("<<SPOKEN_KIND>>", _SPOKEN_KIND if normalize_spoken else "")
        .replace("<<SPOKEN_RULE>>", _SPOKEN_NORMALIZE if normalize_spoken else _SPOKEN_KEEP)
        .replace("<<ORDER>>", order)
    )


def answer_schema(normalize_spoken: bool) -> dict:
    kinds = [k for k in KINDS if normalize_spoken or k != "spoken_form"]
    span = {"start": {"type": "integer", "minimum": 0}, "end": {"type": "integer", "minimum": 0}}

    def array(props: dict) -> dict:
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": props,
                "required": list(props),
                "additionalProperties": False,
            },
        }

    return {
        "type": "object",
        "properties": {
            "corrections": array({
                **span,
                "text": {"type": "string"},
                "kind": {"type": "string", "enum": kinds},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "note": {"type": "string"},
            }),
            "unclear": array({**span, "note": {"type": "string"}}),
            "glossary_candidates": array({
                "term": {"type": "string"},
                "heard_as": {"type": "string"},
                "note": {"type": "string"},
            }),
        },
        "required": ["corrections", "unclear", "glossary_candidates"],
        "additionalProperties": False,
    }


# ---- transcript ---------------------------------------------------------------------------


def kept(w: WordRef) -> bool:
    """Words that are in the video and the subtitles: the ones to proofread."""
    return not w.removed and not w.hidden


def build_transcript(clips: list[Project], only: Collection[str] | None = None) -> Transcript:
    """The kept words numbered (`only`: those of these clips)."""
    if only is None:
        return reeltext.build_transcript(clips, numbered=kept)
    return reeltext.build_transcript(clips, numbered=lambda w: kept(w) and w.clip_id in only)


def numbered_lines(words: list[WordRef]) -> list[str]:
    """Kept words as `[gidx]text`, a new line at every pause ≥ PAUSE_S (with a
    pause marker) and at ASR segment changes; runs of removed or hidden words
    as one "(removed: ...)" marker with their text."""
    lines: list[str] = []
    cur: list[str] = []
    left_out: list[str] = []
    prev: WordRef | None = None

    def flush_left_out() -> None:
        if left_out:
            cur.append("(removed: " + " ".join(left_out) + ")")
            left_out.clear()

    for w in words:
        if prev is not None:
            gap = w.start - prev.end
            if gap >= PAUSE_S or w.seg_id != prev.seg_id:
                flush_left_out()
                if cur:
                    lines.append(" ".join(cur))
                    cur = []
                if gap >= PAUSE_S:
                    lines.append(fmt_pause(gap))
        if w.gidx < 0:
            left_out.append(w.text.strip())
        else:
            flush_left_out()
            cur.append(f"[{w.gidx}]{w.text.strip()}")
        prev = w
    flush_left_out()
    if cur:
        lines.append(" ".join(cur))
    return lines


def language_label(code: str | None) -> str:
    if not code:
        return "not detected (most likely Turkish or English; judge from the text)"
    name = LANGUAGE_NAMES.get(code.lower())
    return f"{name} ({code})" if name else code


def reel_language(clips: list[Project], t: Transcript) -> str | None:
    """The language of most kept words (clips without one are ignored)."""
    votes: Counter = Counter()
    for c in t.clips:
        lang = clips[c.pos].language
        if lang:
            votes[lang] += len(c.live)
    return votes.most_common(1)[0][0] if votes else None


def render_chunk(
    ch: Chunk, n_clips: int, languages: dict[int, str | None] | None = None,
    main_language: str | None = None,
) -> str:
    languages = languages or {}
    out: list[str] = []
    if ch.before:
        out.append(
            "READ-ONLY CONTEXT: the end of the previous part "
            "(proofread separately; nothing here can be corrected):"
        )
        out.append(plain_text(ch.before))
        out.append("")
    for pc in ch.pieces:
        header = f"### Clip {pc.clip_pos + 1} of {n_clips}"
        if pc.continued:
            header += " (continued)"
        lang = languages.get(pc.clip_pos)
        if lang and main_language and lang != main_language:
            header += f" (spoken language: {language_label(lang)})"
        out.append(header)
        out.extend(numbered_lines(pc.words))
        out.append("")
    if ch.after:
        out.append(
            "READ-ONLY CONTEXT: the start of the next part "
            "(proofread separately; nothing here can be corrected):"
        )
        out.append(plain_text(ch.after))
    return "\n".join(out).rstrip() + "\n"


# ---- validation ------------------------------------------------------------------------------

_DIGITS = re.compile(r"\d+")

# The changes each kind may make (see `change_class`); other kinds may make any.
_ALLOWED_CHANGES = {
    "punctuation": {"punctuation"},
    "casing": {"punctuation", "casing"},
    "spacing": {"punctuation", "casing", "spacing"},
}


@dataclass
class Fix:
    start: int  # inclusive global indices of kept words
    end: int
    tokens: list[str]  # the replacement words
    kind: str
    confidence: float
    note: str
    change: str = ""


@dataclass
class Spot:
    start: int
    end: int
    note: str


@dataclass
class Answer:
    fixes: list[Fix] = field(default_factory=list)
    unclear: list[Spot] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)


def letters(token: str) -> str:
    return "".join(ch for ch in token if ch.isalnum())


def tokens_of(text: str) -> list[str]:
    """Replacement words: split at whitespace; a token without any letter or
    digit ("gittik ." → "gittik.") is glued to the word before it (or after
    it, at the start). Empty when the text has no word at all."""
    out: list[str] = []
    pending = ""
    for tok in str(text).split():
        if not any(ch.isalnum() for ch in tok):
            if out:
                out[-1] += tok
            else:
                pending += tok
            continue
        out.append(pending + tok)
        pending = ""
    return out


def change_class(old: list[str], new: list[str]) -> str:
    """What a replacement really changes, from the least to the most:
    "punctuation" (letters and digits unchanged; apostrophes count as
    punctuation), "casing", "spacing" (the same letters, split or joined
    differently) or "letters"."""
    lo = [letters(t) for t in old]
    ln = [letters(t) for t in new]
    if len(old) == len(new):
        if lo == ln:
            return "punctuation"
        if all(same_but_case(a, b) for a, b in zip(lo, ln)):
            return "casing"
        return "letters"
    if same_but_case("".join(lo), "".join(ln)):
        return "spacing"
    return "letters"


def _check_fix(item: Any, lo: int, hi: int, t: Transcript, allow_spoken: bool) -> Fix | str | None:
    """A validated correction, a reason to reject it, or None for a no-op."""
    if not isinstance(item, dict):
        return "non-object correction"
    s, e = as_int(item.get("start")), as_int(item.get("end"))
    if s is None or e is None:
        return f"non-integer range {item.get('start')!r}-{item.get('end')!r}"
    if s > e:
        return f"reversed range {s}-{e}"
    if s < lo or e > hi:
        return f"range {s}-{e} outside {lo}-{hi}"
    if e - s + 1 > MAX_RANGE_WORDS:
        return f"range {s}-{e} is longer than {MAX_RANGE_WORDS} words"
    kind = item.get("kind")
    if kind not in KINDS:
        return f"unknown kind {kind!r}"
    if kind == "spoken_form" and not allow_spoken:
        return f"{s}-{e}: spoken_form was not asked for"
    conf = item.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return f"bad confidence {conf!r}"
    text = item.get("text")
    if not isinstance(text, str):
        return f"{s}-{e}: no replacement text"
    new = tokens_of(text)
    old = [w.text.strip() for w in t.live[s : e + 1]]
    if not new:
        return f"{s}-{e}: would delete the words"
    if new == old:
        return None
    if abs(len(new) - len(old)) > MAX_WORD_DELTA:
        return f"{s}-{e}: changes the number of words from {len(old)} to {len(new)}"
    if _DIGITS.findall(" ".join(old)) != _DIGITS.findall(" ".join(new)):
        return f"{s}-{e}: changes a number"
    change = change_class(old, new)
    if kind in _ALLOWED_CHANGES and change not in _ALLOWED_CHANGES[kind]:
        return f"{s}-{e}: a {kind} correction may not change {change} ({' '.join(old)!r} → {text!r})"
    note = one_line(item.get("note"), 160)
    return Fix(s, e, new, kind, min(1.0, max(0.0, float(conf))), note, change)


def place_fix(f: Fix, t: Transcript) -> list[Fix] | str:
    """Check where a correction lies. A same-length correction that crosses
    clips is split into one per clip (no-op parts dropped); a split or join
    must stay within adjacent words of one ASR segment of one clip."""
    words = t.live[f.start : f.end + 1]
    groups = [list(g) for _, g in groupby(words, key=lambda w: w.clip_pos)]
    if len(f.tokens) != len(words):
        if len(groups) > 1:
            return f"{f.start}-{f.end}: a split or join across a clip boundary"
        seg_ids = {w.seg_id for w in words}
        idxs = [w.word_idx for w in words]
        if len(seg_ids) > 1 or idxs != list(range(idxs[0], idxs[0] + len(idxs))):
            return (f"{f.start}-{f.end}: a split or join across a segment boundary "
                    "or around removed words")
        return [f]
    if len(groups) == 1:
        return [f]
    out: list[Fix] = []
    k = 0
    for g in groups:
        toks = f.tokens[k : k + len(g)]
        k += len(g)
        old = [w.text.strip() for w in g]
        if toks != old:
            out.append(Fix(g[0].gidx, g[-1].gidx, toks, f.kind, f.confidence, f.note,
                           change_class(old, toks)))
    return out


def _overlaps(a: Fix, b: Fix) -> bool:
    return a.start <= b.end and b.start <= a.end


def validate_answer(
    data: Any, lo: int, hi: int, t: Transcript, allow_spoken: bool = False
) -> tuple[Answer, list[str]]:
    """Strictly check the model's answer against the chunk's editable range
    [lo, hi]. Returns what was accepted and a note per rejected item."""
    if not isinstance(data, dict) or not isinstance(data.get("corrections"), list):
        return Answer(), ["answer had no 'corrections' list"]
    bad: list[str] = []
    fixes: list[Fix] = []
    for item in data["corrections"]:
        checked = _check_fix(item, lo, hi, t, allow_spoken)
        if checked is None:
            continue
        if isinstance(checked, str):
            bad.append(checked)
            continue
        placed = place_fix(checked, t)
        if isinstance(placed, str):
            bad.append(placed)
        else:
            fixes.extend(placed)

    # overlapping corrections: the more certain one wins (then the shorter)
    kept_fixes: list[Fix] = []
    for f in sorted(fixes, key=lambda f: (-f.confidence, f.end - f.start, f.start)):
        other = next((g for g in kept_fixes if _overlaps(f, g)), None)
        if other is not None:
            bad.append(f"{f.start}-{f.end}: overlaps the correction at {other.start}-{other.end}")
            continue
        kept_fixes.append(f)
    kept_fixes.sort(key=lambda f: f.start)

    spots: list[Spot] = []
    raw_unclear = data.get("unclear")
    for item in raw_unclear if isinstance(raw_unclear, list) else []:
        if not isinstance(item, dict):
            bad.append("non-object unclear item")
            continue
        s, e = as_int(item.get("start")), as_int(item.get("end"))
        if s is None or e is None or s > e or s < lo or e > hi:
            bad.append(f"unclear range {item.get('start')!r}-{item.get('end')!r} is invalid")
            continue
        if e - s + 1 > MAX_UNCLEAR_WORDS:
            bad.append(f"unclear range {s}-{e} is longer than {MAX_UNCLEAR_WORDS} words")
            continue
        spots.append(Spot(s, e, one_line(item.get("note"), 160)))

    candidates: list[dict] = []
    raw_cands = data.get("glossary_candidates")
    for item in raw_cands if isinstance(raw_cands, list) else []:
        if not isinstance(item, dict):
            continue
        term = one_line(item.get("term"), glossary.MAX_TERM_CHARS)
        if not glossary.key(term):
            continue
        candidates.append({
            "term": term,
            "heard_as": one_line(item.get("heard_as"), glossary.MAX_TERM_CHARS),
            "note": one_line(item.get("note"), 160),
        })
    return Answer(kept_fixes, spots, candidates), bad


# ---- items ------------------------------------------------------------------------------------


def auto_threshold(
    kind: str, listed: bool = False, thresholds: dict[str, float] | None = None
) -> float:
    """The confidence automatic mode needs for a correction of this kind."""
    th = {**AUTO_THRESHOLDS, **(thresholds or {})}
    value = th.get(kind, 1.0)
    if kind == "term" and not listed:
        value = max(value, TERM_UNLISTED_THRESHOLD)
    return value


def _context(t: Transcript, words: list[WordRef]) -> tuple[str, str]:
    live = t.clips[words[0].clip_pos].live
    first = words[0].gidx - live[0].gidx  # numbered words are contiguous per clip
    last = words[-1].gidx - live[0].gidx
    return (join_words(live[max(0, first - CONTEXT) : first]),
            join_words(live[last + 1 : last + 1 + CONTEXT]))


def correction_key(c: dict) -> str:
    """What a correction is about: its clip, its words (as the refs are now)
    and its replacement. A new analysis gives the same correction this id."""
    return item_id("pr", c["clip_id"], c["words"], c["replacement"])


def unclear_key(u: dict) -> str:
    return item_id("uc", u["clip_id"], u["words"])


def correction_item(f: Fix, t: Transcript, g: glossary.Glossary) -> dict:
    words = t.live[f.start : f.end + 1]
    refs = [w.ref for w in words]
    replacement = " ".join(f.tokens)
    listed = f.kind == "term" and glossary.find(g, replacement) is not None
    before, after = _context(t, words)
    return {
        "id": item_id("pr", words[0].clip_id, refs, replacement),
        "clip_id": words[0].clip_id,
        "clip_index": words[0].clip_pos,
        "words": refs,
        "word_texts": [w.text for w in words],
        "text": join_words(words),
        "replacement": replacement,
        "kind": f.kind,
        "change": f.change,
        "confidence": round(f.confidence, 2),
        "note": f.note,
        "glossary": listed,
        "auto_threshold": auto_threshold(f.kind, listed),
        "before": before,
        "after": after,
        "start": round(words[0].start, 3),
        "end": round(words[-1].end, 3),
        "status": "suggested",
    }


def unclear_items(s: Spot, t: Transcript) -> list[dict]:
    out: list[dict] = []
    for _, grp in groupby(t.live[s.start : s.end + 1], key=lambda w: w.clip_pos):
        words = list(grp)
        refs = [w.ref for w in words]
        before, after = _context(t, words)
        out.append({
            "id": item_id("uc", words[0].clip_id, refs),
            "clip_id": words[0].clip_id,
            "clip_index": words[0].clip_pos,
            "words": refs,
            "word_texts": [w.text for w in words],
            "text": join_words(words),
            "note": s.note,
            "before": before,
            "after": after,
            "start": round(words[0].start, 3),
            "end": round(words[-1].end, 3),
            "status": "open",
        })
    return out


def glossary_candidates(cands: list[dict], g: glossary.Glossary) -> list[dict]:
    """Unique candidates that are not in the glossary yet."""
    out: list[dict] = []
    seen: set[str] = set()
    for c in cands:
        k = glossary.key(c["term"])
        if k in seen or glossary.known(g, c["term"]):
            continue
        seen.add(k)
        out.append(c)
    return out[:MAX_CANDIDATES]


# ---- persistence ---------------------------------------------------------------------------------


def result_path(reel_id: str):
    return reeltext.sidecar_path(reel_id, "proofread")


def status_counts(result: dict) -> dict:
    """Per-status counts; `auto` counts the still-suggested corrections that
    automatic mode would apply, `by_kind` the still-suggested ones per kind."""
    counts: dict[str, Any] = {"suggested": 0, "applied": 0, "rejected": 0, "auto": 0}
    by_kind: dict[str, int] = {}
    corrections = result.get("corrections", [])
    for c in corrections:
        st = c.get("status")
        if st in counts:
            counts[st] += 1
        if st == "suggested":
            by_kind[c.get("kind", "?")] = by_kind.get(c.get("kind", "?"), 0) + 1
            if float(c.get("confidence", 0)) >= float(c.get("auto_threshold", 1.0)) and not c.get("reverted"):
                counts["auto"] += 1
    counts["total"] = len(corrections)
    counts["by_kind"] = by_kind
    counts["unclear"] = sum(1 for u in result.get("unclear", []) if u.get("status") == "open")
    counts["glossary_candidates"] = len(result.get("glossary_candidates", []))
    return counts


def load_result(reel_id: str) -> dict | None:
    data = reeltext.read_json(result_path(reel_id))
    if not isinstance(data, dict):
        return None
    data["counts"] = status_counts(data)
    return data


def save_result(reel_id: str, result: dict) -> None:
    result.pop("name", None)
    result.pop("id", None)
    result["counts"] = status_counts(result)
    reeltext.write_json_atomic(result_path(reel_id), result)


def read_clips(result: dict | None) -> dict[str, float] | None:
    """{clip id: when the reading of it started} for the clips the result has
    read completely as they were then. Empty without a result; None for a
    result stored before results kept this."""
    if not result:
        return {}
    clips = result.get("read_clips")
    return dict(clips) if isinstance(clips, dict) else None


def _read_as_it_is(p: Project, read: dict[str, float]) -> bool:
    """The clip was read completely, and its words were not recognised again
    since (the clip's own "Transcribe" replaces them, and what was corrected
    in them with them)."""
    at = read.get(p.id)
    return at is not None and (p.transcribed_at is None or p.transcribed_at <= at)


def unread_clips(reel_id: str, result: dict | None) -> list[dict]:
    """The reel's transcribed clips this result has not read completely as
    they are now, in reel order ([{"id", "name"}]): added, transcribed for
    the first time or transcribed again since it read them, or a part of
    them failed. Empty without a result (nothing was read at all, which its
    absence says) and for a result stored before results named the clips
    they read."""
    read = read_clips(result)
    if not result or read is None:
        return []
    return [{"id": p.id, "name": p.name} for p in reeltext.load_clips(reel_id)
            if p.segments and not _read_as_it_is(p, read)]


# ---- analysis -------------------------------------------------------------------------------------


def analyze_reel(
    reel_id: str,
    *,
    normalize_spoken: bool = False,
    progress: ProgressFn | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    max_chunk_words: int = MAX_CHUNK_WORDS,
    clip_ids: Collection[str] | None = None,
) -> dict:
    """Proofread a reel and store the result (clips are not changed).
    Returns a short summary; the full result is in the sidecar. Its "new"
    lists the corrections this run found that are still suggestions.

    `clip_ids` limits the reading to these clips: what the previous result
    says about the others stays as it was."""
    progress = progress or (lambda v, m="": None)
    cancelled = is_cancelled or (lambda: False)

    def check() -> None:
        if cancelled():
            raise reeltext.Cancelled("proofreading cancelled")

    check()
    started = time.time()
    progress(0.02, "reading transcripts")
    clips = reeltext.load_clips(reel_id)
    shapes = {p.id: reeltext.clip_shape(p) for p in clips}
    selected = {p.id for p in clips if clip_ids is None or p.id in clip_ids}
    whole = build_transcript(clips)
    t = whole if clip_ids is None else build_transcript(clips, only=selected)
    # the kept words of the clips not read now: what was said about them stands
    outside = {(w.clip_id, w.seg_id, w.word_idx) for w in whole.live if w.clip_id not in selected}
    g = glossary.load()
    languages = {pos: p.language for pos, p in enumerate(clips)}
    main_language = reel_language(clips, whole)

    answers: list[Answer] = []
    chunks: list[Chunk] = []
    ok_parts: set[int] = set()
    llm_info: dict[str, Any] = {"used": False, "error": None}
    if t.live:
        chunks = make_chunks(t, max_words=max_chunk_words)

        def request(i: int, ch: Chunk) -> tuple[str, str]:
            body = render_chunk(ch, t.n_clips, languages, main_language)
            prompt = TASK_PROMPT.format(
                part=i + 1, parts=len(chunks), language=language_label(main_language),
                lo=ch.lo, hi=ch.hi,
            )
            return prompt, glossary.prompt_block(g, body) + "\n\n" + body

        payloads, llm_info = reeltext.run_chunks(
            chunks,
            request=request,
            system=system_prompt(normalize_spoken),
            schema=answer_schema(normalize_spoken),
            validate=lambda data, ch: validate_answer(
                data, ch.lo, ch.hi, t, allow_spoken=normalize_spoken
            ),
            progress=progress,
            cancelled=cancelled,
            name="proofreading",
        )
        answers = [payloads[i] for i in sorted(payloads)]
        ok_parts = set(payloads)
    check()

    corrections = [correction_item(f, t, g) for a in answers for f in a.fixes]
    # the model may report a spot twice: one entry per id, the first wins
    unclear = _first_per_id([u for a in answers for s in a.unclear for u in unclear_items(s, t)])
    candidates = glossary_candidates([c for a in answers for c in a.candidates], g)

    failed = reeltext.unread_words(t, chunks, ok_parts) if t.live else set()
    transcribed = {p.id for p in clips if p.id in selected and p.segments}

    def read_now(previous: dict, changed: set[str], present: list[str]) -> dict[str, float]:
        """`read_clips` after this run: the selected clips read completely
        (every part answered, not changed meanwhile) are read as of `started`;
        the others keep what the previous result said."""
        before = read_clips(previous)
        if before is None:  # stored before results kept this: it read every clip then
            before = {p.id: float(previous.get("created_at") or 0.0) for p in clips}
        done = transcribed - {k[0] for k in failed} - changed
        out = {cid: at for cid, at in before.items() if cid not in selected}
        out.update({cid: started for cid in done})
        return {cid: out[cid] for cid in present if cid in out}

    warnings: list[str] = []
    if not t.live:
        warnings.append("No transcribed words to proofread."
                        + (" Transcribe the clips first." if clip_ids is None else ""))
    elif not llm_info.get("used"):
        reason = llm_info.get("error") or "no answer"
        warnings.append(f"Claude was not used ({reason}); nothing was proofread.")
    elif llm_info.get("chunks_failed"):
        warnings.append(
            f"{llm_info['chunks_failed']} of {llm_info['chunks']} parts failed and were "
            "not proofread; what the previous run found there is kept."
        )

    result = {
        "version": RESULT_VERSION,
        "reel_id": reel_id,
        "created_at": time.time(),
        "engine": "claude" if llm_info.get("used") else "none",
        "llm": llm_info,
        "parts": len(chunks),
        "words": len(t.live),
        "language": main_language,
        "options": {"normalize_spoken": normalize_spoken},
        "glossary_terms": len(g.terms),
        "thresholds": {**AUTO_THRESHOLDS, "term_unlisted": TERM_UNLISTED_THRESHOLD},
        "warnings": warnings,
        "corrections": corrections,
        "unclear": unclear,
        "glossary_candidates": candidates,
    }
    check()
    with LOCK:
        previous = load_result(reel_id)
        if previous is not None and not ok_parts:
            # Nothing was proofread: everything the previous result said
            # stands, with every status; only the report of this run is new.
            previous["llm"] = llm_info
            previous["warnings"] = warnings + ["The previous result is kept."]
            previous["read_clips"] = read_now(previous, set(), [p.id for p in clips])
            save_result(reel_id, previous)
            kept = sum(1 for c in previous.get("corrections", []) if c.get("status") != "applied")
            progress(1.0, "nothing proofread; the previous result is kept")
            return {
                "corrections": 0,
                "new": [],
                "words": len(t.live),
                "kept": kept,
                "unclear": len(previous.get("unclear", [])),
                "glossary_candidates": len(previous.get("glossary_candidates", [])),
                "applied_before": len(previous.get("corrections", [])) - kept,
                "engine": "none",
                "warnings": previous["warnings"],
            }
        previous = previous or {}
        # A clip whose words were split or joined while Claude was reading it
        # has shifted refs: its new items would point at the wrong words.
        now = reeltext.load_clips(reel_id)
        changed = {
            p.id for p in now if p.id in shapes and reeltext.clip_shape(p) != shapes[p.id]
        }
        if changed & selected:
            corrections = [c for c in corrections if c["clip_id"] not in changed]
            unclear = [u for u in unclear if u["clip_id"] not in changed]
            warnings.append(
                f"{len(changed & selected)} clip(s) changed during proofreading and were skipped; "
                "run it again."
            )
        projects = {p.id: p for p in now}
        order = {p.id: i for i, p in enumerate(now)}
        # Words this run did not read (a failed part, a clip that changed
        # meanwhile) keep what the previous result said about them.
        unread = failed | outside
        numbered = reeltext.word_keys(build_transcript(now))

        def unread_item(it: dict) -> bool:
            return reeltext.about_unread(it, unread, changed, numbered)

        carried = _carry_applied(previous, now, unread_item)
        kept = [c for c in previous.get("corrections", [])
                if c.get("status") in ("suggested", "rejected") and unread_item(c)]
        kept_spots = [u for u in previous.get("unclear", []) if unread_item(u)]
        # where this run said something about the same words, the new item wins
        new_keys = {c["id"] for c in corrections}
        kept = [c for c in kept if correction_key(c) not in new_keys]
        new_spot_keys = {u["id"] for u in unclear}
        kept_spots = [u for u in kept_spots if unclear_key(u) not in new_spot_keys]
        for it in kept + kept_spots:
            it["clip_index"] = order[it["clip_id"]]

        # Ids are given once and never change; a rejection carries over to the
        # same correction found again, matched on its words as they are now
        # (their refs may have moved since, see `_follow`), while the words
        # still read as when it was rejected.
        rejected = {
            correction_key(c): c["id"] for c in previous.get("corrections", [])
            if c.get("status") == "rejected" and c.get("clip_id") in projects
            and _resolve(projects[c["clip_id"]], c) is not None
        }
        reverted = {
            correction_key(c) for c in previous.get("corrections", [])
            if c.get("status") == "suggested" and c.get("reverted") and c.get("clip_id") in projects
            and _resolve(projects[c["clip_id"]], c) is not None
        }
        dismissed = {unclear_key(u): u["id"] for u in previous.get("unclear", [])
                     if u.get("status") == "dismissed"}
        for c in corrections:
            if c["id"] in rejected:
                c["id"], c["status"] = rejected[c["id"]], "rejected"
            elif c["id"] in reverted:
                c["reverted"] = True
        for u in unclear:
            if u["id"] in dismissed:
                u["id"], u["status"] = dismissed[u["id"]], "dismissed"
        # an old id may since name other words: a new item never takes it
        rejected_again = [c for c in corrections if c["status"] == "rejected"]
        reeltext.unique_ids(
            [c for c in corrections if c["status"] != "rejected"],
            {c["id"] for c in carried + kept + rejected_again},
            lambda c: item_id("pr", c["id"], "new"),
        )
        dismissed_again = [u for u in unclear if u["status"] == "dismissed"]
        reeltext.unique_ids(
            [u for u in unclear if u["status"] != "dismissed"],
            {u["id"] for u in kept_spots + dismissed_again},
            lambda u: item_id("uc", u["id"], "new"),
        )
        # an undo record of a split/join names the corrections it covered:
        # only those still listed as the same corrections count
        old_ids = {c["id"] for c in carried + kept}
        for c in carried:
            undo = c.get("undo") or {}
            if undo.get("under"):
                undo["under"] = [x for x in undo["under"] if x.get("id") in old_ids]

        result["corrections"] = sorted(carried + kept + corrections, key=_place)
        result["unclear"] = sorted(kept_spots + unclear, key=_place)
        if unread:
            result["glossary_candidates"] = glossary_candidates(
                candidates + previous.get("glossary_candidates", []), g
            )
        result["read_clips"] = read_now(previous, changed, list(projects))
        save_result(reel_id, result)
    n = len(corrections)
    progress(1.0, f"{n} corrections, {len(result['unclear'])} unclear")
    return {
        "corrections": n,
        "new": [c["id"] for c in corrections if c["status"] == "suggested"],
        "words": len(t.live),
        "kept": len(kept),
        "unclear": len(result["unclear"]),
        "glossary_candidates": len(result["glossary_candidates"]),
        "applied_before": len(carried),
        "engine": result["engine"],
        "warnings": warnings,
    }


def _place(it: dict) -> tuple:
    return it["clip_index"], it["start"], it["end"]


def _first_per_id(items: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for it in items:
        if it["id"] not in seen:
            seen.add(it["id"])
            out.append(it)
    return out


def _applied_order(c: dict) -> tuple[int, float]:
    """Sort key: later-applied corrections sort higher."""
    return int(c.get("applied_seq") or 0), float(c.get("applied_at") or 0)


def _later_on_same_words(corrections: list[dict], c: dict) -> dict | None:
    """An applied correction that was applied after `c` and shares a word
    with it. Undoing `c` first would put back texts the later one never saw,
    and the later one could then not be undone any more."""
    mine = {(int(s), int(i)) for s, i in c.get("words") or []}
    for o in corrections:
        if o is c or o.get("status") != "applied" or o.get("clip_id") != c.get("clip_id"):
            continue
        if _applied_order(o) > _applied_order(c) and mine & {
            (int(s), int(i)) for s, i in o.get("words") or []
        }:
            return o
    return None


def _carry_applied(
    previous: dict, clips: list[Project], unread: Callable[[dict], bool] | None = None
) -> list[dict]:
    """Applied corrections of the previous result that stay listed (and
    revertable). Taken latest-applied first, one stays while its words
    still read as it left them, or while it shares a word with a later one
    that stays (undoing that one first makes it valid again), or when its
    words were not read by this run (`unread`)."""
    projects = {p.id: p for p in clips}
    order = {p.id: i for i, p in enumerate(clips)}
    applied = [c for c in previous.get("corrections", [])
               if c.get("status") == "applied" and c.get("clip_id") in projects]
    out: list[dict] = []
    held: set[tuple[str, int, int]] = set()
    for c in sorted(applied, key=_applied_order, reverse=True):
        refs = {(c["clip_id"], int(s), int(i)) for s, i in c.get("words") or []}
        if (_resolve(projects[c["clip_id"]], c) is not None or refs & held
                or (unread is not None and unread(c))):
            c["clip_index"] = order[c["clip_id"]]
            out.append(c)
            held |= refs
    return out


def _brief(c: dict) -> dict:
    return {k: c.get(k) for k in ("id", "kind", "confidence", "text", "replacement", "clip_id")}


def proofread_reel(
    reel_id: str,
    *,
    auto_apply: bool = False,
    min_confidence: float | None = None,
    normalize_spoken: bool = False,
    thresholds: dict[str, float] | None = None,
    progress: ProgressFn | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    clip_ids: Collection[str] | None = None,
) -> dict:
    """Analyse (`clip_ids`: only these clips), then (with `auto_apply`) apply
    what is safe: every correction this run found at or above its kind's
    threshold (`AUTO_THRESHOLDS`, overridable per kind with `thresholds`;
    `min_confidence` is an extra floor for all kinds). Suggestions an earlier
    run left about words not read now stay for the user to decide.
    For server-side callers: no HTTP involved. The summary lists what was
    applied and what is left for review (in the whole result)."""
    progress = progress or (lambda v, m="": None)
    summary = analyze_reel(
        reel_id, normalize_spoken=normalize_spoken, progress=progress,
        is_cancelled=is_cancelled, clip_ids=clip_ids,
    )
    if auto_apply:
        out = apply_corrections(reel_id, "auto", min_confidence, thresholds=thresholds,
                                among=summary["new"])
        result = load_result(reel_id) or {}
        by_id = {c["id"]: c for c in result.get("corrections", [])}
        summary["applied"] = [_brief(by_id[i]) for i in out["applied"] if i in by_id]
        summary["skipped"] = out["skipped"]
        summary["review"] = [
            _brief(c) for c in result.get("corrections", []) if c.get("status") == "suggested"
        ]
        progress(
            1.0,
            f"{summary['corrections']} corrections, {len(summary['applied'])} applied, "
            f"{len(summary['review'])} to check, {summary['unclear']} unclear",
        )
    return summary


def make_work(
    reel_id: str,
    auto_apply: bool = False,
    min_confidence: float | None = None,
    normalize_spoken: bool = False,
    thresholds: dict[str, float] | None = None,
    clip_ids: Collection[str] | None = None,
):
    """A `jobs.run` work function: (progress, is_cancelled) -> summary."""

    def work(progress: ProgressFn, is_cancelled: Callable[[], bool]) -> dict:
        return proofread_reel(
            reel_id, auto_apply=auto_apply, min_confidence=min_confidence,
            normalize_spoken=normalize_spoken, thresholds=thresholds,
            progress=progress, is_cancelled=is_cancelled, clip_ids=clip_ids,
        )

    return work


# ---- split / join timing -----------------------------------------------------------------------------


def spread_times(start: float, end: float, tokens: list[str]) -> list[tuple[float, float]] | None:
    """Times for `tokens` that together fill [start, end] exactly: each word
    gets MIN_WORD_S plus a share of the rest in proportion to its letters and
    digits, in order, without gaps. One token takes the whole span. None when
    the span is too short to give every word MIN_WORD_S."""
    n = len(tokens)
    if n == 1:
        return [(start, end)]
    total = end - start
    if total < n * MIN_WORD_S - 1e-9:
        return None
    # inner boundaries are rounded to the millisecond when the 1 ms margin
    # keeps every word at MIN_WORD_S or more
    rounded = total >= n * (MIN_WORD_S + 0.001)
    base = MIN_WORD_S + 0.001 if rounded else MIN_WORD_S
    weights = [max(1, len(letters(tok))) for tok in tokens]
    spare = total - n * base
    bounds = [start]
    acc = 0.0
    for w in weights[:-1]:
        acc += base + spare * w / sum(weights)
        bounds.append(round(start + acc, 3) if rounded else start + acc)
    bounds.append(end)
    return list(zip(bounds[:-1], bounds[1:]))


# ---- apply / revert / reject ----------------------------------------------------------------------------

_STALE = "transcript changed since the analysis"
_LATER = "a correction applied later changed these words too; undo that one first"


def _resolve(project: Project, c: dict) -> list[Word] | None:
    """The correction's words, or None when any is gone or no longer has the
    exact text recorded (before applying: the analysed text; after: the
    text the correction wrote)."""
    words = reeltext.resolve_refs(project, c.get("words") or [])
    texts = c.get("word_texts") or []
    if not words or len(texts) != len(words):
        return None
    if any(txt is None or w.text != txt for w, txt in zip(words, texts)):
        return None
    return words


def _lead(text: str) -> str:
    return text[: len(text) - len(text.lstrip())]


def _seg_text(seg) -> str:
    return "".join(w.text for w in seg.words).strip()  # as PUT …/word-text does


def _apply_one(project: Project, c: dict, ac: dict | None) -> tuple[str | None, list[WordEdit]]:
    words = _resolve(project, c)
    if words is None:
        return _STALE, []
    tokens = str(c.get("replacement", "")).split()
    if not tokens:
        return "empty replacement", []
    segs = {seg.id: seg for seg in project.segments}

    if len(tokens) == len(words):  # same words, new texts; timings untouched
        seg_before = {sid: segs[sid].text for sid, _ in c["words"]}
        old_texts = [w.text for w in words]
        for w, tok in zip(words, tokens):
            w.text = _lead(w.text) + tok
        segments = []
        for sid, before in seg_before.items():
            segs[sid].text = _seg_text(segs[sid])
            segments.append([sid, before, segs[sid].text])
        c["undo"] = {"mode": "retext", "texts": old_texts, "segments": segments}
        c["word_texts"] = [w.text for w in words]
        edits = [
            WordEdit(project.id, sid, wi, 1, [w.text], w.start, w.end)
            for (sid, wi), w, old in zip(c["words"], words, old_texts)
            if w.text != old
        ]
        return None, edits

    # a split or join: rebuild the words of the range inside the same time span
    sid = c["words"][0][0]
    idxs = [wi for _, wi in c["words"]]
    if any(s != sid for s, _ in c["words"]) or idxs != list(range(idxs[0], idxs[0] + len(idxs))):
        return "a split or join needs adjacent words of one segment", []
    if len({(w.removed, w.hidden) for w in words}) > 1:
        return "some of these words are removed or hidden and the others are not", []
    times = spread_times(words[0].start, words[-1].end, tokens)
    if times is None:
        return f"too little time for {len(tokens)} words", []
    new_words = [
        words[0].model_copy(update={
            "text": (_lead(words[0].text) if j == 0 else " ") + tok, "start": a, "end": b,
        })
        for j, (tok, (a, b)) in enumerate(zip(tokens, times))
    ]
    window = reeltext.clip_window(project)
    if not all(reeltext.owns(window, w.start, w.end) for w in new_words):
        return "too close to the edge of the clip", []
    at, old_n = idxs[0], len(idxs)
    edit = WordEdit(project.id, sid, at, old_n, [w.text for w in new_words],
                    words[0].start, words[-1].end)
    if autoclean.blocks_edit(ac, edit):
        return "an auto-clean suggestion covers only some of these words", []
    seg = segs[sid]
    before = seg.text
    c["undo"] = {"mode": "rebuild", "words": [w.model_dump(mode="json") for w in words]}
    seg.words[at : at + old_n] = new_words
    seg.text = _seg_text(seg)
    c["undo"]["segments"] = [[sid, before, seg.text]]
    c["words"] = [[sid, at + j] for j in range(len(new_words))]
    c["word_texts"] = [w.text for w in new_words]
    return None, [edit]


def _revert_one(project: Project, c: dict, ac: dict | None) -> tuple[str | None, list[WordEdit]]:
    words = _resolve(project, c)
    if words is None:
        return _STALE, []
    undo = c.get("undo") or {}
    segs = {seg.id: seg for seg in project.segments}
    if undo.get("mode") == "retext":
        old = undo.get("texts") or []
        if len(old) != len(words):
            return _STALE, []
        now = [w.text for w in words]
        for w, txt in zip(words, old):
            w.text = txt
        edits = [
            WordEdit(project.id, sid, wi, 1, [txt], w.start, w.end)
            for (sid, wi), w, txt, cur in zip(c["words"], words, old, now)
            if txt != cur
        ]
        c["word_texts"] = list(old)
    elif undo.get("mode") == "rebuild":
        sid = c["words"][0][0]
        idxs = [wi for _, wi in c["words"]]
        if any(s != sid for s, _ in c["words"]) or idxs != list(range(idxs[0], idxs[0] + len(idxs))):
            return _STALE, []
        if len({(w.removed, w.hidden) for w in words}) > 1:
            return "some of these words were removed or hidden since; restore them first", []
        restored = [Word.model_validate(d) for d in undo.get("words") or []]
        if not restored:
            return "nothing recorded to undo", []
        # flags follow the words as they are now (a cut made since is kept)
        for r in restored:
            r.removed, r.hidden = words[0].removed, words[0].hidden
        at = idxs[0]
        edit = WordEdit(project.id, sid, at, len(words), [r.text for r in restored],
                        words[0].start, words[-1].end)
        if autoclean.blocks_edit(ac, edit):
            return "an auto-clean suggestion covers only some of these words", []
        segs[sid].words[at : at + len(words)] = restored
        c["words"] = [[sid, at + j] for j in range(len(restored))]
        c["word_texts"] = [r.text for r in restored]
        edits = [edit]
    else:
        return "nothing recorded to undo", []
    for sid, before, after in undo.get("segments") or []:
        seg = segs.get(sid)
        if seg is None:
            continue
        # back to the exact previous text unless something else changed it since
        seg.text = before if seg.text == after else _seg_text(seg)
    return None, edits


def _follow(result: dict, ac: dict | None, edits: list[WordEdit], skip: dict) -> bool:
    """Carry word edits into every stored ref. Returns True when the
    auto-clean result changed."""
    others = [c for c in result.get("corrections", []) if c is not skip]
    ac_changed = False
    for e in edits:
        reeltext.follow_edit(others, e, texts="keep")
        for u in reeltext.follow_edit(result.get("unclear", []), e, texts="follow"):
            u["text"] = " ".join((x or "").strip() for x in u.get("word_texts") or [])
        ac_changed |= autoclean.follow_edit(ac, e)
    return ac_changed


def _under(corrections: list[dict], me: dict, edit: WordEdit) -> list[dict]:
    """What the other corrections (any status) say about the words a split or
    join is about to replace: their refs inside the range (as offsets from
    its start), the texts they expect there, and their time span. While the
    split/join is applied they refer to all its new words without texts
    (`_follow`); undoing it gives them back exactly this (`_restore_under`)."""
    out: list[dict] = []
    for c in corrections:
        if c is me or c.get("clip_id") != edit.clip_id:
            continue
        refs = c.get("words") or []
        texts = c.get("word_texts")
        if texts is None or len(texts) != len(refs):
            texts = [None] * len(refs)
        inside = [(int(r[1]) - edit.at, txt) for r, txt in zip(refs, texts) if edit.covers(r)]
        if inside:
            out.append({
                "id": c["id"],
                "offsets": [k for k, _ in inside],
                "texts": [txt for _, txt in inside],
                "start": c.get("start"),
                "end": c.get("end"),
            })
    return out


def _restore_under(corrections: list[dict], me: dict, edit: WordEdit, under: list[dict]) -> None:
    """`me`, a split or join, was undone by `edit` (after `_follow`): the
    corrections recorded in `under` refer again to exactly the words and
    texts they had in the restored range. Corrections no longer listed are
    skipped."""
    by_id = {c["id"]: c for c in corrections if c is not me}
    n = len(edit.new_texts)
    for rec in under:
        c = by_id.get(rec.get("id"))
        if c is None or c.get("clip_id") != edit.clip_id:
            continue
        refs = c.get("words") or []
        texts = c.get("word_texts")
        if texts is None or len(texts) != len(refs):
            texts = [None] * len(refs)
        new_refs: list[list[int]] = []
        new_texts: list[str | None] = []
        done = False
        for r, txt in zip(refs, texts):
            if int(r[0]) == edit.seg_id and edit.at <= int(r[1]) < edit.at + n:
                if not done:
                    done = True
                    new_refs += [[edit.seg_id, edit.at + k] for k in rec["offsets"]]
                    new_texts += list(rec["texts"])
                continue
            new_refs.append([int(r[0]), int(r[1])])
            new_texts.append(txt)
        if done:
            c["words"], c["word_texts"] = new_refs, new_texts
            if rec.get("start") is not None and rec.get("end") is not None:
                c["start"], c["end"] = rec["start"], rec["end"]


def _select(
    items: list[dict], ids: list[str] | str, min_confidence: float | None,
    thresholds: dict[str, float] | None = None,
) -> tuple[list[dict], list[str]]:
    floor = float(min_confidence or 0.0)
    if ids == "auto":  # never one the user undid
        chosen = [
            c for c in items
            if c.get("status") == "suggested" and not c.get("reverted")
            and float(c.get("confidence", 0)) >= max(
                floor, auto_threshold(c.get("kind", ""), bool(c.get("glossary")), thresholds)
            )
        ]
        return chosen, []
    if ids == "all":
        return [c for c in items if c.get("status") == "suggested"
                and float(c.get("confidence", 0)) >= floor], []
    wanted = list(dict.fromkeys(ids))
    by_id = {c["id"]: c for c in items}
    return [by_id[i] for i in wanted if i in by_id], [i for i in wanted if i not in by_id]


def _require_result(reel_id: str) -> dict:
    result = load_result(reel_id)
    if result is None:
        raise KeyError("no proofreading result for this reel")
    return result


def _clip_for(reel, projects: dict[str, Project], clip_id: str) -> Project | None:
    if reel is not None and clip_id not in reel.clip_ids:
        return None
    if clip_id not in projects:
        p = storage.load_project(clip_id)
        if p is None:
            return None
        projects[clip_id] = p
    return projects[clip_id]


def apply_corrections(
    reel_id: str,
    ids: list[str] | str,
    min_confidence: float | None = None,
    thresholds: dict[str, float] | None = None,
    among: Collection[str] | None = None,
) -> dict:
    """Write the chosen corrections into the clips. `ids` is a list, "all"
    (every suggested correction ≥ min_confidence) or "auto" (the rules of
    automatic mode); `among` limits the choice to these ids. A correction
    whose words changed since the analysis, or whose split/join is not
    possible, is skipped with a reason."""
    with LOCK:
        result = _require_result(reel_id)
        reel = storage.load_reel(reel_id)
        chosen, unknown = _select(result.get("corrections", []), ids, min_confidence, thresholds)
        if among is not None:
            among = set(among)
            chosen = [c for c in chosen if c["id"] in among]
        chosen.sort(key=lambda c: (c.get("clip_index", 0), c.get("start", 0)))
        skipped = [{"id": c["id"], "reason": "already applied"}
                   for c in chosen if c.get("status") == "applied"]
        ac = autoclean.load_result(reel_id)
        ac_changed = False
        projects: dict[str, Project] = {}
        dirty: set[str] = set()
        applied: list[str] = []
        corrections = result.get("corrections", [])
        seq = max((int(c.get("applied_seq") or 0) for c in corrections), default=0)
        for c in [c for c in chosen if c.get("status") != "applied"]:
            cid = c["id"]
            project = _clip_for(reel, projects, c["clip_id"])
            if project is None:
                skipped.append({"id": cid, "reason": "clip is no longer in the reel"})
                continue
            reason, edits = _apply_one(project, c, ac)
            if reason is not None:
                skipped.append({"id": cid, "reason": reason})
                continue
            if c["undo"]["mode"] == "rebuild":
                c["undo"]["under"] = _under(corrections, c, edits[0])
            ac_changed |= _follow(result, ac, edits, skip=c)
            seq += 1
            c["status"] = "applied"
            c.pop("reverted", None)
            c["applied_seq"] = seq  # the order of undo, latest first
            c["applied_at"] = time.time()
            applied.append(cid)
            dirty.add(project.id)
        for pid in dirty:
            storage.save_project(projects[pid])
        if ac_changed:
            autoclean.save_result(reel_id, ac)
        save_result(reel_id, result)
        return {"applied": applied, "skipped": skipped, "unknown": unknown}


def revert_corrections(reel_id: str, ids: list[str] | str) -> dict:
    """Undo applied corrections (`"all"`: every applied one, latest first):
    the words get back their exact previous texts, timings and count, and
    the correction is "suggested" again. A correction is not undone while
    one applied after it still sits on some of its words (the skip names it
    in `blocked_by`); asked for together, both are undone, the later first."""
    with LOCK:
        result = _require_result(reel_id)
        reel = storage.load_reel(reel_id)
        corrections = result.get("corrections", [])
        if ids == "all":
            chosen = [c for c in corrections if c.get("status") == "applied"]
            unknown: list[str] = []
        else:
            chosen, unknown = _select(corrections, ids, None)
        skipped = [{"id": c["id"], "reason": "not applied"}
                   for c in chosen if c.get("status") != "applied"]
        chosen = sorted((c for c in chosen if c.get("status") == "applied"),
                        key=_applied_order, reverse=True)
        ac = autoclean.load_result(reel_id)
        ac_changed = False
        projects: dict[str, Project] = {}
        dirty: set[str] = set()
        reverted: list[str] = []
        for c in chosen:
            project = _clip_for(reel, projects, c["clip_id"])
            if project is None:
                skipped.append({"id": c["id"], "reason": "clip is no longer in the reel"})
                continue
            later = _later_on_same_words(corrections, c)
            if later is not None:
                skipped.append({"id": c["id"], "reason": _LATER, "blocked_by": later["id"]})
                continue
            reason, edits = _revert_one(project, c, ac)
            if reason is not None:
                skipped.append({"id": c["id"], "reason": reason})
                continue
            ac_changed |= _follow(result, ac, edits, skip=c)
            under = (c.get("undo") or {}).get("under")
            if under and c["undo"].get("mode") == "rebuild":
                _restore_under(corrections, c, edits[0], under)
            c["status"] = "suggested"
            c["reverted"] = True  # automatic mode leaves it alone from now on
            c.pop("undo", None)
            c.pop("applied_seq", None)
            c.pop("applied_at", None)
            reverted.append(c["id"])
            dirty.add(project.id)
        for pid in dirty:
            storage.save_project(projects[pid])
        if ac_changed:
            autoclean.save_result(reel_id, ac)
        save_result(reel_id, result)
        return {"reverted": reverted, "skipped": skipped, "unknown": unknown}


def reject_corrections(reel_id: str, ids: list[str] | str) -> dict:
    """Mark corrections rejected (`"all"`: every one still suggested) and
    unclear spots dismissed (by id). Applied corrections keep their status:
    rejecting never changes words."""
    with LOCK:
        result = _require_result(reel_id)
        corrections = result.get("corrections", [])
        unclear = result.get("unclear", [])
        rejected: list[str] = []
        unknown: list[str] = []
        if ids == "all":
            chosen = [c for c in corrections if c.get("status") == "suggested"]
        else:
            chosen, rest = _select(corrections, ids, None)
            spots = {u["id"]: u for u in unclear}
            for i in rest:
                if i in spots:
                    spots[i]["status"] = "dismissed"
                    rejected.append(i)
                else:
                    unknown.append(i)
        for c in chosen:
            if c.get("status") != "applied":
                c["status"] = "rejected"
                rejected.append(c["id"])
        save_result(reel_id, result)
        return {"rejected": rejected, "unknown": unknown}
