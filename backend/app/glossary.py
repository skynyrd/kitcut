"""The user's own names and terms, with the spellings the speech recogniser
tends to produce for them.

Stored in `media/glossary.json`:

    {"terms": [{"term": "Final Cut Pro",
                "aliases": ["final kat pro", "faynıl kat"],
                "note": "editing app"}]}

Proofreading gives these spellings to the model as authoritative
(`prompt_block`), and `whisper_prompt` turns them into one line for the speech
recogniser's initial prompt.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

from pydantic import BaseModel, Field

from . import reeltext, storage

log = logging.getLogger("kitcut.glossary")

MAX_TERMS = 500
MAX_TERM_CHARS = 80
MAX_ALIASES = 20
MAX_NOTE_CHARS = 200
PROMPT_MAX_CHARS = 8000  # glossary text sent with each proofreading request

_LOCK = threading.Lock()


class GlossaryTerm(BaseModel):
    term: str
    aliases: list[str] = Field(default_factory=list)
    note: str = ""


class Glossary(BaseModel):
    terms: list[GlossaryTerm] = Field(default_factory=list)


class GlossaryError(ValueError):
    pass


def path() -> Path:
    return storage.MEDIA_DIR / "glossary.json"


# I, İ, ı and i are one letter in comparison keys: whether "ISPARTA" is
# "isparta" or "ısparta" cannot be told from the capitals, and the recogniser
# mixes them up. Only keys use this; terms are always shown as written.
_DOTLESS = str.maketrans({"I": "i", "İ": "i", "ı": "i"})


def key(text: str) -> str:
    """Comparison key: lower case with I/İ/ı/i as one letter, punctuation as
    spaces."""
    return " ".join(re.sub(r"[\W_]+", " ", str(text).translate(_DOTLESS).lower()).split())


def _clean(text: str, limit: int, what: str) -> str:
    out = " ".join(str(text).split())  # also removes newlines and tabs
    if any(ord(ch) < 32 for ch in out):
        raise GlossaryError(f"{what} contains control characters")
    if len(out) > limit:
        raise GlossaryError(f"{what} is longer than {limit} characters: {out[:30]}…")
    return out


def validate(g: Glossary) -> Glossary:
    """A cleaned copy: whitespace collapsed, empty and duplicate aliases
    dropped. Raises GlossaryError for an empty or duplicate term, an alias
    that belongs to two terms, or anything too long."""
    if len(g.terms) > MAX_TERMS:
        raise GlossaryError(f"at most {MAX_TERMS} terms")
    out: list[GlossaryTerm] = []
    owner: dict[str, str] = {}  # key → the term it belongs to
    for t in g.terms:
        term = _clean(t.term, MAX_TERM_CHARS, "term")
        if not key(term):
            raise GlossaryError("a term is empty")
        if key(term) in owner:
            raise GlossaryError(f"'{term}' is listed twice")
        owner[key(term)] = term
        aliases: list[str] = []
        for a in t.aliases:
            alias = _clean(a, MAX_TERM_CHARS, f"an alias of '{term}'")
            k = key(alias)
            if not k or k == key(term) or alias in aliases:
                continue
            if k in owner and owner[k] != term:
                raise GlossaryError(f"'{alias}' is given for both '{owner[k]}' and '{term}'")
            owner[k] = term
            aliases.append(alias)
        if len(aliases) > MAX_ALIASES:
            raise GlossaryError(f"at most {MAX_ALIASES} aliases per term ('{term}')")
        out.append(GlossaryTerm(term=term, aliases=aliases,
                                note=_clean(t.note, MAX_NOTE_CHARS, f"the note of '{term}'")))
    return Glossary(terms=out)


def load() -> Glossary:
    """The stored glossary; empty when missing or unreadable."""
    data = reeltext.read_json(path())
    if data is None:
        return Glossary()
    try:
        return validate(Glossary.model_validate(data))
    except Exception as exc:  # noqa: BLE001 - a broken file must not break proofreading
        log.warning("ignoring unreadable glossary: %s", exc)
        return Glossary()


def save(g: Glossary) -> Glossary:
    """Validate and store atomically. Returns what was stored."""
    clean = validate(g)
    with _LOCK:
        reeltext.write_json_atomic(path(), clean.model_dump())
    return clean


def find(g: Glossary, text: str) -> GlossaryTerm | None:
    """The term whose spelling occurs in `text` as whole words (a suffix after
    an apostrophe counts: "Final Cut Pro'da"), or None."""
    hay = f" {key(text)} "
    best: GlossaryTerm | None = None
    for t in g.terms:
        k = key(t.term)
        if k and f" {k} " in hay and (best is None or len(k) > len(key(best.term))):
            best = t
    return best


def known(g: Glossary, text: str) -> bool:
    """True when `text` is a term or an alias in the glossary."""
    k = key(text)
    return any(k == key(t.term) or k in {key(a) for a in t.aliases} for t in g.terms)


def prompt_block(g: Glossary, text: str = "", max_chars: int = PROMPT_MAX_CHARS) -> str:
    """The glossary for the model. When it does not fit in `max_chars`, terms
    whose spelling or alias occurs in `text` (the transcript being proofread)
    come first."""
    if not g.terms:
        return "GLOSSARY: empty"
    hay = f" {key(text)} "

    def present(t: GlossaryTerm) -> bool:
        return any(f" {key(x)} " in hay for x in [t.term, *t.aliases] if key(x))

    lines: list[str] = []
    for t in sorted(g.terms, key=lambda t: not present(t)):
        line = f"- {t.term}"
        if t.aliases:
            line += " (the recogniser may write: " + ", ".join(t.aliases) + ")"
        if t.note:
            line += f": {t.note}"
        lines.append(line)
    head = "GLOSSARY (correct spellings of the speaker's names and terms):"
    out = [head]
    size = len(head)
    for line in lines:
        if size + len(line) + 1 > max_chars:
            break
        out.append(line)
        size += len(line) + 1
    return "\n".join(out)


def whisper_prompt(max_chars: int = 200, g: Glossary | None = None) -> str:
    """One line of the glossary's terms ("Final Cut Pro, DaVinci Resolve."),
    meant as the speech recogniser's initial prompt so it spells them right.
    Aliases are left out (they are the wrong spellings). Terms are taken in
    glossary order; one that does not fit in what is left of `max_chars` is
    skipped (a shorter later one may still fit), none is cut in half.
    Empty when there is nothing to say."""
    g = load() if g is None else g
    picked: list[str] = []
    seen: set[str] = set()
    size = 0
    for t in g.terms:
        term = " ".join(t.term.split())
        k = key(term)
        if not k or k in seen:
            continue
        extra = len(term) + (2 if picked else 0)
        if size + extra + 1 > max_chars:  # +1 for the closing period
            continue
        picked.append(term)
        seen.add(k)
        size += extra
    return (", ".join(picked) + ".") if picked else ""
