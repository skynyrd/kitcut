"""Subtitles of a reel: settings, building, translation memory, files.

Everything lives in one sidecar next to the reel, `media/reels/<reel_id>.
subtitles.json` (no top-level "id"/"name", so it never reads as a reel;
`storage.list_reels` skips it and `storage.delete_reel` removes it with the
reel):

    settings     {"languages": [...] | null, "rules": {...}}  null = only
                 the language spoken in the transcript
    source       the cues in the spoken language: times, lines, word refs
    tracks       per configured language: the cues as shown (a translated
                 track reuses the source cues' times)
    memory       per target language: translations by memory key (below),
                 hand edits marked `edited`
    built_at, built_from, warnings, translation   what the last build used

Spoken language: the language of most subtitle words (each clip's
`Project.language`). A reel that mixes languages keeps every cue in the
language it was spoken: line-break rules follow each word's clip, and when
translating into a language, cues already spoken in it are copied as they
are. If no clip knows its language, the first configured language is taken.

Translation memory key: source and target language, the cue's text, and the
text of the neighbouring cues of the same sentence (up to two each way; a cue
that starts and ends with its sentence has none), plus the glossary entries
that occur there. A cue's translation depends on the rest of its sentence
(word order moves between cues), so an edit anywhere in a sentence
re-translates the cues of that sentence and nothing else. Cues that share a
key (a short "Evet." on its own, a sentence said twice) are asked for once
and all show that one text, so a rebuild cannot swap their texts; a hand
edit of one is the text of all. Rule changes that keep a cue's text and
sentence reuse the translation (it is wrapped and checked again); a build
with `retranslate` asks Claude again instead. Hand edits are never
overwritten: a rebuild uses the edited text while the key matches, and when
the spoken text of that cue changed, the cue that now holds most of its
words keeps the edit, flagged `source_changed` so the user can check it.

Out-of-date check (cheap): each clip's fingerprint is a hash of what the
subtitles depend on (words with flags and times, cuts, window, frame rate,
timecode, language); the sidecar keeps it with the project file's size and
mtime. A GET stats the project files and only re-reads (and re-hashes) a clip
whose file changed, so saving unrelated data (a VAD cache, say) does not mark
the subtitles out of date. Clip order, settings and the glossary are compared
too, and, when the caller passes the current one, the tag of the timeline
the subtitles were timed on (`subtitles.Timeline`, e.g. from an edit plan).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from . import llm, storage
from . import subtitle_translate as tr
from .models import Project
from .subtitles import (
    Cue,
    CueRules,
    Timeline,
    build_cues,
    ends_sentence,
    fits,
    output_words,
    pieces_from_cuts,
    reading_end,
    retime_cues,
    sequence_frame,
    to_srt,
    to_vtt,
    words_by_ref,
    wrap,
)

log = logging.getLogger("kitcut.subtitles")

VERSION = 1
MAX_LANGUAGES = 4
MEMORY_KEEP = 4000  # unused, unedited memory entries kept per language (undo-friendly)
INHERIT_SHARE = 0.5  # a changed cue keeps a hand edit holding this share of its words

ProgressFn = Callable[[float, str], None]

_LOCK = threading.RLock()


class SubtitleError(ValueError):
    """A request that cannot be done; the message is for the user."""


class SpokenLanguageEdit(SubtitleError):
    pass


class Cancelled(RuntimeError):
    pass


# ---- sidecar -------------------------------------------------------------------------------


def sidecar_path(reel_id: str) -> Path:
    return storage.reel_json_path(reel_id).with_name(f"{reel_id}.subtitles.json")


def _empty() -> dict:
    return {
        "version": VERSION,
        "settings": {"languages": None, "rules": {}},
        "source": None,
        "tracks": {},
        "memory": {},
        "built_at": None,
        "built_from": None,
        "warnings": [],
        "translation": {},
    }


def load(reel_id: str) -> dict:
    """The sidecar (an empty one when missing or unreadable)."""
    path = sidecar_path(reel_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _empty()
    except Exception as exc:  # noqa: BLE001 - a broken sidecar must not break the reel
        log.warning("subtitles sidecar %s unreadable (%s); starting fresh", path, exc)
        return _empty()
    if not isinstance(data, dict):
        return _empty()
    base = _empty()
    base.update({k: v for k, v in data.items() if k in base})
    if not isinstance(base["settings"], dict):
        base["settings"] = _empty()["settings"]
    if not isinstance(base["memory"], dict):
        base["memory"] = {}
    if not isinstance(base["tracks"], dict):
        base["tracks"] = {}
    return base


def save(reel_id: str, data: dict) -> None:
    for k in ("id", "name"):
        data.pop(k, None)
    path = sidecar_path(reel_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


# ---- settings --------------------------------------------------------------------------------


def _load_clips(reel_id: str) -> list[Project]:
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise SubtitleError(f"reel {reel_id} not found")
    return [p for cid in reel.clip_ids if (p := storage.load_project(cid)) is not None]


def spoken_language(clips: list[Project], settings: dict | None = None) -> str:
    """The language most subtitle words are spoken in (by clip language)."""
    counts: dict[str, int] = {}
    for p in clips:
        lang = (p.language or "").lower()
        if not lang:
            continue
        n = sum(1 for s in p.segments for w in s.words if not w.removed and not w.hidden)
        counts[lang] = counts.get(lang, 0) + max(n, 1)
    if counts:
        return max(sorted(counts), key=lambda k: counts[k])
    langs = (settings or {}).get("languages") or []
    return langs[0] if langs else "en"


def validate_languages(languages: Any) -> list[str]:
    if not isinstance(languages, list) or not languages:
        raise SubtitleError("languages must be a non-empty list, e.g. [\"tr\", \"en\"]")
    out: list[str] = []
    for code in languages:
        if not isinstance(code, str) or code.strip().lower() not in tr.LANG_NAMES:
            known = ", ".join(sorted(tr.LANG_NAMES))
            raise SubtitleError(f"unknown subtitle language {code!r} (known: {known})")
        c = code.strip().lower()
        if c in out:
            raise SubtitleError(f"language {c!r} is listed twice")
        out.append(c)
    if len(out) > MAX_LANGUAGES:
        raise SubtitleError(f"at most {MAX_LANGUAGES} subtitle languages")
    return out


def effective_settings(data: dict, spoken: str) -> dict:
    s = data.get("settings") or {}
    langs = s.get("languages") or [spoken]
    rules = CueRules.from_dict(s.get("rules") or {})
    return {"languages": list(langs), "rules": rules.to_dict(), "languages_auto": not s.get("languages")}


def update_settings(reel_id: str, languages: Any = None, rules: Any = None, reset_rules: bool = False,
                    auto_languages: bool = False) -> dict:
    """Change the stored settings (partial). `auto_languages` goes back to
    the spoken language only, whatever it is. Raises SubtitleError on bad
    input."""
    if storage.load_reel(reel_id) is None:
        raise SubtitleError(f"reel {reel_id} not found")
    if auto_languages and languages is not None:
        raise SubtitleError("give either languages or auto_languages, not both")
    with _LOCK:
        data = load(reel_id)
        s = data["settings"]
        if auto_languages:
            s["languages"] = None
        elif languages is not None:
            s["languages"] = validate_languages(languages)
        if reset_rules:
            s["rules"] = {}
        if rules is not None:
            if not isinstance(rules, dict):
                raise SubtitleError("rules must be an object")
            try:
                merged = CueRules.from_dict(rules, CueRules.from_dict(s.get("rules") or {}))
            except ValueError as exc:
                raise SubtitleError(str(exc)) from None
            defaults = CueRules().to_dict()
            s["rules"] = {k: v for k, v in merged.to_dict().items() if v != defaults[k]}
        save(reel_id, data)
        return s


def _settings_hash(settings: dict) -> str:
    raw = json.dumps({"languages": settings["languages"], "rules": settings["rules"]}, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _glossary_hash(glossary: list[tr.GlossaryTerm]) -> str:
    raw = json.dumps([g.to_dict() for g in glossary], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


# ---- fingerprints ------------------------------------------------------------------------------


def clip_fingerprint(p: Project) -> str:
    """Hash of everything the subtitles of a clip depend on."""
    payload = {
        "window": [p.src_in, p.src_out],
        "duration": p.duration,
        "fps": p.fps,
        "tc": p.start_tc,
        "frames": p.nb_frames,
        "lang": p.language,
        "cuts": [[c.start, c.end] for c in p.cuts],
        "words": [[w.text, w.start, w.end, w.removed, w.hidden] for s in p.segments for w in s.words],
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _stat(clip_id: str) -> list[int] | None:
    try:
        st = os.stat(storage.project_json_path(clip_id))
    except OSError:
        return None
    return [st.st_mtime_ns, st.st_size]


_FP_CACHE: dict[str, tuple[list[int], str]] = {}  # clip id -> (stat, fingerprint)


def _current_fp(clip_id: str, stored: dict) -> str | None:
    """The clip's fingerprint now, re-reading the project only when its file
    changed since it was last hashed."""
    st = _stat(clip_id)
    if st is None:
        return None
    ref = stored.get(clip_id)
    if ref and ref.get("stat") == st:
        return ref.get("fp")
    cached = _FP_CACHE.get(clip_id)
    if cached and cached[0] == st:
        return cached[1]
    p = storage.load_project(clip_id)
    if p is None:
        return None
    fp = clip_fingerprint(p)
    _FP_CACHE[clip_id] = (st, fp)
    return fp


def out_of_date(reel_id: str, data: dict | None = None, timeline_tag: str | None = None) -> dict | None:
    """None before the first build; else {"stale": bool, "reasons": [...]}.
    `timeline_tag` is the tag of the timeline the finished video has now
    (see `subtitles.Timeline`); without it the layout is not compared."""
    data = data if data is not None else load(reel_id)
    built = data.get("built_from")
    if not built or data.get("source") is None:
        return None
    reel = storage.load_reel(reel_id)
    if reel is None:
        return {"stale": True, "reasons": ["the reel no longer exists"]}
    reasons: list[str] = []
    stored = {c["id"]: c for c in built.get("clips", [])}
    present = [cid for cid in reel.clip_ids if storage.project_json_path(cid).exists()]
    if present != [c["id"] for c in built.get("clips", [])]:
        reasons.append("videos were added, removed or reordered")
    changed = []
    for cid in present:
        ref = stored.get(cid)
        if ref is None:
            continue
        if _current_fp(cid, stored) != ref.get("fp"):
            changed.append(ref.get("name") or cid)
    if changed:
        reasons.append("the transcript or the cuts changed in: " + ", ".join(changed))
    if timeline_tag is not None and timeline_tag != built.get("timeline"):
        reasons.append("the edit changed")
    spoken = (data.get("source") or {}).get("lang") or "en"
    settings = effective_settings(data, spoken)
    if _settings_hash(settings) != built.get("settings"):
        reasons.append("the subtitle settings changed")
    if any(lang != spoken for lang in settings["languages"]):
        if _glossary_hash(tr.load_glossary()) != built.get("glossary"):
            reasons.append("the glossary changed")
    return {"stale": bool(reasons), "reasons": reasons}


# ---- memory ------------------------------------------------------------------------------------------


def memory_key(cues: list[dict], i: int, src_lang: str, tgt_lang: str, glossary: list[tr.GlossaryTerm]) -> str:
    """See the module docstring."""
    prev: list[str] = []
    j = i - 1
    while j >= 0 and len(prev) < 2 and not ends_sentence(cues[j]["text"]):
        prev.insert(0, cues[j]["text"])
        j -= 1
    nxt: list[str] = []
    j = i
    while j + 1 < len(cues) and len(nxt) < 2 and not ends_sentence(cues[j]["text"]):
        nxt.append(cues[j + 1]["text"])
        j += 1
    text = cues[i]["text"]
    terms = tr.relevant_terms(glossary, " ".join(prev + [text] + nxt))
    raw = json.dumps(
        [src_lang, tgt_lang, prev, text, nxt, [t.to_dict() for t in terms]], ensure_ascii=False
    )
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _inherit_edits(
    cues: list[dict], todo: list[int], mem: dict, current_keys: set[str]
) -> dict[int, tuple[str, str]]:
    """Hand edits whose cue changed: the cue holding at least INHERIT_SHARE of
    an edited entry's words keeps its text. Returns index -> (key, text)."""
    edits = [
        (k, e) for k, e in mem.items()
        if e.get("edited") and k not in current_keys and e.get("refs")
    ]
    if not edits:
        return {}
    out: dict[int, tuple[str, str]] = {}
    claimed: set[str] = set()
    for i in todo:
        refs = set(cues[i].get("refs") or [])
        if not refs:
            continue
        best: tuple[float, str, dict] | None = None
        for k, e in edits:
            if k in claimed:
                continue
            er = set(e["refs"])
            share = len(er & refs) / len(er)
            if share >= INHERIT_SHARE and (best is None or share > best[0]):
                best = (share, k, e)
        if best is not None:
            claimed.add(best[1])
            out[i] = (best[1], best[2]["text"])
    return out


def _prune(mem: dict, used: set[str]) -> dict:
    keep = {k: e for k, e in mem.items() if e.get("edited") or k in used}
    rest = sorted(
        ((k, e) for k, e in mem.items() if k not in keep), key=lambda ke: -float(ke[1].get("at") or 0)
    )
    keep.update(rest[:MEMORY_KEEP])
    return keep


# ---- tracks -----------------------------------------------------------------------------------------


def _cue_flags(text: str, lines: list[str], start: float, end: float, rules: CueRules) -> list[str]:
    flags = []
    if not fits(lines, rules):
        flags.append("too_long")
    dur = end - start
    if dur > 0 and len(text) / dur > rules.max_cps + 0.5:
        flags.append("fast")
    return flags


def _translated_cue(src: dict, text: str | None, lang: str, rules: CueRules, origin: str | None,
                    extra: list[str] | None = None, key: str | None = None) -> dict:
    out = {
        "id": src["id"],
        "start": src["start"],
        "end": src["end"],
        "lines": [],
        "text": "",
        "lang": lang,
        "source_text": src["text"],
        "origin": origin,
        "key": key,
        "flags": [],
    }
    if not text:
        out["flags"] = ["untranslated"]
        return out
    lines = wrap(text, rules, lang)
    end = reading_end(src["start"], src.get("slot_end", src["end"]), src["end"], len(text), rules)
    out.update(lines=lines, text=" ".join(lines), end=round(end, 4))
    flags = _cue_flags(out["text"], lines, src["start"], end, rules)
    for f in extra or []:
        if f not in flags and f not in ("untranslated", "fast", "too_long"):
            flags.append(f)
    out["flags"] = flags
    return out


def track_counts(track: dict) -> dict:
    cues = track.get("cues") or []
    by_flag: dict[str, int] = {}
    for c in cues:
        for f in c.get("flags") or []:
            by_flag[f] = by_flag.get(f, 0) + 1
    return {
        "cues": sum(1 for c in cues if c.get("text")),
        "flagged": sum(1 for c in cues if c.get("flags")),
        "flags": by_flag,
        "edited": sum(1 for c in cues if c.get("origin") == "edited"),
        "untranslated": by_flag.get("untranslated", 0),
    }


# ---- build ---------------------------------------------------------------------------------------------


def build_reel_subtitles(
    reel_id: str,
    *,
    translate: bool = True,
    retranslate: bool = False,
    timeline: Timeline | None = None,
    progress: ProgressFn | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Build the cues of the reel in the finished video's time and the track
    of every configured language (translating with Claude what the memory
    does not have), and store them. Works without Claude for the spoken
    language; a wanted translation Claude cannot make is reported in the
    warnings (cues from the memory are still used). Returns a summary. (A
    finished video laid out a little differently from the one they are built
    for takes the stored ones with other times: `retimed`.)

    `retranslate` asks Claude again for every cue: machine translations in
    the memory are not used (except for a cue Claude then fails on, which
    keeps its earlier text); hand edits stay as they are. It has no effect
    when `translate` is off. `timeline` gives the finished video's layout
    (e.g. from an edit plan); by default it is the cut list's
    (`pieces_from_cuts`). Its tag is stored with the build.

    Cues with the same memory key (same text in the same sentence context)
    are translated once and all show that one text."""
    progress = progress or (lambda v, m="": None)
    cancelled = is_cancelled or (lambda: False)
    retranslate = retranslate and translate

    def check() -> None:
        if cancelled():
            raise Cancelled("subtitle build cancelled")

    check()
    progress(0.02, "reading transcripts")
    reel = storage.load_reel(reel_id)
    if reel is None:
        raise SubtitleError(f"reel {reel_id} not found")
    clips = [(p, storage.find_source(p.id)) for cid in reel.clip_ids if (p := storage.load_project(cid)) is not None]
    data = load(reel_id)
    spoken = spoken_language([p for p, _ in clips], data.get("settings"))
    settings = effective_settings(data, spoken)
    rules = CueRules.from_dict(settings["rules"])
    languages = settings["languages"]
    targets = [lg for lg in languages if lg != spoken]

    progress(0.05, "placing words on the finished timeline")
    if timeline is not None:
        pieces, seq_fd = list(timeline.pieces), tuple(timeline.frame)
    else:
        pieces, seq_fd = pieces_from_cuts(clips), sequence_frame(clips)
    frame_s = seq_fd[0] / seq_fd[1]
    words = output_words(clips, pieces)
    cues = build_cues(
        words, rules, spoken, frame_s=frame_s, timeline_end=pieces[-1].out_end if pieces else None
    )
    check()
    source = [c.to_dict() for c in cues]
    warnings: list[str] = []
    if not words:
        warnings.append("No subtitle words: transcribe the videos first (or nothing is left after the cuts).")

    glossary = tr.load_glossary() if targets else []
    tracks: dict[str, dict] = {}
    new_mem: dict[str, dict[str, dict]] = {}
    used_keys: dict[str, set[str]] = {}
    translation: dict[str, dict] = {}
    now = time.time()
    for t_idx, lang in enumerate(languages):
        if lang == spoken:
            tracks[lang] = {"lang": lang, "kind": "spoken", "cues": [
                {k: c[k] for k in ("id", "start", "end", "lines", "text", "lang", "flags")} for c in source
            ]}
            continue
        mem = (data.get("memory") or {}).get(lang) or {}
        keys = [memory_key(source, i, source[i]["lang"] or spoken, lang, glossary) for i in range(len(source))]
        used_keys[lang] = set(keys)
        group: dict[str, list[int]] = {}
        for i, k in enumerate(keys):
            group.setdefault(k, []).append(i)
        known: dict[int, str] = {}
        origin: dict[int, str] = {}
        extra: dict[int, list[str]] = {}
        for i, k in enumerate(keys):
            e = mem.get(k)
            if e and e.get("text") and (e.get("edited") or not retranslate):
                known[i] = e["text"]
                origin[i] = "edited" if e.get("edited") else "memory"
                if e.get("flags"):
                    extra[i] = list(e["flags"])
        todo = [i for i in range(len(source)) if i not in known and (source[i]["lang"] or spoken) != lang]
        # the first cue of every key stands for all cues with that key
        todo_set = set(todo)
        reps = [i for i in todo if next(j for j in group[keys[i]] if j in todo_set) == i]
        fresh: dict[str, dict] = {}
        for i, (old_key, text) in _inherit_edits(source, reps, mem, set(keys)).items():
            for j in group[keys[i]]:
                known[j], origin[j], extra[j] = text, "edited", ["source_changed"]
            fresh[keys[i]] = {
                "text": text, "edited": True, "flags": ["source_changed"], "src": source[i]["text"],
                "refs": source[i]["refs"], "machine": mem[old_key].get("machine"), "from": old_key, "at": now,
            }
        todo = [i for i in todo if i not in known]
        reps = [i for i in reps if i not in known]
        info: dict[str, Any] = {"requested": len(reps), "from_memory": len(known), "used": False}
        texts: list[str | None] = [known.get(i) for i in range(len(source))]
        name = tr.lang_name(lang)
        unavailable: str | None = None  # why Claude could not be asked
        asked = False
        if reps and translate:
            unavailable = llm.problem()
            if unavailable is not None:
                info["error"] = unavailable
            else:
                lo, hi = 0.1 + 0.85 * t_idx / len(languages), 0.1 + 0.85 * (t_idx + 1) / len(languages)

                def sub(v: float, m: str = "", lo=lo, hi=hi) -> None:
                    progress(lo + (hi - lo) * v, m)

                try:
                    res = tr.translate_cues(
                        source, spoken, lang, glossary=glossary, known=known, rules=rules,
                        is_cancelled=cancelled, progress=sub, only=reps,
                    )
                except llm.LLMUnavailable as exc:
                    unavailable = str(exc).rstrip(".")
                    info["error"] = str(exc)
                    res = None
                except tr.Cancelled as exc:
                    _save_partial_memory(reel_id, lang, exc.partial, reps, source, keys, now)
                    raise Cancelled("subtitle build cancelled") from None
                if res is not None:
                    asked = True
                    info.update(res.info)
                    info["requested"] = len(reps)
                    info["from_memory"] = len(known)
                    for i in reps:
                        text = res.texts[i]
                        if not text:
                            continue
                        for j in group[keys[i]]:
                            if j not in known:
                                texts[j], origin[j] = text, "claude"
                        fresh[keys[i]] = {
                            "text": text, "edited": False, "src": source[i]["text"],
                            "refs": source[i]["refs"], "at": now,
                        }
        if retranslate:
            # a cue Claude could not translate again keeps its earlier translation
            kept = 0
            for i in todo:
                e = mem.get(keys[i])
                if texts[i] is None and e and e.get("text"):
                    texts[i], origin[i] = e["text"], "memory"
                    kept += 1
            if kept:
                warnings.append(f"{kept} {name} cues kept their earlier translation (not translated again).")
        left = sum(1 for i in todo if texts[i] is None)
        if left and not translate:
            warnings.append(f"{left} {name} cues were not translated (translation was turned off for this build).")
        elif left and unavailable is not None:
            warnings.append(
                f"{name} subtitles need Claude, which is not available: {unavailable}. "
                f"{left} cues are not translated; build again once Claude works."
            )
        elif left and asked:
            warnings.append(
                f"{left} {name} cues could not be translated ({info.get('error') or 'no valid answer'}); "
                "build again to retry them."
            )
        for i in range(len(source)):
            if texts[i] is None and (source[i]["lang"] or spoken) == lang:
                texts[i], origin[i] = source[i]["text"], "same_language"
        cues_out = [
            _translated_cue(source[i], texts[i], lang, rules, origin.get(i), extra.get(i, []), keys[i])
            for i in range(len(source))
        ]
        tracks[lang] = {"lang": lang, "kind": "translation", "source_lang": spoken, "cues": cues_out}
        new_mem[lang] = fresh
        translation[lang] = info
        check()

    progress(0.97, "saving")
    fps = {p.id: clip_fingerprint(p) for p, _ in clips}
    with _LOCK:
        current = load(reel_id)
        memory = current.get("memory") or {}
        for lang in set(new_mem) | set(memory):
            mem = dict(memory.get(lang) or {})
            for k, e in new_mem.get(lang, {}).items():
                if mem.get(k, {}).get("edited") and not e.get("edited"):
                    continue  # edited by hand while this build ran: the edit wins
                mem[k] = e
            for k in used_keys.get(lang, ()):
                if k in mem:
                    mem[k]["at"] = now
            memory[lang] = _prune(mem, used_keys.get(lang, set()))
        # hand edits made while the build ran win in the new tracks too
        for lang, track in tracks.items():
            if track["kind"] != "translation":
                continue
            mem = memory.get(lang) or {}
            for i, c in enumerate(track["cues"]):
                e = mem.get(c.get("key"))
                if e and e.get("edited") and c.get("text") != e.get("text") and c.get("origin") != "same_language":
                    track["cues"][i] = _translated_cue(
                        source[i], e["text"], lang, rules, "edited", e.get("flags") or [], c.get("key")
                    )
        built_clips = []
        for p, _ in clips:
            on_disk = storage.load_project(p.id)
            same = on_disk is not None and clip_fingerprint(on_disk) == fps[p.id]
            built_clips.append({"id": p.id, "name": p.name, "fp": fps[p.id], "stat": _stat(p.id) if same else None})
        current.update(
            source={"lang": spoken, "frame": list(seq_fd), "cues": source},
            tracks=tracks,
            memory=memory,
            built_at=now,
            built_from={
                "clips": built_clips,
                "settings": _settings_hash(settings),
                "glossary": _glossary_hash(glossary) if targets else None,
                "timeline": timeline.tag if timeline is not None else None,
            },
            warnings=warnings,
            translation=translation,
        )
        save(reel_id, current)
    summary = {
        "spoken": spoken,
        "languages": languages,
        "cues": len(source),
        "tracks": {lang: track_counts(t) for lang, t in tracks.items()},
        "translation": {lang: {k: v for k, v in i.items() if k in ("requested", "from_memory", "translated", "calls", "error")}
                        for lang, i in translation.items()},
        "warnings": warnings,
    }
    progress(1.0, f"{len(source)} cues" + (f"; {len(warnings)} warning(s)" if warnings else ""))
    return summary


def _save_partial_memory(reel_id: str, lang: str, partial: tr.TranslationResult | None,
                         todo: list[int], source: list[dict], keys: list[str], now: float) -> None:
    """Keep what a cancelled build already translated, so the next build does
    not ask again."""
    if partial is None:
        return
    with _LOCK:
        data = load(reel_id)
        mem = data["memory"].setdefault(lang, {})
        for i in todo:
            text = partial.texts[i]
            if text and not mem.get(keys[i], {}).get("edited"):
                mem[keys[i]] = {"text": text, "edited": False, "src": source[i]["text"],
                                "refs": source[i]["refs"], "at": now}
        save(reel_id, data)


def make_work(reel_id: str, translate: bool = True, retranslate: bool = False,
              timeline: Timeline | None = None):
    """A `jobs.run` work function (progress, is_cancelled) -> summary, for the
    build endpoint and for a pipeline that builds subtitles after its other
    steps (see `build_reel_subtitles` for the options)."""

    def work(progress: ProgressFn, is_cancelled: Callable[[], bool]) -> dict:
        return build_reel_subtitles(reel_id, translate=translate, retranslate=retranslate, timeline=timeline,
                                    progress=progress, is_cancelled=is_cancelled)

    return work


# ---- edits ----------------------------------------------------------------------------------------------


def edit_cue(reel_id: str, lang: str, cue_id: str, text: str | None, reset: bool = False) -> dict:
    """Set the text of a translated cue by hand (remembered as an edit that
    rebuilds never overwrite), or with `reset` go back to the machine
    translation. Other cues with the same memory key (same text in the same
    sentence context) change with it. The spoken language comes from the
    transcript and cannot be edited here."""
    with _LOCK:
        data = load(reel_id)
        source = data.get("source")
        if not source:
            raise KeyError("no subtitles built for this reel yet")
        spoken = source["lang"]
        if lang == spoken:
            raise SpokenLanguageEdit(
                f"The {tr.lang_name(lang)} subtitles come from the transcript. "
                "Correct the words in the transcript, then build the subtitles again."
            )
        track = data["tracks"].get(lang)
        if not track:
            raise KeyError(f"no {tr.lang_name(lang)} subtitles built")
        idx = next((i for i, c in enumerate(track["cues"]) if c["id"] == cue_id), None)
        if idx is None:
            raise KeyError(f"cue {cue_id} not found")
        cue = track["cues"][idx]
        src = source["cues"][idx]
        if cue.get("origin") == "same_language":
            raise SpokenLanguageEdit(
                f"This cue is spoken in {tr.lang_name(lang)} and comes from the transcript. "
                "Correct the words in the transcript instead."
            )
        rules = CueRules.from_dict(effective_settings(data, spoken)["rules"])
        mem = data["memory"].setdefault(lang, {})
        key = cue.get("key")
        entry = dict(mem.get(key) or {})
        now = time.time()
        if reset:
            machine = entry.get("machine") or (None if entry.get("edited") else entry.get("text"))
            if not machine:
                mem.pop(key, None)
                new_text, new_origin = None, None
            else:
                mem[key] = {"text": machine, "edited": False, "src": src["text"], "refs": src["refs"], "at": now}
                new_text, new_origin = machine, "memory"
        else:
            new_text = " ".join((text or "").split())
            if not new_text:
                raise SubtitleError("The subtitle text cannot be empty.")
            machine = entry.get("machine") or (entry.get("text") if not entry.get("edited") else None)
            mem[key] = {"text": new_text, "edited": True, "machine": machine, "src": src["text"],
                        "refs": src["refs"], "at": now}
            new_origin = "edited"
        for j, c in enumerate(track["cues"]):
            if j == idx or (key is not None and c.get("key") == key and c.get("origin") != "same_language"):
                track["cues"][j] = _translated_cue(source["cues"][j], new_text, lang, rules, new_origin, [], key)
        save(reel_id, data)
        return track["cues"][idx]


# ---- reading ----------------------------------------------------------------------------------------------


def cue_words(cue: dict) -> list[list]:
    """The words of a source cue in order, as [clip_id, seg_id, word_idx]: the
    ids `PUT /api/projects/{clip_id}/word-text` takes, so the UI can correct a
    word of the spoken subtitles in the transcript. Refs that cannot be read
    are left out."""
    out: list[list] = []
    for ref in cue.get("refs") or []:
        try:
            cid, seg, idx = str(ref).rsplit(":", 2)
            out.append([cid, int(seg), int(idx)])
        except ValueError:
            continue
    return out


def retimed(data: dict, clips: list[Project], timeline: Timeline) -> dict:
    """The built subtitles `data` (as `load` gives them, up to date for the
    timeline they were built on) timed on another layout of the same edit, as
    {"source", "tracks"}: the clips' own sound in Final Cut puts every cut on
    a whole frame, so its pieces start and end a few frames elsewhere.

    The cues stay what they are: the same cues with the same lines, texts,
    translations, hand edits and flags; nothing is grouped, wrapped or
    translated again and nothing is stored. Only their times change: every
    source cue is timed where its words lie on `timeline`, by the rules of
    the build (`subtitles.retime_cues`); a track's cue starts with its source
    cue and ends with it, or, translated, where a build ends it
    (`_translated_cue`)."""
    source = data.get("source")
    if not source:
        return {"source": source, "tracks": data.get("tracks") or {}}
    rules = CueRules.from_dict(effective_settings(data, source.get("lang") or "en")["rules"])
    pieces = list(timeline.pieces)
    cues = source.get("cues") or []
    words = words_by_ref(clips, pieces, [r for c in cues for r in c.get("refs") or []])
    timed = retime_cues(cues, words, rules, frame_s=timeline.frame[0] / timeline.frame[1],
                        timeline_end=pieces[-1].out_end if pieces else None)
    src = [{**c, "start": round(m.start, 4), "end": round(m.end, 4), "slot_end": round(m.slot_end, 4)}
           for c, m in zip(cues, timed)]
    by_id = {c["id"]: c for c in src}
    tracks = {}
    for lang, track in (data.get("tracks") or {}).items():
        out = []
        for c in track.get("cues") or []:
            s = by_id.get(c.get("id"))
            if s is None:  # (not a cue of this build: never written so)
                out.append(dict(c))
                continue
            end = s["end"]
            if track.get("kind") != "spoken" and c.get("text"):
                end = round(reading_end(s["start"], s["slot_end"], s["end"], len(c["text"]), rules), 4)
            out.append({**c, "start": s["start"], "end": end})
        tracks[lang] = {**track, "cues": out}
    return {"source": {**source, "frame": list(timeline.frame), "cues": src}, "tracks": tracks}


def payload(reel_id: str, timeline_tag: str | None = None) -> dict:
    """Everything the UI needs (no memory). `timeline_tag`: see `out_of_date`.

    Each cue of the spoken-language track names its words (`words`, see
    `cue_words`). They come from the source cues' refs, which every build has
    stored, so a sidecar written before cues carried `words` reads the same;
    a cue without refs gets an empty list."""
    data = load(reel_id)
    clips = _load_clips(reel_id)
    spoken_now = spoken_language(clips, data.get("settings"))
    built_spoken = (data.get("source") or {}).get("lang")
    settings = effective_settings(data, built_spoken or spoken_now)
    words = {c.get("id"): cue_words(c) for c in (data.get("source") or {}).get("cues") or []}
    tracks = {}
    for lang, t in (data.get("tracks") or {}).items():
        cues = [{k: v for k, v in c.items() if k not in ("key",)} for c in t.get("cues") or []]
        if t.get("kind") == "spoken":
            for c in cues:
                c["words"] = words.get(c.get("id"), [])
        tracks[lang] = {
            "lang": lang,
            "name": tr.lang_name(lang),
            "kind": t.get("kind"),
            "cues": cues,
            "counts": track_counts(t),
        }
    counts = {
        "cues": len((data.get("source") or {}).get("cues") or []),
        "flagged": sum(t["counts"]["flagged"] for t in tracks.values()),
        "untranslated": sum(t["counts"]["untranslated"] for t in tracks.values()),
        "edited": sum(t["counts"]["edited"] for t in tracks.values()),
    }
    return {
        "reel_id": reel_id,
        "settings": settings,
        "spoken": spoken_now,
        "built": data.get("source") is not None,
        "built_at": data.get("built_at"),
        "built_spoken": built_spoken,
        "tracks": tracks,
        "counts": counts,
        "out_of_date": out_of_date(reel_id, data, timeline_tag),
        "warnings": data.get("warnings") or [],
        "translation": data.get("translation") or {},
        "frame": (data.get("source") or {}).get("frame"),
    }


def subtitle_file(reel_id: str, lang: str, fmt: str) -> str:
    """SRT or VTT text of a built track. Raises KeyError when not built."""
    data = load(reel_id)
    track = (data.get("tracks") or {}).get(lang)
    if not track:
        raise KeyError(f"no {tr.lang_name(lang)} subtitles built for this reel")
    return to_srt(track["cues"]) if fmt == "srt" else to_vtt(track["cues"])


__all__ = [
    "Cue",
    "build_reel_subtitles",
    "make_work",
    "edit_cue",
    "payload",
    "retimed",
    "subtitle_file",
    "update_settings",
    "out_of_date",
]
