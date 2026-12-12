"""Translation of subtitle cues (app/subtitle_translate.py) against the stub
CLI: chunking with read-only context, strict validation of the answers,
the one retry for misfits and missing cues, the glossary, cancelling, and
Claude being unavailable. Never reaches the real `claude` CLI."""

from __future__ import annotations

import json
import threading

import pytest

from app import glossary, llm
from app import subtitle_translate as tr
from app.subtitles import CueRules
from tests import stub_claude

# The stub's answer for translation requests (KITCUT_STUB_SCRIPT): one item
# per numbered cue, "EN " + the source text cut to the cue's max, with
# misbehaviour chosen by SUBS_MODE.
ANSWER = r'''
import os, re

CUE = re.compile(r'^\[(\d+)\] \(max (\d+)\)(?: too long \(yours had \d+ characters: ".*?"\))? (.*)$', re.M)


def answer(stdin, args):
    mode = os.environ.get("SUBS_MODE", "ok")
    retry = stdin.startswith("Some translations")
    items = []
    for m in CUE.finditer(stdin):
        n, most, text = int(m.group(1)), int(m.group(2)), m.group(3)
        t = ("EN " + text)[:most]
        if mode == "long" or (mode == "long_once" and not retry):
            t = "This translation is much too long for one subtitle cue, " * 2 + text
        if mode == "long_once_then_longer":
            t = "This translation is much too long for one subtitle cue, " * (3 if retry else 2)
        if mode == "alt":  # another wording than "ok" gives
            t = ("ALT " + text)[:most]
        if mode == "numbered":  # tells apart answers to different requests and numbers
            t = ("EN " + text)[: max(1, most - 8)] + f" #{os.getpid() % 1000}-{n}"
        items.append({"n": n, "text": t})
    if mode == "junk":
        return {"translations": [{"n": 999, "text": "x"}, {"n": "one", "text": "y"}, "nonsense",
                                 {"n": 1.5, "text": "z"}, {"n": True, "text": "w"}]}
    if mode == "no_list":
        return {"answer": "I translated it for you."}
    if mode == "empty":
        return {"translations": [{"n": i["n"], "text": "  "} for i in items]}
    if mode == "missing_first" and not retry:
        items = items[1:]
    if mode == "dupes" and not retry:
        items = items + [{"n": items[0]["n"], "text": "other"}]
    if mode == "quoted":
        items = [{"n": i["n"], "text": '"' + i["text"][: max(1, len(i["text"]) - 2)] + '"'} for i in items]
    return {"translations": items}
'''


@pytest.fixture(autouse=True)
def never_real_claude(monkeypatch):
    stub_claude.clean_env(monkeypatch)
    monkeypatch.setenv("KITCUT_LLM", "off")
    monkeypatch.setattr(llm, "_status_cache", None)


@pytest.fixture
def stub(tmp_path, monkeypatch):
    stub_claude.clean_env(monkeypatch)
    exe = stub_claude.install(tmp_path)
    script = tmp_path / "answer.py"
    script.write_text(ANSWER, encoding="utf-8")
    monkeypatch.setenv("KITCUT_CLAUDE_BIN", str(exe))
    monkeypatch.setenv("KITCUT_STUB_MODE", "ok")
    monkeypatch.setenv("KITCUT_STUB_SCRIPT", str(script))
    monkeypatch.setenv("KITCUT_STUB_RECORD", str(tmp_path / "calls.jsonl"))
    monkeypatch.setattr(llm, "_status_cache", None)
    return tmp_path / "calls.jsonl"


def calls(record) -> list[dict]:
    if not record.exists():
        return []
    return [json.loads(x) for x in record.read_text(encoding="utf-8").splitlines() if x.strip()]


def numbered(stdin: str) -> list[str]:
    return [x for x in stdin.splitlines() if x.startswith("[")]


SENTENCES = [
    "Bugün size yeni kameramı tanıtacağım.",
    "Önce kutudan çıkaralım,",
    "bakalım içinden neler çıkacak.",
    "İki batarya ve bir şarj aleti var.",
    "Ekran tamamen dönebiliyor.",
    "Bu da vlog çekenler için büyük bir avantaj.",
    "Sony A7 IV ile karşılaştırdığımda",
    "görüntü kalitesi neredeyse aynı.",
    "Fiyatı ise 25 bin lira civarında.",
    "Sizce bu fiyata değer mi?",
    "Yorumlarda yazın.",
    "Görüşmek üzere.",
]


def make_cues(texts=SENTENCES, dur=3.0, lang="tr"):
    return [{"id": f"c{i}", "start": i * dur, "end": i * dur + dur - 0.2, "slot_end": i * dur + dur - 0.08,
             "text": t, "lines": [t], "lang": lang} for i, t in enumerate(texts)]


class TestPieces:
    def test_budget_from_screen_and_time(self):
        rules = CueRules()
        assert tr.char_budget({"start": 0, "end": 10, "slot_end": 10, "text": "x"}, rules) == 85
        assert tr.char_budget({"start": 0, "end": 2.0, "slot_end": 2.0, "text": "x"}, rules) == 34
        # never asked to be faster to read than the original
        assert tr.char_budget({"start": 0, "end": 1.0, "slot_end": 1.0, "text": "a" * 30}, rules) == 30

    def test_chunks(self):
        assert [c.numbered for c in tr.make_chunks(list(range(7)), max_cues=3)] == [[0, 1, 2], [3, 4, 5], [6]]
        # far apart: separate chunks; close: one chunk with read-only cues between
        chunks = tr.make_chunks([0, 1, 5, 30], max_cues=60, context=2)
        assert [c.numbered for c in chunks] == [[0, 1, 5], [30]]
        assert (chunks[0].lo, chunks[0].hi) == (0, 5)

    def test_render_shows_context_known_and_glossary(self):
        src = tr.as_source(make_cues(), CueRules(), "tr")
        chunk = tr.Chunk([6, 8], 6, 8)
        glossary = [tr.GlossaryTerm("Sony A7 IV", ["sony a 7 4"], "camera model"),
                    tr.GlossaryTerm("Rode", [], "")]
        body, numbers = tr.render_chunk(chunk, src, {7: "the image quality is almost the same."}, glossary,
                                        context=2)
        assert numbers == {1: 6, 2: 8}
        assert "READ-ONLY CONTEXT (the subtitles just before" in body
        assert "Ekran tamamen dönebiliyor." in body and "Bu da vlog" in body
        assert body.index("Ekran") < body.index("[1]")
        assert '(read-only) görüntü kalitesi neredeyse aynı.  → "the image quality is almost the same."' in body
        assert "[2] (max " in body and "Fiyatı ise 25 bin lira civarında." in body
        assert "READ-ONLY CONTEXT (the subtitles just after" in body
        assert "Görüşmek üzere." not in body  # only 2 cues of context after
        assert "- Sony A7 IV (speech recognition may write it as: sony a 7 4) — camera model" in body
        assert "Rode" not in body  # not in this part of the talk

    def test_validation_is_strict(self):
        ok, bad = tr.validate_translations(
            {"translations": [{"n": 1, "text": " Hello\n there "}, {"n": 2.0, "text": "“Two”"}]}, [1, 2])
        assert ok == {1: "Hello there", 2: "Two"} and bad == []
        ok, bad = tr.validate_translations(
            {"translations": [{"n": 1, "text": "a"}, {"n": 1, "text": "b"}, {"n": 3, "text": "c"},
                              {"n": True, "text": "d"}, {"n": 2, "text": ""}, "x"]}, [1, 2])
        assert ok == {}
        assert any("more than once" in b for b in bad)
        assert any("unknown cue number 3" in b for b in bad)
        assert any("empty text for cue 2" in b for b in bad)
        assert any("bad cue number" in b for b in bad)
        assert tr.validate_translations({"nope": 1}, [1]) == ({}, ["answer had no 'translations' list"])
        assert tr.validate_translations([], [1])[0] == {}

    def test_misfit(self):
        rules = CueRules()
        assert tr.misfit("short", 40, rules, "en") is None
        assert tr.misfit("word " * 9, 40, rules, "en") == "fast"  # fits the lines, not the time
        assert tr.misfit("x" * 50, 400, rules, "en") == "too_long"  # one word longer than a line
        assert tr.misfit("word " * 30, 200, rules, "en") == "too_long"


class TestGlossary:
    def test_missing_or_broken_file_is_no_glossary(self, tmp_path):
        assert tr.load_glossary(tmp_path / "nope.json") == []
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        assert tr.load_glossary(bad) == []
        bad.write_text('{"terms": 5}', encoding="utf-8")
        assert tr.load_glossary(bad) == []

    def test_lenient_items(self, tmp_path):
        p = tmp_path / "glossary.json"
        p.write_text(json.dumps({"terms": [
            {"term": "  Sony   A7 IV ", "aliases": ["sony a7", 5, ""], "note": "model"},
            "DaVinci Resolve",
            {"term": ""}, {"aliases": ["x"]}, 7,
            {"term": "Rode", "aliases": "rodé", "note": None},
        ]}), encoding="utf-8")
        g = tr.load_glossary(p)
        assert [(x.term, x.aliases, x.note) for x in g] == [
            ("Sony A7 IV", ["sony a7"], "model"), ("DaVinci Resolve", [], ""), ("Rode", [], "")]

    def test_relevant_terms_whole_words_turkish_case(self):
        g = [tr.GlossaryTerm("İstanbul"), tr.GlossaryTerm("Rode", ["rodé"]), tr.GlossaryTerm("A7")]
        assert [x.term for x in tr.relevant_terms(g, "istanbul'da çektim")] == ["İstanbul"]
        assert [x.term for x in tr.relevant_terms(g, "RODÉ mikrofon")] == ["Rode"]
        assert tr.relevant_terms(g, "A70 ve Rodeo") == []

    def test_relevant_terms_compare_as_the_shared_glossary_does(self):
        g = [tr.GlossaryTerm("iPhone"), tr.GlossaryTerm("Isparta"), tr.GlossaryTerm("Final Cut Pro", ["faynıl kat"])]
        assert [x.term for x in tr.relevant_terms(g, "yeni IPHONE geldi")] == ["iPhone"]
        assert [x.term for x in tr.relevant_terms(g, "ısparta'ya gittim")] == ["Isparta"]
        assert [x.term for x in tr.relevant_terms(g, "ISPARTA, İSPARTA")] == ["Isparta"]
        assert [x.term for x in tr.relevant_terms(g, "Final-Cut Pro'da kurguladım")] == ["Final Cut Pro"]
        assert [x.term for x in tr.relevant_terms(g, "FAYNIL KAT diye yazmış")] == ["Final Cut Pro"]
        assert tr.relevant_terms(g, "iPhoneum, Ispartalı, final cut") == []
        assert tr.glossary_path() == glossary.path()


class TestTranslate:
    def test_every_cue_once_in_order(self, stub):
        cues = make_cues()
        res = tr.translate_cues(cues, "tr", "en")
        assert res.texts == ["EN " + c["text"] for c in cues]
        assert res.flags == [[] for _ in cues]
        assert res.info["calls"] == 1 and res.info["translated"] == len(cues) and res.info["used"]
        (call,) = calls(stub)
        assert len(numbered(call["stdin"])) == len(cues)
        system = call["args"][call["args"].index("--system-prompt") + 1]
        assert "from Turkish into English" in system and "2 lines of 42 characters" in system

    def test_chunks_have_context(self, stub):
        cues = make_cues()
        res = tr.translate_cues(cues, "tr", "en", max_chunk_cues=5)
        assert all(t and t.startswith("EN ") for t in res.texts)
        stdins = [c["stdin"] for c in calls(stub)]
        assert len(stdins) == 3
        assert sum(len(numbered(s)) for s in stdins) == len(cues)
        middle = next(s for s in stdins if "Bu da vlog" in numbered(s)[0])
        assert "READ-ONLY CONTEXT (the subtitles just before" in middle
        assert "READ-ONLY CONTEXT (the subtitles just after" in middle

    def test_known_and_same_language_cues_are_not_sent(self, stub):
        cues = make_cues()
        cues[4]["lang"] = "en"
        cues[4]["text"] = "The screen flips all the way."
        res = tr.translate_cues(cues, "tr", "en", known={0: "Today I'll show you my new camera."})
        assert res.texts[0] == "Today I'll show you my new camera."
        assert res.texts[4] == "The screen flips all the way."
        (call,) = calls(stub)
        sent = numbered(call["stdin"])
        assert len(sent) == len(cues) - 2
        assert not any("Bugün size" in x for x in sent)
        assert '→ "Today I\'ll show you my new camera."' in call["stdin"]

    def test_misfits_are_asked_again_shorter(self, stub, monkeypatch):
        monkeypatch.setenv("SUBS_MODE", "long_once")
        cues = make_cues()
        res = tr.translate_cues(cues, "tr", "en")
        assert res.texts == ["EN " + c["text"] for c in cues]
        assert res.flags == [[] for _ in cues]
        assert res.info["calls"] == 2 and res.info["retried"] == len(cues)
        retry = calls(stub)[1]["stdin"]
        assert retry.startswith("Some translations were too long")
        assert "too long (yours had" in retry

    def test_still_too_long_is_kept_and_flagged(self, stub, monkeypatch):
        monkeypatch.setenv("SUBS_MODE", "long")
        res = tr.translate_cues(make_cues()[:3], "tr", "en")
        assert all(t and t.startswith("This translation") for t in res.texts)
        assert all("too_long" in f for f in res.flags)
        assert res.info["calls"] == 2

    def test_a_longer_retry_does_not_replace_a_shorter_first_answer(self, stub, monkeypatch):
        monkeypatch.setenv("SUBS_MODE", "long_once_then_longer")
        res = tr.translate_cues(make_cues()[:2], "tr", "en")
        assert all(t.count("much too long") == 2 for t in res.texts)

    def test_missing_and_duplicated_answers_are_asked_again(self, stub, monkeypatch):
        for mode in ("missing_first", "dupes"):
            monkeypatch.setenv("SUBS_MODE", mode)
            res = tr.translate_cues(make_cues()[:4], "tr", "en")
            assert all(t and t.startswith("EN ") for t in res.texts), mode
            assert res.info["rejected_items"], mode

    @pytest.mark.parametrize("mode", ["junk", "no_list", "empty"])
    def test_junk_answers_leave_cues_untranslated(self, stub, monkeypatch, mode):
        monkeypatch.setenv("SUBS_MODE", mode)
        res = tr.translate_cues(make_cues()[:4], "tr", "en")
        assert res.texts == [None] * 4
        assert all(f == ["untranslated"] for f in res.flags)
        assert res.info["error"] and not res.info["used"]
        assert res.info["calls"] == 2  # asked once more, then given up

    @pytest.mark.parametrize("stub_mode", ["garbage", "exit1", "api_error0"])
    def test_failed_calls_leave_cues_untranslated(self, stub, monkeypatch, stub_mode):
        monkeypatch.setenv("KITCUT_STUB_MODE", stub_mode)
        res = tr.translate_cues(make_cues()[:3], "tr", "en")
        assert res.texts == [None] * 3 and res.info["error"]

    def test_quotes_around_answers_are_removed(self, stub, monkeypatch):
        monkeypatch.setenv("SUBS_MODE", "quoted")
        res = tr.translate_cues(make_cues()[:2], "tr", "en")
        assert all(t and not t.startswith('"') and not t.endswith('"') for t in res.texts)

    def test_glossary_reaches_the_prompt(self, stub):
        g = [tr.GlossaryTerm("Sony A7 IV", ["sony a7 4"], "camera body")]
        tr.translate_cues(make_cues(), "tr", "en", glossary=g)
        assert "GLOSSARY (fixed spellings):\n- Sony A7 IV" in calls(stub)[0]["stdin"]

    def test_claude_unavailable_raises(self, monkeypatch):
        with pytest.raises(llm.LLMUnavailable):
            tr.translate_cues(make_cues(), "tr", "en")  # KITCUT_LLM=off
        monkeypatch.delenv("KITCUT_LLM")
        monkeypatch.setenv("KITCUT_CLAUDE_BIN", "/nonexistent/claude")
        with pytest.raises(llm.LLMUnavailable):
            tr.translate_cues(make_cues(), "tr", "en")

    def test_only_the_given_cues_are_asked_for(self, stub):
        cues = make_cues()
        res = tr.translate_cues(cues, "tr", "en", only=[1, 2, 7])
        assert [i for i, t in enumerate(res.texts) if t] == [1, 2, 7]
        assert res.flags[0] == [] and res.flags[3] == []  # the others are not "untranslated"
        (call,) = calls(stub)
        assert len(numbered(call["stdin"])) == 3
        assert "(read-only) Ekran tamamen dönebiliyor." in call["stdin"]

    def test_nothing_to_translate_needs_no_claude(self):
        res = tr.translate_cues(make_cues(lang="en"), "en", "en")
        assert res.texts == SENTENCES and res.info["calls"] == 0

    def test_cancel_keeps_what_was_translated(self, stub, monkeypatch):
        cues = make_cues() * 3
        stop = threading.Event()

        def progress(v, m=""):
            if v > 0:
                stop.set()  # cancel after the first part is in

        monkeypatch.setattr(llm, "MAX_CONCURRENT", 1)
        with pytest.raises(tr.Cancelled) as info:
            tr.translate_cues(cues, "tr", "en", max_chunk_cues=6, progress=progress, is_cancelled=stop.is_set)
        partial = info.value.partial
        done = [t for t in partial.texts if t]
        assert 6 <= len(done) < len(cues)
        assert len(calls(stub)) < 6
