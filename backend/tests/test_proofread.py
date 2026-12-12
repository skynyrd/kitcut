"""proofread + glossary: validation, split/join timing, apply/revert,
automatic mode, interplay with auto-clean, re-analysis and the endpoints.
Storage lives in a temp dir and Claude is a stub executable
(tests/stub_claude.py)."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from app import autoclean, glossary, llm, proofread, reeltext, storage
from app.main import app
from app.models import Project, Reel, Segment, Word
from tests import stub_claude


@pytest.fixture
def media(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(storage, "REELS_DIR", tmp_path / "media" / "reels")
    return tmp_path / "media"


@pytest.fixture
def stub(tmp_path, monkeypatch):
    stub_claude.clean_env(monkeypatch)
    exe = stub_claude.install(tmp_path)
    monkeypatch.setenv("KITCUT_CLAUDE_BIN", str(exe))
    monkeypatch.setenv("KITCUT_STUB_MODE", "ok")
    monkeypatch.setenv("KITCUT_STUB_RECORD", str(tmp_path / "calls.jsonl"))
    monkeypatch.setattr(llm, "_status_cache", None)
    monkeypatch.setattr(llm, "_UNSUPPORTED", set())
    return tmp_path / "calls.jsonl"


def seg(sid, *words):
    """words: (text, start, end[, removed[, hidden]])"""
    ws = [Word(text=" " + w[0], start=w[1], end=w[2], removed=bool(w[3:] and w[3]),
               hidden=bool(w[4:] and w[4])) for w in words]
    return Segment(id=sid, start=ws[0].start, end=ws[-1].end,
                   text="".join(w.text for w in ws).strip(), words=ws)


def flow(text, t0=0.0, step=0.3, sid=0):
    """A segment of evenly spaced words (0.25 s each, 0.05 s gaps)."""
    return seg(sid, *[(w, round(t0 + i * step, 3), round(t0 + i * step + 0.25, 3))
                      for i, w in enumerate(text.split())])


def clip(cid, *segments, **kw):
    kw.setdefault("language", "tr")
    return Project(id=cid, name=cid, source_filename="s", duration=99,
                   segments=list(segments), **kw)


def make_reel(reel_id, clips):
    for p in clips:
        storage.save_project(p)
    storage.save_reel(Reel(id=reel_id, name="r", clip_ids=[p.id for p in clips]))


def fixes(monkeypatch, *rules, unclear="", candidates=None):
    """Make the stub answer with these corrections: (match, text, kind, conf)."""
    monkeypatch.setenv("KITCUT_STUB_FIX", json.dumps([
        {"match": m, "text": t, "kind": k, "confidence": c} for m, t, k, c in rules
    ]))
    monkeypatch.setenv("KITCUT_STUB_UNCLEAR", unclear)
    monkeypatch.setenv("KITCUT_STUB_CANDIDATES", json.dumps(candidates or []))


def calls(record):
    return [json.loads(x) for x in record.read_text().splitlines()] if record.exists() else []


def by_text(reel_id="r1"):
    return {c["text"]: c for c in proofread.load_result(reel_id)["corrections"]}


def texts(project_id, seg_id=0):
    return [w.text for w in storage.load_project(project_id).segments[seg_id].words]


def raw(project_id):
    return storage.project_json_path(project_id).read_bytes()


# ---- glossary ------------------------------------------------------------------------------------


G = glossary.Glossary


def gl(*terms):
    return G(terms=[glossary.GlossaryTerm(term=t, aliases=list(a), note=n) for t, a, n in terms])


class TestGlossary:
    def test_save_cleans_and_load_round_trips(self, media):
        saved = glossary.save(gl(
            ("  Final   Cut Pro ", ["final kat pro", "  faynıl  kat ", "final kat pro",
                                    "FINAL CUT PRO", ""], "editing\napp"),
            ("Sony", [], ""),
        ))
        assert saved.terms[0].model_dump() == {
            "term": "Final Cut Pro", "aliases": ["final kat pro", "faynıl kat"],
            "note": "editing app",
        }
        assert glossary.path() == media / "glossary.json"
        assert glossary.load() == saved
        assert json.loads(glossary.path().read_text())["terms"][1]["term"] == "Sony"
        assert [p.name for p in media.iterdir()] == ["glossary.json"]  # no temp file left

    @pytest.mark.parametrize("terms,message", [
        ([("  ", [], "")], "empty"),
        ([("Final Cut Pro", [], ""), ("final cut  pro", [], "")], "listed twice"),
        ([("Final Cut Pro", ["kat"], ""), ("Kat Pro", ["KAT"], "")], "both"),
        ([("x" * 81, [], "")], "longer than 80"),
        ([("Sony", [], "a\x07b")], "control"),
    ])
    def test_invalid_glossaries_are_refused(self, media, terms, message):
        with pytest.raises(glossary.GlossaryError, match=message):
            glossary.save(gl(*terms))
        assert not glossary.path().exists()

    def test_missing_or_broken_file_reads_as_empty(self, media):
        assert glossary.load() == G()
        media.mkdir(parents=True)
        glossary.path().write_text("{not json")
        assert glossary.load() == G()
        glossary.path().write_text(json.dumps({"terms": [{"term": ""}]}))
        assert glossary.load() == G()

    def test_whisper_prompt(self, media):
        g = gl(("Final Cut Pro", ["final kat pro"], "app"), ("DaVinci Resolve", [], ""),
               ("Sony A7 IV", [], ""), ("Sony", [], ""))
        assert glossary.whisper_prompt(max_chars=200, g=g) == (
            "Final Cut Pro, DaVinci Resolve, Sony A7 IV, Sony."
        )
        # terms are never cut; one that does not fit is left out, a shorter later one may fit
        short = glossary.whisper_prompt(max_chars=35, g=g)
        assert short == "Final Cut Pro, DaVinci Resolve." and len(short) <= 35
        assert glossary.whisper_prompt(max_chars=40, g=g) == "Final Cut Pro, DaVinci Resolve, Sony."
        assert "kat" not in glossary.whisper_prompt(g=g)  # aliases are wrong spellings
        assert glossary.whisper_prompt(g=G()) == ""
        glossary.save(g)
        assert glossary.whisper_prompt().startswith("Final Cut Pro,")  # reads the stored one
        assert "\n" not in glossary.whisper_prompt()

    def test_prompt_block_and_lookup(self):
        g = gl(("Final Cut Pro", ["final kat pro"], "editing app"), ("Zhiyun", ["jiyun"], ""))
        block = glossary.prompt_block(g)
        assert "- Final Cut Pro (the recogniser may write: final kat pro): editing app" in block
        # when it does not fit, terms that occur in the transcript come first
        small = glossary.prompt_block(g, text="bugün jiyun gimbal", max_chars=120)
        assert "Zhiyun" in small and "Final Cut Pro" not in small
        assert glossary.prompt_block(G()) == "GLOSSARY: empty"
        assert glossary.find(g, "Final Cut Pro'da").term == "Final Cut Pro"
        assert glossary.find(g, "Final Cutter") is None
        assert glossary.known(g, "JIYUN") and not glossary.known(g, "gimbal")

    def test_dotted_and_dotless_i_are_one_letter_in_keys(self, media):
        # "ISPARTA" may be "isparta" or "ısparta": the same term either way
        with pytest.raises(glossary.GlossaryError, match="listed twice"):
            glossary.validate(gl(("ISPARTA", [], ""), ("ısparta", [], "")))
        with pytest.raises(glossary.GlossaryError, match="listed twice"):
            glossary.validate(gl(("İzmir", [], ""), ("izmir", [], "")))
        g = gl(("Irmak", [], ""), ("İSTANBUL", ["istanbıl"], ""))
        assert glossary.find(g, "Irmak'ın kenarında").term == "Irmak"
        assert glossary.find(g, "IRMAK'IN").term == "Irmak"
        assert glossary.find(g, "ırmak").term == "Irmak"
        assert glossary.find(g, "İstanbul'da").term == "İSTANBUL"
        assert glossary.known(g, "ISTANBIL")
        # only the keys: what is stored and shown keeps its own letters
        saved = glossary.save(gl(("ISPARTA", ["ısparta ili"], "")))
        assert saved.terms[0].term == "ISPARTA" and saved.terms[0].aliases == ["ısparta ili"]
        # an alias that is the term itself in other letters is dropped
        assert glossary.validate(gl(("Isparta", ["ısparta"], ""))).terms[0].aliases == []

    def test_a_term_with_a_capital_i_counts_as_listed(self, media, stub, monkeypatch):
        glossary.save(gl(("Irmak", [], "")))
        make_reel("r1", [clip("a", flow("ırmak'ın kenarında"))])
        fixes(monkeypatch, ("ırmak'ın", "Irmak'ın", "term", 0.85))
        proofread.analyze_reel("r1")
        (c,) = proofread.load_result("r1")["corrections"]
        assert (c["change"], c["glossary"], c["auto_threshold"]) == ("casing", True, 0.8)

    def test_endpoints(self, media):
        with TestClient(app) as client:
            assert client.get("/api/glossary").json() == {"terms": []}
            r = client.put("/api/glossary", json={"terms": [
                {"term": "Final Cut Pro", "aliases": ["final kat pro"], "note": "app"},
            ]})
            assert r.status_code == 200 and r.json()["terms"][0]["aliases"] == ["final kat pro"]
            assert client.get("/api/glossary").json()["terms"][0]["term"] == "Final Cut Pro"
            r = client.put("/api/glossary", json={"terms": [{"term": "A"}, {"term": "a"}]})
            assert r.status_code == 422 and "twice" in r.json()["detail"]
            assert client.put("/api/glossary", json={"terms": [{"aliases": []}]}).status_code == 422
            assert len(client.get("/api/glossary").json()["terms"]) == 1  # unchanged


# ---- transcript & prompt ------------------------------------------------------------------------


class TestTranscript:
    def test_kept_words_are_numbered_removed_and_hidden_are_context(self):
        p = clip("a", seg(0, ("Bugün", 0.0, 0.3), ("ııı", 0.35, 0.5, True),
                          ("eee", 0.55, 0.6, False, True), ("size", 0.65, 0.9),
                          ("yeni", 1.6, 1.8)))
        t = proofread.build_transcript([p])
        assert [w.text.strip() for w in t.live] == ["Bugün", "size", "yeni"]
        assert proofread.numbered_lines(t.clips[0].words) == [
            "[0]Bugün (removed: ııı eee) [1]size", "(pause 0.7s)", "[2]yeni",
        ]

    def test_request_contents(self, media, stub, monkeypatch):
        glossary.save(gl(("Final Cut Pro", ["final kat pro"], "editing app")))
        a = clip("a", flow("merhaba final kat pro ile kurgu yapıcam"))
        b = clip("b", flow("hello everyone"), language="en")
        b.segments[0].words[0].removed = True
        make_reel("r1", [a, b])
        fixes(monkeypatch)
        proofread.analyze_reel("r1")
        (call,) = calls(stub)
        args = call["args"]
        system = args[args.index("--system-prompt") + 1]
        schema = json.loads(args[args.index("--json-schema") + 1])
        assert "Keep colloquial spoken forms exactly as spoken" in system
        assert "spoken_form" not in system
        assert "spoken_form" not in schema["properties"]["corrections"]["items"]["properties"]["kind"]["enum"]
        stdin = call["stdin"]
        assert "Language: Turkish (tr)" in stdin and "indices from 0 to 7" in stdin
        assert "- Final Cut Pro (the recogniser may write: final kat pro): editing app" in stdin
        assert "### Clip 2 of 2 (spoken language: English (en))" in stdin
        assert "(removed: hello) [7]everyone" in stdin

        proofread.analyze_reel("r1", normalize_spoken=True)
        args = calls(stub)[-1]["args"]
        system = args[args.index("--system-prompt") + 1]
        assert "- spoken_form:" in system and '"yapıcam" → "yapacağım"' in system
        assert "spoken_form" in json.loads(args[args.index("--json-schema") + 1])[
            "properties"]["corrections"]["items"]["properties"]["kind"]["enum"]

    def test_an_english_video(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("so i think its done"), language="en")])
        fixes(monkeypatch, ("so", "So", "casing", 0.9), ("i", "I", "casing", 0.9),
              ("its", "it's", "spelling", 0.9), ("done", "done.", "punctuation", 0.9))
        proofread.proofread_reel("r1", auto_apply=True)
        assert "Language: English (en)" in calls(stub)[0]["stdin"]
        assert storage.load_project("a").segments[0].text == "So I think it's done."
        assert {c["change"] for c in proofread.load_result("r1")["corrections"]} == {
            "casing", "punctuation"}

    def test_claude_off(self, media, monkeypatch):
        stub_claude.clean_env(monkeypatch)
        monkeypatch.setenv("KITCUT_LLM", "off")
        make_reel("r1", [clip("a", flow("merhaba"))])
        summary = proofread.analyze_reel("r1")
        res = proofread.load_result("r1")
        assert summary["engine"] == "none" and res["corrections"] == []
        assert "KITCUT_LLM=off" in res["warnings"][0]
        assert proofread.result_path("r1").name == "r1.proofread.json"
        assert [r.id for r in storage.list_reels()] == ["r1"]  # the sidecar is no reel


# ---- validation ---------------------------------------------------------------------------------


def _transcript():
    # clip a: 0 merhaba 1 her 2 kes 3 bugün | seg 1: 4 2 5 kamera 6 aldım ; clip b: 7 sonra 8 görüşürüz
    a = clip("a", flow("merhaba her kes bugün"), flow("2 kamera aldım", t0=3.0, sid=1))
    b = clip("b", flow("sonra görüşürüz", sid=5))
    return proofread.build_transcript([a, b])


def _item(s, e, text, kind="spelling", conf=0.9, **kw):
    return {"start": s, "end": e, "text": text, "kind": kind, "confidence": conf, "note": "n", **kw}


class TestValidation:
    @pytest.mark.parametrize("data", [None, [], "x", {}, {"corrections": "x"}])
    def test_junk_answers(self, data):
        ans, bad = proofread.validate_answer(data, 0, 8, _transcript())
        assert ans.fixes == [] and ans.unclear == [] and bad == ["answer had no 'corrections' list"]

    def test_item_checks(self):
        t = _transcript()
        data = {"corrections": [
            _item(0, 0, "Merhaba,", "casing"),  # ok
            "nonsense",
            _item("a", 0, "x"),
            _item(True, 0, "x"),
            _item(3, 1, "x"),
            _item(0, 9, "x"),
            _item(0, 8, "a b c d e f g h i", "misheard"),
            _item(3, 3, "x", "grammar"),
            _item(3, 3, "bugün yapıcaz", "spoken_form"),
            _item(3, 3, "Bugün", "casing", conf="high"),
            _item(3, 3, None),
            _item(3, 3, " ... ", "punctuation"),
            _item(3, 3, "bugün de yine bence", "misheard"),
            _item(4, 4, "iki", "spelling"),
            _item(3, 3, "dün", "punctuation"),
            _item(3, 3, "Dün", "casing"),
            _item(1, 2, "herkez", "spacing"),
        ]}
        ans, bad = proofread.validate_answer(data, 0, 8, t)
        assert [(f.start, f.end, f.tokens, f.kind, f.change) for f in ans.fixes] == [
            (0, 0, ["Merhaba,"], "casing", "casing"),
        ]
        expected = [
            "non-object correction", "non-integer range 'a'-0", "non-integer range True-0",
            "reversed range 3-1", "range 0-9 outside 0-8", "0-8 is longer than 8 words",
            "unknown kind 'grammar'", "spoken_form was not asked for", "bad confidence 'high'",
            "no replacement text", "would delete the words",
            "changes the number of words from 1 to 4", "changes a number",
            "a punctuation correction may not change letters",
            "a casing correction may not change letters",
            "a spacing correction may not change letters",
        ]
        assert len(bad) == len(expected)
        for note, want in zip(bad, expected):
            assert want in note, (note, want)

    def test_no_ops_punctuation_tokens_and_confidence(self):
        t = _transcript()
        data = {"corrections": [
            _item(0, 0, "merhaba"),  # unchanged: dropped silently
            _item(3, 3, "bugün .", "punctuation", conf=1.7),  # "." glued to its word
            _item(6, 6, "aldım", "punctuation"),
        ]}
        ans, bad = proofread.validate_answer(data, 0, 8, t)
        assert bad == []
        assert [(f.tokens, f.confidence) for f in ans.fixes] == [(["bugün."], 1.0)]

    def test_change_class(self):
        cc = proofread.change_class
        assert cc(["Türkiyede"], ["Türkiye'de"]) == "punctuation"  # apostrophe only
        assert cc(["istanbul"], ["İstanbul,"]) == "casing"
        assert cc(["ışık"], ["Işık"]) == "casing"
        assert cc(["her", "kes"], ["Herkes"]) == "spacing"
        assert cc(["birşey"], ["bir", "şey"]) == "spacing"
        assert cc(["degil"], ["değil"]) == "letters"
        assert cc(["faynıl", "kat"], ["Final", "Cut"]) == "letters"

    @pytest.mark.parametrize("old,new,change", [
        # a Turkish capital: I is the capital of ı, İ of i, letter by letter
        (["ıslak"], ["Islak"], "casing"),
        (["ırmak"], ["Irmak,"], "casing"),
        (["ısparta"], ["ISPARTA"], "casing"),
        (["ılık"], ["Ilık"], "casing"),
        (["izmir"], ["İzmir"], "casing"),
        (["IRAK"], ["ırak"], "casing"),
        # I is also the English capital of i
        (["irak"], ["Irak"], "casing"),
        (["iphone"], ["IPHONE"], "casing"),
        (["ıs", "lak"], ["Islak"], "spacing"),
        # ı and i are different letters: that is a spelling change
        (["ıslak"], ["islak"], "letters"),
        (["islak"], ["ıslak"], "letters"),
        (["İslak"], ["ıslak"], "letters"),
        (["is", "lak"], ["ıslak"], "letters"),
    ])
    def test_change_class_turkish_capitals(self, old, new, change):
        assert proofread.change_class(old, new) == change

    def test_a_turkish_capital_is_accepted_as_casing(self):
        t = proofread.build_transcript([clip("a", flow("ıslak ırmak"))])
        ans, bad = proofread.validate_answer({"corrections": [
            _item(0, 0, "Islak", "casing"), _item(1, 1, "Irmak.", "casing")]}, 0, 1, t)
        assert bad == [] and [f.tokens for f in ans.fixes] == [["Islak"], ["Irmak."]]

    def test_overlapping_corrections_keep_the_more_certain(self):
        data = {"corrections": [
            _item(1, 2, "herkes", "spacing", conf=0.7),
            _item(2, 3, "kes, bugün", "punctuation", conf=0.9),
            _item(0, 0, "Merhaba", "casing", conf=0.8),
        ]}
        ans, bad = proofread.validate_answer(data, 0, 8, _transcript())
        assert [(f.start, f.end) for f in ans.fixes] == [(0, 0), (2, 3)]
        assert bad == ["1-2: overlaps the correction at 2-3"]

    def test_clip_and_segment_boundaries(self):
        t = _transcript()
        data = {"corrections": [
            # same length across the clip boundary: one correction per clip
            _item(6, 7, "aldım. Sonra", "casing"),
            # a join across clips, across segments: refused
            _item(6, 7, "aldımsonra", "spacing"),
            _item(3, 4, "bugün2", "spacing"),
        ]}
        ans, bad = proofread.validate_answer(data, 0, 8, t)
        assert [(f.start, f.end, f.tokens) for f in ans.fixes] == [
            (6, 6, ["aldım."]), (7, 7, ["Sonra"]),
        ]
        assert [f.change for f in ans.fixes] == ["punctuation", "casing"]
        assert "across a clip boundary" in bad[0] and "across a segment boundary" in bad[1]
        items = [proofread.correction_item(f, t, G()) for f in ans.fixes]
        assert [(i["clip_id"], i["words"]) for i in items] == [("a", [[1, 2]]), ("b", [[5, 0]])]

    def test_split_join_around_removed_words(self):
        p = clip("a", seg(0, ("her", 0.0, 0.2), ("ııı", 0.25, 0.4, True), ("kes", 0.45, 0.6)))
        t = proofread.build_transcript([p])
        ans, bad = proofread.validate_answer(
            {"corrections": [_item(0, 1, "herkes", "spacing")]}, 0, 1, t)
        assert ans.fixes == [] and "around removed words" in bad[0]
        # the same words, same count: fine (the removed word in between is untouched)
        ans, bad = proofread.validate_answer(
            {"corrections": [_item(0, 1, "Her kes", "casing")]}, 0, 1, t)
        assert bad == [] and proofread.correction_item(ans.fixes[0], t, G())["words"] == [[0, 0], [0, 2]]

    def test_unclear_and_candidates(self):
        t = _transcript()
        data = {"corrections": [], "unclear": [
            {"start": 5, "end": 7, "note": "  mumbled\nhere "},
            {"start": 0, "end": 20, "note": "x"},
            {"start": 0, "end": 12, "note": "x"},
            "junk",
        ], "glossary_candidates": [
            {"term": "Zhiyun", "heard_as": "jiyun", "note": "gimbal"},
            {"term": "  ", "heard_as": "x", "note": ""},
            "junk",
        ]}
        ans, bad = proofread.validate_answer(data, 0, 8, t)
        assert [(s.start, s.end, s.note) for s in ans.unclear] == [(5, 7, "mumbled here")]
        assert len(bad) == 3
        assert ans.candidates == [{"term": "Zhiyun", "heard_as": "jiyun", "note": "gimbal"}]
        # an unclear run across clips becomes one item per clip
        items = [u for s in ans.unclear for u in proofread.unclear_items(s, t)]
        assert [(u["clip_id"], u["text"]) for u in items] == [("a", "kamera aldım"), ("b", "sonra")]
        # candidates already in the glossary (term or alias) and repeats are dropped
        g = gl(("Sony", ["soni"], ""))
        assert proofread.glossary_candidates([
            {"term": "Soni"}, {"term": "SONY"}, {"term": "Zhiyun"}, {"term": "zhiyun"},
        ], g) == [{"term": "Zhiyun"}]


# ---- split / join timing ------------------------------------------------------------------------


class TestSpread:
    def test_fills_the_span_in_proportion(self):
        times = proofread.spread_times(1.0, 2.0, ["bir", "şeyler"])
        assert times[0][0] == 1.0 and times[-1][1] == 2.0
        assert all(a < b for a, b in times)
        assert all(times[i][1] == times[i + 1][0] for i in range(len(times) - 1))  # no gaps
        durations = [b - a for a, b in times]
        assert sum(durations) == pytest.approx(1.0, abs=1e-9)
        assert durations[1] > durations[0]  # 6 letters vs 3
        assert durations[1] / durations[0] == pytest.approx(
            (0.021 + 0.958 * 6 / 9) / (0.021 + 0.958 * 3 / 9), abs=0.01)

    def test_minimum_length_and_limits(self):
        times = proofread.spread_times(0.0, 0.2, ["a", "uzunkelimeuzunkelime", "b"])
        assert all(b - a >= proofread.MIN_WORD_S - 1e-9 for a, b in times)
        assert sum(b - a for a, b in times) == pytest.approx(0.2)
        # 40-41 ms for two words: no rounding, still ≥ 20 ms each
        times = proofread.spread_times(5.0, 5.041, ["a", "b"])
        assert all(b - a >= 0.02 - 1e-9 for a, b in times) and times[-1][1] == 5.041
        assert proofread.spread_times(0.0, 0.03, ["a", "b"]) is None
        assert proofread.spread_times(0.0, 0.01, ["herkes"]) == [(0.0, 0.01)]


# ---- apply / revert ------------------------------------------------------------------------------


def _demo(monkeypatch, *rules, unclear=""):
    """clip a: seg 0 "merhaba her kes bugün birşey aldım geldi"
                seg 1 "sonra ııı tekrar"   (seg 1 starts at 5 s)"""
    a = clip("a", flow("merhaba her kes bugün birşey aldım geldi"),
             flow("sonra ııı tekrar", t0=5.0, sid=1))
    make_reel("r1", [a])
    fixes(monkeypatch, *rules, unclear=unclear)
    proofread.analyze_reel("r1")
    return a


JOIN = ("her kes", "herkes", "spacing", 0.95)
SPLIT = ("birşey", "bir şey", "spacing", 0.95)
PUNCT = ("geldi", "geldi.", "punctuation", 0.9)
CASE = ("merhaba", "Merhaba,", "casing", 0.9)
TAIL = ("tekrar", "tekrar.", "punctuation", 0.9)


def _diff(a: Project, b: Project) -> list[str]:
    """Where two versions of a clip differ, as readable paths."""
    out = []
    da, db = a.model_dump(), b.model_dump()
    for k in da:
        if k != "segments" and da[k] != db[k]:
            out.append(k)
    for sa, sb in zip(da["segments"], db["segments"]):
        for k in sa:
            if k != "words" and sa[k] != sb[k]:
                out.append(f"seg{sa['id']}.{k}")
        if len(sa["words"]) != len(sb["words"]):
            out.append(f"seg{sa['id']}.count")
            continue
        for i, (wa, wb) in enumerate(zip(sa["words"], sb["words"])):
            out += [f"seg{sa['id']}.w{i}.{k}" for k in wa if wa[k] != wb[k]]
    return out


class TestApply:
    def test_same_length_changes_only_word_texts(self, media, stub, monkeypatch):
        a = _demo(monkeypatch, CASE, PUNCT, TAIL)
        c = by_text()
        out = proofread.apply_corrections("r1", [c["merhaba"]["id"], c["geldi"]["id"]])
        assert out == {"applied": [c["merhaba"]["id"], c["geldi"]["id"]], "skipped": [], "unknown": []}
        after = storage.load_project("a")
        assert _diff(a, after) == ["seg0.text", "seg0.w0.text", "seg0.w6.text"]
        assert after.segments[0].words[0].text == " Merhaba,"  # leading space kept
        assert after.segments[0].text == "Merhaba, her kes bugün birşey aldım geldi."
        res = proofread.load_result("r1")
        assert res["counts"]["applied"] == 2 and res["counts"]["suggested"] == 1

    def test_split_and_join_rebuild_only_their_range(self, media, stub, monkeypatch):
        a = _demo(monkeypatch, JOIN, SPLIT, PUNCT)
        out = proofread.apply_corrections("r1", "all")
        assert len(out["applied"]) == 3 and out["skipped"] == []
        after = storage.load_project("a")
        words = after.segments[0].words
        assert [w.text for w in words] == [
            " merhaba", " herkes", " bugün", " bir", " şey", " aldım", " geldi.",
        ]
        assert after.segments[0].text == "merhaba herkes bugün bir şey aldım geldi."
        old = a.segments[0].words
        # the join spans "her" start → "kes" end
        assert (words[1].start, words[1].end) == (old[1].start, old[2].end)
        # the split fills "birşey"'s span: sum preserved, ordered, ≥ 20 ms, no gap
        bir, sey = words[3], words[4]
        assert (bir.start, sey.end) == (old[4].start, old[4].end)
        assert bir.end == sey.start and bir.end - bir.start >= 0.02 and sey.end - sey.start >= 0.02
        assert (bir.end - bir.start) + (sey.end - sey.start) == pytest.approx(old[4].end - old[4].start)
        # everything outside the rebuilt ranges is untouched (dicts compared field by field)
        assert [w.model_dump() for w in (words[0], words[2], words[5])] == [
            old[0].model_dump(), old[3].model_dump(), old[5].model_dump()]
        assert words[6].start == old[6].start and words[6].end == old[6].end
        assert after.segments[1] == a.segments[1]
        assert after.model_dump(exclude={"segments"}) == a.model_dump(exclude={"segments"})
        assert {k: v for k, v in after.segments[0].model_dump().items() if k not in ("words", "text")} == \
            {k: v for k, v in a.segments[0].model_dump().items() if k not in ("words", "text")}

    def test_apply_then_revert_is_byte_identical(self, media, stub, monkeypatch):
        _demo(monkeypatch, JOIN, SPLIT, PUNCT, CASE, TAIL)
        original = raw("a")
        ids = [c["id"] for c in proofread.load_result("r1")["corrections"]]
        assert len(proofread.apply_corrections("r1", "all")["applied"]) == 5
        assert raw("a") != original
        out = proofread.revert_corrections("r1", "all")
        assert sorted(out["reverted"]) == sorted(ids) and out["skipped"] == []
        assert raw("a") == original
        res = proofread.load_result("r1")
        assert sorted(c["id"] for c in res["corrections"]) == sorted(ids)  # ids back as analysed
        assert all(c["status"] == "suggested" and "undo" not in c for c in res["corrections"])

    def test_one_by_one_in_any_order(self, media, stub, monkeypatch):
        _demo(monkeypatch, JOIN, SPLIT, PUNCT)
        original = raw("a")
        for text in ("geldi", "birşey", "her kes"):  # each split/join shifts the later words
            c = by_text()[text]
            assert proofread.apply_corrections("r1", [c["id"]])["applied"] == [c["id"]]
        assert texts("a") == [" merhaba", " herkes", " bugün", " bir", " şey", " aldım", " geldi."]
        for text in ("her kes", "geldi", "birşey"):  # not the reverse order of applying
            c = by_text()[text]
            assert proofread.revert_corrections("r1", [c["id"]])["reverted"] == [c["id"]]
        assert raw("a") == original

    def test_flags_are_inherited_and_mixed_ranges_refused(self, media, stub, monkeypatch):
        _demo(monkeypatch, JOIN, SPLIT)
        p = storage.load_project("a")
        p.segments[0].words[1].hidden = True  # "her" hidden, "kes" not
        p.segments[0].words[4].removed = True  # "birşey" cut since the analysis
        storage.save_project(p)
        out = proofread.apply_corrections("r1", "all")
        c = by_text()
        assert out["applied"] == [c["birşey"]["id"]]
        assert out["skipped"] == [{"id": c["her kes"]["id"],
                                   "reason": "some of these words are removed or hidden and the others are not"}]
        words = storage.load_project("a").segments[0].words
        assert [(w.text, w.removed) for w in words[4:6]] == [(" bir", True), (" şey", True)]
        p = storage.load_project("a")
        p.segments[0].words[2].hidden = True  # now both hidden: the join is allowed
        storage.save_project(p)
        assert proofread.apply_corrections("r1", [c["her kes"]["id"]])["applied"]
        joined = storage.load_project("a").segments[0].words[1]
        assert (joined.text, joined.hidden, joined.removed) == (" herkes", True, False)

    def test_stale_and_already_applied(self, media, stub, monkeypatch):
        _demo(monkeypatch, PUNCT, CASE)
        c = by_text()
        p = storage.load_project("a")
        p.segments[0].words[6].text = " geldi!"  # retyped by hand after the analysis
        storage.save_project(p)
        out = proofread.apply_corrections("r1", [c["geldi"]["id"], c["merhaba"]["id"], "pr_x"])
        assert out["applied"] == [c["merhaba"]["id"]] and out["unknown"] == ["pr_x"]
        assert out["skipped"] == [{"id": c["geldi"]["id"], "reason": "transcript changed since the analysis"}]
        again = proofread.apply_corrections("r1", [c["merhaba"]["id"]])
        assert again["applied"] == [] and again["skipped"][0]["reason"] == "already applied"
        # an applied correction whose words were edited since can no longer be reverted
        p = storage.load_project("a")
        p.segments[0].words[0].text = " Selam,"
        storage.save_project(p)
        out = proofread.revert_corrections("r1", [c["merhaba"]["id"], c["geldi"]["id"]])
        assert out["reverted"] == [] and {s["reason"] for s in out["skipped"]} == {
            "transcript changed since the analysis", "not applied"}

    def test_split_near_the_clip_edge_or_without_time_is_refused(self, media, stub, monkeypatch):
        # left half of a split clip: words belong to it while their midpoint is < 1.0
        a = clip("a", seg(0, ("merhaba", 0.0, 0.4), ("birşey", 0.5, 1.4), ("xy", 2.0, 2.03)),
                 src_out=1.0)
        a.duration = 99
        make_reel("r1", [a])
        fixes(monkeypatch, SPLIT)
        proofread.analyze_reel("r1")
        (c,) = proofread.load_result("r1")["corrections"]
        out = proofread.apply_corrections("r1", [c["id"]])
        assert out["skipped"][0]["reason"] == "too close to the edge of the clip"
        b = clip("b", seg(0, ("xy", 2.0, 2.03)))
        make_reel("r2", [b])
        fixes(monkeypatch, ("xy", "x y", "spacing", 0.9))
        proofread.analyze_reel("r2")
        (c,) = proofread.load_result("r2")["corrections"]
        assert proofread.apply_corrections("r2", [c["id"]])["skipped"][0]["reason"] == "too little time for 2 words"

    def test_reject_and_dismiss(self, media, stub, monkeypatch):
        _demo(monkeypatch, PUNCT, CASE, unclear="ııı")
        res = proofread.load_result("r1")
        (u,) = res["unclear"]
        assert u["text"] == "ııı" and (u["start"], u["end"]) == (5.3, 5.55)
        c = by_text()
        out = proofread.reject_corrections("r1", [c["geldi"]["id"], u["id"], "nope"])
        assert out == {"rejected": [u["id"], c["geldi"]["id"]], "unknown": ["nope"]}
        res = proofread.load_result("r1")
        assert res["counts"]["rejected"] == 1 and res["counts"]["unclear"] == 0
        assert proofread.apply_corrections("r1", "all")["applied"] == [c["merhaba"]["id"]]
        proofread.reject_corrections("r1", "all")
        assert {x["status"] for x in proofread.load_result("r1")["corrections"]} == {"applied", "rejected"}


# ---- automatic mode ---------------------------------------------------------------------------------


class TestAuto:
    RULES = (
        ("merhaba", "Merhaba,", "casing", 0.8),  # at the threshold: applied
        ("geldi", "geldi.", "punctuation", 0.79),  # just below: left
        ("her kes", "herkes", "spacing", 0.86),
        ("birşey", "bir şey", "spacing", 0.84),
        ("bugün", "dün", "misheard", 0.94),  # misheard needs ≥ 0.95
        ("aldım", "aldık", "misheard", 0.96),
        ("sonra", "Sony", "term", 0.82),  # glossary term: applied
        ("tekrar", "Tekrar", "term", 0.85),  # not in the glossary (needs 0.9): left
    )

    def _run(self, monkeypatch, **kw):
        glossary.save(gl(("Sony", ["soni"], "camera brand")))
        a = clip("a", flow("merhaba her kes bugün birşey aldım geldi"),
                 flow("sonra ııı tekrar", t0=5.0, sid=1))
        make_reel("r1", [a])
        fixes(monkeypatch, *self.RULES)
        return proofread.proofread_reel("r1", auto_apply=True, **kw)

    def test_per_kind_thresholds(self, media, stub, monkeypatch):
        summary = self._run(monkeypatch)
        applied = {x["text"] for x in summary["applied"]}
        assert applied == {"merhaba", "her kes", "aldım", "sonra"}
        assert {x["text"] for x in summary["review"]} == {"geldi", "birşey", "bugün", "tekrar"}
        assert summary["skipped"] == [] and summary["corrections"] == 8
        res = proofread.load_result("r1")
        sony = next(c for c in res["corrections"] if c["text"] == "sonra")
        assert sony["glossary"] is True and sony["auto_threshold"] == 0.8
        tek = next(c for c in res["corrections"] if c["text"] == "tekrar")
        assert tek["glossary"] is False and tek["auto_threshold"] == 0.9
        assert res["counts"]["auto"] == 0 and res["counts"]["applied"] == 4
        assert res["counts"]["by_kind"] == {"punctuation": 1, "spacing": 1, "misheard": 1, "term": 1}

    def test_floor_and_overrides(self, media, stub, monkeypatch):
        summary = self._run(monkeypatch, min_confidence=0.9)
        assert {x["text"] for x in summary["applied"]} == {"aldım"}
        summary = self._run(monkeypatch, thresholds={"misheard": 0.9, "punctuation": 0.7})
        assert {x["text"] for x in summary["applied"]} >= {"bugün", "geldi"}

    def test_apply_auto_by_hand_matches(self, media, stub, monkeypatch):
        _demo(monkeypatch, *self.RULES[:4])
        out = proofread.apply_corrections("r1", "auto")
        assert {by_id["text"] for by_id in proofread.load_result("r1")["corrections"]
                if by_id["id"] in out["applied"]} == {"merhaba", "her kes"}


# ---- interplay with auto-clean ---------------------------------------------------------------------


def _ac_words(project_id, seg_id=0):
    return [(w.text.strip(), w.removed) for w in storage.load_project(project_id).segments[seg_id].words]


class TestAutocleanInterplay:
    """seg 0: "her kes tekrar ııı bugün birşey kamera tekrar" """

    TEXT = "her kes tekrar ııı bugün birşey kamera tekrar"

    def _reel(self):
        make_reel("r1", [clip("a", flow(self.TEXT))])

    def test_autoclean_first_then_proofread(self, media, stub, monkeypatch):
        self._reel()
        original = raw("a")
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "kamera")
        autoclean.analyze_reel("r1")
        ac = {s["text"]: s for s in autoclean.load_result("r1")["suggestions"]}
        assert set(ac) == {"ııı", "kamera"} and ac["kamera"]["words"] == [[0, 6]]
        fixes(monkeypatch, JOIN, SPLIT, ("ııı", "ııı,", "punctuation", 0.9),
              ("kamera", "Kamera", "casing", 0.9))
        proofread.analyze_reel("r1")
        assert len(proofread.apply_corrections("r1", "all")["applied"]) == 4
        # the stored suggestions moved with their words: join (-1), split (+1)
        ac2 = {s["text"]: s for s in autoclean.load_result("r1")["suggestions"]}
        assert set(ac2) == {"ııı,", "Kamera"}
        assert ac2["ııı,"]["words"] == [[0, 2]] and ac2["Kamera"]["words"] == [[0, 6]]
        assert ac2["Kamera"]["word_texts"] == [" Kamera"]
        assert {s["id"] for s in ac2.values()} == {s["id"] for s in ac.values()}  # ids stay
        # a new analysis finds the same words again, nothing twice
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "Kamera")
        autoclean.analyze_reel("r1")
        again = autoclean.load_result("r1")["suggestions"]
        assert sorted(s["words"] for s in again) == [[[0, 2]], [[0, 6]]]
        out = autoclean.apply_suggestions("r1", "all", min_confidence=0.5)
        assert len(out["applied"]) == 2 and out["skipped"] == []
        assert _ac_words("a") == [("herkes", False), ("tekrar", False), ("ııı,", True),
                                  ("bugün", False), ("bir", False), ("şey", False),
                                  ("Kamera", True), ("tekrar", False)]
        autoclean.revert_suggestions("r1", "all")
        assert proofread.revert_corrections("r1", "all")["skipped"] == []
        assert raw("a") == original
        ac3 = {s["text"]: s for s in autoclean.load_result("r1")["suggestions"]}
        assert ac3["kamera"]["words"] == [[0, 6]] and ac3["ııı"]["words"] == [[0, 3]]

    def test_a_suggestion_over_part_of_a_join_blocks_it(self, media, stub, monkeypatch):
        self._reel()
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "kes")
        autoclean.analyze_reel("r1")
        fixes(monkeypatch, JOIN, ("bugün", "Bugün", "casing", 0.9))
        proofread.analyze_reel("r1")
        out = proofread.apply_corrections("r1", "all")
        assert out["skipped"] == [{"id": by_text()["her kes"]["id"],
                                   "reason": "an auto-clean suggestion covers only some of these words"}]
        assert len(out["applied"]) == 1

    def test_proofread_first_then_autoclean(self, media, stub, monkeypatch):
        self._reel()
        original = raw("a")
        fixes(monkeypatch, JOIN, ("tekrar", "tekrar.", "punctuation", 0.9))
        proofread.analyze_reel("r1")
        # auto-clean cuts "her" only: the join is now across a cut and refused;
        # the punctuation fix of a word auto-clean will cut still applies
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "her")
        autoclean.analyze_reel("r1")
        autoclean.apply_suggestions("r1", "all", min_confidence=0.5)
        out = proofread.apply_corrections("r1", "all")
        assert [s["reason"] for s in out["skipped"]] == [
            "some of these words are removed or hidden and the others are not"]
        assert proofread.revert_corrections("r1", "all")["skipped"] == []
        autoclean.revert_suggestions("r1", "all")
        # auto-clean cuts both words: the joined word inherits the cut
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "her,kes")
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", json.dumps({"removals": [
            {"start": 0, "end": 1, "kind": "false_start", "confidence": 0.9, "note": "x"}]}))
        autoclean.analyze_reel("r1")
        monkeypatch.delenv("KITCUT_STUB_OUTPUT")
        autoclean.apply_suggestions("r1", "all", min_confidence=0.5)
        assert _ac_words("a")[:2] == [("her", True), ("kes", True)]
        out = proofread.apply_corrections("r1", "all")
        assert out["skipped"] == []
        assert _ac_words("a")[:2] == [("herkes", True), ("tekrar.", False)]
        ac = [s for s in autoclean.load_result("r1")["suggestions"] if s["status"] == "applied"]
        assert [(s["kind"], s["words"], s["changed_words"]) for s in ac] == [
            ("false_start", [[0, 0]], [[0, 0]]), ("filler", [[0, 2]], [[0, 2]])]
        # undo in the "wrong" order: auto-clean first restores the joined word
        autoclean.revert_suggestions("r1", "all")
        assert _ac_words("a")[0] == ("herkes", False)
        proofread.revert_corrections("r1", "all")
        assert raw("a") == original
        # a new analysis shows auto-clean's cuts as context only
        autoclean.apply_suggestions("r1", "all", min_confidence=0.5)
        proofread.analyze_reel("r1")
        assert "(removed: her kes) [0]tekrar" in calls(stub)[-1]["stdin"]

    def test_autoclean_rejection_survives_a_join(self, media, stub, monkeypatch):
        self._reel()
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "kamera")
        autoclean.analyze_reel("r1")
        kam = next(s for s in autoclean.load_result("r1")["suggestions"] if s["text"] == "kamera")
        autoclean.reject_suggestions("r1", [kam["id"]])
        fixes(monkeypatch, JOIN)
        proofread.analyze_reel("r1")
        proofread.apply_corrections("r1", "all")
        autoclean.analyze_reel("r1")  # "kamera" is now word 5, found again
        again = next(s for s in autoclean.load_result("r1")["suggestions"] if s["text"] == "kamera")
        assert (again["id"], again["status"], again["words"]) == (kam["id"], "rejected", [[0, 5]])

    def test_autoclean_skips_a_clip_changed_during_its_analysis(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("her kes ııı")), clip("b", flow("ııı geldi"))])
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "")

        def progress(value, message=""):
            if message.startswith("asking Claude (1/"):  # proofread joins two words meanwhile
                fixes(monkeypatch, JOIN)
                proofread.analyze_reel("r1")
                proofread.apply_corrections("r1", "all")

        autoclean.analyze_reel("r1", progress=progress)
        res = autoclean.load_result("r1")
        assert [s["clip_id"] for s in res["suggestions"]] == ["b"]
        assert "changed during the analysis" in res["warnings"][-1]

    def test_autoclean_stale_check_ignores_punctuation_and_case(self, media, stub, monkeypatch):
        self._reel()
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "")
        autoclean.analyze_reel("r1", use_llm=False)
        (s,) = autoclean.load_result("r1")["suggestions"]
        p = storage.load_project("a")
        p.segments[0].words[3].text = " Iıı,"  # retyped by hand: case and comma only
        storage.save_project(p)
        assert autoclean.apply_suggestions("r1", [s["id"]])["applied"] == [s["id"]]


# ---- re-analysis -----------------------------------------------------------------------------------------


class TestReanalysis:
    def test_applied_rejected_and_dismissed_survive(self, media, stub, monkeypatch):
        _demo(monkeypatch, JOIN, PUNCT, CASE, unclear="ııı")
        c = by_text()
        proofread.apply_corrections("r1", [c["her kes"]["id"]])
        proofread.reject_corrections("r1", [c["geldi"]["id"], proofread.load_result("r1")["unclear"][0]["id"]])
        summary = proofread.analyze_reel("r1")  # the stub sees "herkes" now: no JOIN again
        assert summary["applied_before"] == 1 and summary["corrections"] == 2
        res = proofread.load_result("r1")
        status = {x["text"]: x["status"] for x in res["corrections"]}
        assert status == {"her kes": "applied", "geldi": "rejected", "merhaba": "suggested"}
        assert res["unclear"][0]["status"] == "dismissed"
        # still revertable after the re-analysis
        assert proofread.revert_corrections("r1", "all")["reverted"] == [c["her kes"]["id"]]
        assert texts("a")[1:3] == [" her", " kes"]

    def test_applied_dropped_when_edited_by_hand(self, media, stub, monkeypatch):
        _demo(monkeypatch, PUNCT)
        proofread.apply_corrections("r1", "all")
        p = storage.load_project("a")
        p.segments[0].words[6].text = " geldi!"
        storage.save_project(p)
        fixes(monkeypatch)
        proofread.analyze_reel("r1")
        assert proofread.load_result("r1")["corrections"] == []

    def test_a_20_clip_reel_takes_3_requests(self, media, stub, monkeypatch):
        clips = [clip(f"c{i}", flow(" ".join(f"k{i}x{k}" for k in range(300))))
                 for i in range(20)]
        make_reel("big", clips)
        fixes(monkeypatch, ("k0x5", "K0x5", "casing", 0.9), ("k19x299", "k19x299.", "punctuation", 0.9))
        summary = proofread.analyze_reel("big")
        recorded = calls(stub)
        assert len(recorded) == 3  # 8 + 8 + 4 clips of 300 words (≤ 2500 each)
        ranges = sorted(c["stdin"].split("indices from ")[1].split(".")[0] for c in recorded)
        assert ranges == ["0 to 2399", "2400 to 4799", "4800 to 5999"]
        assert summary["corrections"] == 2
        res = proofread.load_result("big")
        assert res["parts"] == 3 and res["words"] == 6000
        assert [(c["clip_id"], c["words"]) for c in res["corrections"]] == [
            ("c0", [[0, 5]]), ("c19", [[0, 299]])]

    def test_a_clip_changed_during_the_analysis_is_skipped(self, media, stub, monkeypatch):
        a = clip("a", flow("merhaba her kes"))
        b = clip("b", flow("geldi"))
        make_reel("r1", [a, b])
        fixes(monkeypatch, ("merhaba", "Merhaba", "casing", 0.9), PUNCT)

        def progress(value, message=""):
            if message.startswith("asking Claude (1/"):  # meanwhile a word of clip a is joined
                p = storage.load_project("a")
                p.segments[0].words[1:3] = [Word(text=" herkes", start=0.3, end=0.85)]
                storage.save_project(p)

        proofread.analyze_reel("r1", progress=progress)
        res = proofread.load_result("r1")
        assert [c["clip_id"] for c in res["corrections"]] == ["b"]
        assert "changed during proofreading" in res["warnings"][-1]

    def test_glossary_candidates_are_stored(self, media, stub, monkeypatch):
        glossary.save(gl(("Sony", [], "")))
        make_reel("r1", [clip("a", flow("jiyun gimbal ile soni"))])
        fixes(monkeypatch, candidates=[
            {"term": "Zhiyun", "heard_as": "jiyun", "note": "gimbal brand"},
            {"term": "Sony", "heard_as": "soni", "note": ""},
        ])
        proofread.analyze_reel("r1")
        res = proofread.load_result("r1")
        assert res["glossary_candidates"] == [
            {"term": "Zhiyun", "heard_as": "jiyun", "note": "gimbal brand"}]
        assert res["counts"]["glossary_candidates"] == 1 and res["glossary_terms"] == 1

    def test_the_same_unclear_spot_is_listed_once(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba mırıl bugün"))])
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", json.dumps({"corrections": [], "unclear": [
            {"start": 1, "end": 1, "note": "first"}, {"start": 1, "end": 2, "note": "wider"},
            {"start": 1, "end": 1, "note": "again"}], "glossary_candidates": []}))
        proofread.analyze_reel("r1")
        res = proofread.load_result("r1")
        assert [(u["words"], u["note"]) for u in res["unclear"]] == [
            ([[0, 1]], "first"), ([[0, 1], [0, 2]], "wider")]
        assert len({u["id"] for u in res["unclear"]}) == 2
        spot = res["unclear"][0]["id"]
        proofread.reject_corrections("r1", [spot])
        assert proofread.load_result("r1")["counts"]["unclear"] == 1
        # reported twice again by a new run: still one entry, still dismissed
        proofread.analyze_reel("r1")
        res = proofread.load_result("r1")
        assert [(u["id"], u["status"]) for u in res["unclear"]] == [
            (spot, "dismissed"), (res["unclear"][1]["id"], "open")]


# ---- corrections stacked across runs ---------------------------------------------------------------------


class TestStacks:
    def test_a_stack_of_text_fixes_unwinds_after_a_new_run(self, media, stub, monkeypatch):
        _demo(monkeypatch, PUNCT)
        original = raw("a")
        x = by_text()["geldi"]["id"]
        proofread.apply_corrections("r1", [x])
        fixes(monkeypatch, ("geldi.", "Geldi.", "casing", 0.9))
        proofread.analyze_reel("r1")
        y = by_text()["geldi."]["id"]
        proofread.apply_corrections("r1", [y])
        assert texts("a")[6] == " Geldi."
        # x no longer reads as it left its word, but y, applied later, sits on it
        fixes(monkeypatch)
        assert proofread.analyze_reel("r1")["applied_before"] == 2
        statuses = {c["id"]: c["status"] for c in proofread.load_result("r1")["corrections"]}
        assert statuses == {x: "applied", y: "applied"}
        out = proofread.revert_corrections("r1", "all")
        assert out["reverted"] == [y, x] and out["skipped"] == []
        assert raw("a") == original

    def test_an_applied_fix_alone_on_a_changed_word_is_dropped(self, media, stub, monkeypatch):
        _demo(monkeypatch, PUNCT)
        proofread.apply_corrections("r1", "all")
        fixes(monkeypatch, ("geldi.", "Geldi.", "casing", 0.9))
        proofread.analyze_reel("r1")
        y = by_text()["geldi."]["id"]
        proofread.apply_corrections("r1", [y])
        proofread.revert_corrections("r1", [y])  # y is undone: nothing sits on x's word
        p = storage.load_project("a")
        p.segments[0].words[6].text = " geldi!"
        storage.save_project(p)
        fixes(monkeypatch)
        proofread.analyze_reel("r1")
        assert proofread.load_result("r1")["corrections"] == []

    @pytest.mark.parametrize("first,second,word", [
        (("her kes", "Her kes", "casing", 0.9), ("Her kes", "Herkes", "spacing", 0.95), "her kes"),
        (("birşey", "birşey,", "punctuation", 0.9), ("birşey,", "bir şey,", "spacing", 0.95), "birşey"),
    ])
    def test_undoing_a_split_or_join_gives_earlier_fixes_their_words_back(
        self, media, stub, monkeypatch, first, second, word
    ):
        _demo(monkeypatch, first)
        original = raw("a")
        x = by_text()[word]
        proofread.apply_corrections("r1", [x["id"]])
        applied_x = {c["id"]: c for c in proofread.load_result("r1")["corrections"]}[x["id"]]
        fixes(monkeypatch, second)
        proofread.analyze_reel("r1")
        y = by_text()[second[0]]["id"]
        assert proofread.apply_corrections("r1", [y])["applied"] == [y]
        # while y is applied, x refers to y's words without texts: it cannot be undone
        cx = {c["id"]: c for c in proofread.load_result("r1")["corrections"]}[x["id"]]
        assert all(t is None for t in cx["word_texts"])
        out = proofread.revert_corrections("r1", [x["id"]])
        assert out["skipped"] == [{"id": x["id"], "reason": proofread._LATER, "blocked_by": y}]
        # undoing y gives x back exactly its words and texts
        proofread.revert_corrections("r1", [y])
        cx = {c["id"]: c for c in proofread.load_result("r1")["corrections"]}[x["id"]]
        for k in ("words", "word_texts", "start", "end"):
            assert cx[k] == applied_x[k], k
        assert proofread.revert_corrections("r1", [x["id"]])["reverted"] == [x["id"]]
        assert raw("a") == original

    def test_a_stack_with_a_join_unwinds_in_one_call(self, media, stub, monkeypatch):
        _demo(monkeypatch, ("her kes", "Her kes", "casing", 0.9))
        original = raw("a")
        ids = []
        for rule in [("Her kes", "Herkes", "spacing", 0.95), ("Herkes", "Herkes,", "punctuation", 0.9)]:
            ids.append(proofread.apply_corrections("r1", "all")["applied"][0])
            fixes(monkeypatch, rule)
            proofread.analyze_reel("r1")
        ids.append(proofread.apply_corrections("r1", "all")["applied"][0])
        assert texts("a")[:3] == [" merhaba", " Herkes,", " bugün"]
        fixes(monkeypatch)
        assert proofread.analyze_reel("r1")["applied_before"] == 3  # all three stay listed
        out = proofread.revert_corrections("r1", "all")
        assert out["reverted"] == ids[::-1] and out["skipped"] == []
        assert raw("a") == original

    def test_an_older_fix_waits_for_a_later_one_on_the_same_word(self, media, stub, monkeypatch):
        """Undoing the older of two fixes that share a word would put back a
        text the later one never saw, and the later one could then never be
        undone. So the older one is refused until the later one is undone."""
        _demo(monkeypatch, PUNCT)
        original = raw("a")
        x = by_text()["geldi"]["id"]
        proofread.apply_corrections("r1", [x])
        # a later run fixes the word before it and leaves "geldi." as it is
        fixes(monkeypatch, ("aldım geldi.", "aldım, geldi.", "punctuation", 0.9))
        proofread.analyze_reel("r1")
        y = by_text()["aldım geldi."]["id"]
        assert proofread.apply_corrections("r1", [y])["applied"] == [y]
        assert texts("a")[5:] == [" aldım,", " geldi."]
        out = proofread.revert_corrections("r1", [x])
        assert out == {"reverted": [], "unknown": [],
                       "skipped": [{"id": x, "reason": proofread._LATER, "blocked_by": y}]}
        assert texts("a")[5:] == [" aldım,", " geldi."]  # nothing changed
        # one at a time, the later one first
        assert proofread.revert_corrections("r1", [y])["reverted"] == [y]
        assert proofread.revert_corrections("r1", [x])["reverted"] == [x]
        assert raw("a") == original
        # asked for together, both are undone in the right order
        proofread.apply_corrections("r1", [x])
        proofread.apply_corrections("r1", [y])
        assert proofread.revert_corrections("r1", [x, y])["reverted"] == [y, x]
        assert raw("a") == original

    def test_undo_order_is_the_order_of_applying(self, media, stub, monkeypatch):
        _demo(monkeypatch, PUNCT, CASE)
        c = by_text()
        proofread.apply_corrections("r1", [c["geldi"]["id"]])
        proofread.apply_corrections("r1", [c["merhaba"]["id"]])
        res = proofread.load_result("r1")
        seqs = {x["text"]: x["applied_seq"] for x in res["corrections"]}
        assert seqs == {"geldi": 1, "merhaba": 2}
        out = proofread.revert_corrections("r1", "all")
        assert out["reverted"] == [c["merhaba"]["id"], c["geldi"]["id"]]
        assert all("applied_seq" not in x for x in proofread.load_result("r1")["corrections"])


# ---- words a run did not read -----------------------------------------------------------------------------


class TestUnreadWords:
    def test_a_run_without_claude_keeps_everything(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes bugün gittik"))])
        fixes(monkeypatch, CASE, JOIN, ("gittik", "gittik.", "punctuation", 0.9), unclear="bugün",
              candidates=[{"term": "Zhiyun", "heard_as": "jiyun", "note": ""}])
        proofread.analyze_reel("r1")
        c = by_text()
        proofread.apply_corrections("r1", [c["gittik"]["id"]])
        proofread.reject_corrections("r1", [c["merhaba"]["id"]])
        before = proofread.load_result("r1")
        monkeypatch.setenv("KITCUT_STUB_MODE", "exit1")
        monkeypatch.setattr(llm, "_status_cache", None)
        summary = proofread.analyze_reel("r1")
        after = proofread.load_result("r1")
        for k in ("corrections", "unclear", "glossary_candidates", "counts", "created_at"):
            assert after[k] == before[k], k
        assert after["llm"]["used"] is False and summary["engine"] == "none"
        assert "Claude was not used" in after["warnings"][0]
        assert after["warnings"][-1] == "The previous result is kept."
        assert summary["kept"] == 2 and summary["applied_before"] == 1
        # a later run in automatic mode still knows what the user rejected
        monkeypatch.setenv("KITCUT_STUB_MODE", "ok")
        monkeypatch.setattr(llm, "_status_cache", None)
        proofread.proofread_reel("r1", auto_apply=True)
        status = {x["text"]: x["status"] for x in proofread.load_result("r1")["corrections"]}
        assert status == {"merhaba": "rejected", "her kes": "applied", "gittik": "applied"}
        assert texts("a")[0] == " merhaba"

    def test_a_failed_part_keeps_what_was_said_about_its_words(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes geldi")),
                         clip("b", flow("sonra mırıl tekrar gittik", sid=3))])
        fixes(monkeypatch, CASE, JOIN, ("sonra", "Sonra", "casing", 0.9),
              ("tekrar", "tekrar,", "punctuation", 0.9), ("gittik", "gittik.", "punctuation", 0.9),
              unclear="mırıl", candidates=[{"term": "Zhiyun", "heard_as": "jiyun", "note": ""}])
        assert proofread.analyze_reel("r1", max_chunk_words=4)["corrections"] == 5
        assert proofread.load_result("r1")["parts"] == 2
        c = by_text()
        proofread.reject_corrections("r1", [c["tekrar"]["id"]])
        proofread.apply_corrections("r1", [c["gittik"]["id"]])
        before = {x["id"]: x for x in proofread.load_result("r1")["corrections"]}
        spots = proofread.load_result("r1")["unclear"]
        p = storage.load_project("b")
        p.segments[0].words[0].removed = True  # "sonra" is cut: no longer a numbered word
        storage.save_project(p)
        # the part with clip b fails this time; clip a is read again
        monkeypatch.setenv("KITCUT_STUB_FAIL_IF", "### Clip 2 of 2")
        fixes(monkeypatch, ("geldi", "geldi.", "punctuation", 0.9),
              candidates=[{"term": "Sony", "heard_as": "soni", "note": ""}])
        summary = proofread.analyze_reel("r1", max_chunk_words=4)
        res = proofread.load_result("r1")
        assert "1 of 2 parts failed" in res["warnings"][0]
        status = {x["text"]: x["status"] for x in res["corrections"]}
        assert status == {"geldi": "suggested", "tekrar": "rejected", "gittik": "applied"}
        by_id = {x["id"]: x for x in res["corrections"]}
        assert by_id[c["tekrar"]["id"]] == before[c["tekrar"]["id"]]
        assert res["unclear"] == spots
        assert [x["term"] for x in res["glossary_candidates"]] == ["Sony", "Zhiyun"]
        assert (summary["corrections"], summary["kept"], summary["applied_before"]) == (1, 1, 1)
        # once clip b is read again, the new answer replaces the kept items there
        monkeypatch.delenv("KITCUT_STUB_FAIL_IF")
        fixes(monkeypatch, ("tekrar", "tekrar,", "punctuation", 0.9))
        proofread.analyze_reel("r1", max_chunk_words=4)
        res = proofread.load_result("r1")
        assert {x["text"]: (x["id"], x["status"]) for x in res["corrections"]} == {
            "tekrar": (c["tekrar"]["id"], "rejected"), "gittik": (c["gittik"]["id"], "applied")}
        assert res["unclear"] == []


class TestSomeClips:
    """Reading only the clips that are new since the last proofreading, as the
    processing pipeline does."""

    RULES = (CASE, ("sonra", "Sonra", "casing", 0.9), ("gittik", "gittik.", "punctuation", 0.9),
             ("tekrar", "tekrar.", "punctuation", 0.5))

    def test_only_the_given_clips_are_read_and_the_rest_stands(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes")), clip("b", flow("sonra geldik"))])
        fixes(monkeypatch, *self.RULES)
        proofread.analyze_reel("r1")  # by hand, without applying anything
        c = by_text()
        proofread.reject_corrections("r1", [c["merhaba"]["id"]])
        first = proofread.load_result("r1")["read_clips"]
        assert list(first) == ["a", "b"]
        # a new clip; Claude would say the same about the old ones
        storage.save_project(clip("c", flow("tekrar gittik")))
        reel = storage.load_reel("r1")
        reel.clip_ids.append("c")
        storage.save_reel(reel)
        n = len(calls(stub))
        summary = proofread.proofread_reel("r1", auto_apply=True, clip_ids=["c"])
        sent = [x["stdin"] for x in calls(stub)[n:]]
        assert len(sent) == 1 and "gittik" in sent[0]
        assert "merhaba" not in sent[0] and "sonra" not in sent[0]  # not even as context
        assert summary["corrections"] == 2 and summary["words"] == 2
        assert {x["text"] for x in summary["applied"]} == {"gittik"}
        # the old clips: the rejection stands, and a suggestion left there by
        # hand is not applied now (this run did not find it)
        status = {x["text"]: x["status"] for x in proofread.load_result("r1")["corrections"]}
        assert status == {"merhaba": "rejected", "sonra": "suggested", "tekrar": "suggested",
                          "gittik": "applied"}
        assert texts("b") == [" sonra", " geldik"] and texts("c") == [" tekrar", " gittik."]
        assert {x["text"] for x in summary["review"]} == {"sonra", "tekrar"}
        read = proofread.load_result("r1")["read_clips"]
        assert list(read) == ["a", "b", "c"]
        assert read["a"] == first["a"] and read["b"] == first["b"] and read["c"] > first["a"]

    def test_what_counts_as_read(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes")), clip("b", flow("sonra geldik", sid=3)),
                         clip("e")])  # not transcribed yet
        fixes(monkeypatch, *self.RULES)
        monkeypatch.setenv("KITCUT_STUB_FAIL_IF", "### Clip 2 of 3")
        proofread.analyze_reel("r1", max_chunk_words=3)
        res = proofread.load_result("r1")
        assert "1 of 2 parts failed" in res["warnings"][0]
        assert list(res["read_clips"]) == ["a"]  # b's part failed; e has no transcript
        assert proofread.read_clips(res) == res["read_clips"]
        # Claude does not answer at all: nothing new is read, b is still to do
        monkeypatch.setenv("KITCUT_STUB_MODE", "exit1")
        monkeypatch.setattr(llm, "_status_cache", None)
        proofread.analyze_reel("r1", clip_ids=["b"])
        assert list(proofread.load_result("r1")["read_clips"]) == ["a"]
        # a result from before results kept this: every clip counts as read then
        legacy = proofread.load_result("r1")
        del legacy["read_clips"]
        proofread.save_result("r1", legacy)
        assert proofread.read_clips(proofread.load_result("r1")) is None
        assert proofread.read_clips(None) == {}
        monkeypatch.setenv("KITCUT_STUB_MODE", "ok")
        monkeypatch.delenv("KITCUT_STUB_FAIL_IF")
        monkeypatch.setattr(llm, "_status_cache", None)
        proofread.analyze_reel("r1", clip_ids=["b"])
        read = proofread.load_result("r1")["read_clips"]
        assert list(read) == ["a", "b", "e"]
        assert read["a"] == read["e"] == legacy["created_at"] < read["b"]

    def test_the_clips_not_read_yet_are_named(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes")), clip("b", flow("sonra geldik", sid=3)),
                         clip("e")])  # not transcribed yet
        fixes(monkeypatch, *self.RULES)
        assert proofread.unread_clips("r1", None) == []  # nothing was read at all
        proofread.analyze_reel("r1", clip_ids=["a"])
        res = proofread.load_result("r1")
        assert proofread.unread_clips("r1", res) == [{"id": "b", "name": storage.load_project("b").name}]
        with TestClient(app) as client:
            assert [c["id"] for c in client.get("/api/reels/r1/proofread").json()["unread_clips"]] == ["b"]
        proofread.analyze_reel("r1", clip_ids=["b"])
        assert proofread.unread_clips("r1", proofread.load_result("r1")) == []
        # removing words (the clean-up, the editor) leaves nothing unread
        p = storage.load_project("a")
        p.segments[0].words[0].removed = True
        storage.save_project(p)
        assert proofread.unread_clips("r1", proofread.load_result("r1")) == []
        # a clip whose words were recognised again since it was read is to read again
        p = storage.load_project("b")
        p.transcribed_at = proofread.load_result("r1")["read_clips"]["b"] - 1  # before the reading
        storage.save_project(p)
        assert proofread.unread_clips("r1", proofread.load_result("r1")) == []
        p.transcribed_at = time.time()
        storage.save_project(p)
        assert [c["id"] for c in proofread.unread_clips("r1", proofread.load_result("r1"))] == ["b"]
        proofread.analyze_reel("r1", clip_ids=["b"])
        assert proofread.unread_clips("r1", proofread.load_result("r1")) == []
        # a clip transcribed since is to read
        storage.save_project(clip("e", flow("tekrar gittik")))
        assert [c["id"] for c in proofread.unread_clips("r1", proofread.load_result("r1"))] == ["e"]
        # a result from before results named their clips: nothing is called unread
        legacy = proofread.load_result("r1")
        del legacy["read_clips"]
        assert proofread.unread_clips("r1", legacy) == []

    def test_an_undone_correction_is_not_applied_again(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes geldi"))])
        fixes(monkeypatch, CASE, JOIN)
        summary = proofread.proofread_reel("r1", auto_apply=True)
        assert {x["text"] for x in summary["applied"]} == {"merhaba", "her kes"}
        joined = by_text()["her kes"]["id"]
        proofread.revert_corrections("r1", [joined])
        assert by_text()["her kes"]["reverted"] is True
        assert proofread.load_result("r1")["counts"]["auto"] == 0
        # read again (a part that failed before, a run by hand): found again, left alone
        summary = proofread.proofread_reel("r1", auto_apply=True)
        assert summary["applied"] == [] and joined in summary["new"]
        assert by_text()["her kes"]["status"] == "suggested" and by_text()["her kes"]["reverted"] is True
        assert texts("a") == [" Merhaba,", " her", " kes", " geldi"]
        # applied by hand, it is an ordinary correction again
        proofread.apply_corrections("r1", [joined])
        assert "reverted" not in by_text()["her kes"] and texts("a")[1] == " herkes"

    def test_new_clips_without_words(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes")),
                         clip("b", flow("ııı"))])
        p = storage.load_project("b")
        p.segments[0].words[0].removed = True
        storage.save_project(p)
        fixes(monkeypatch, *self.RULES)
        proofread.analyze_reel("r1", clip_ids=["a"])
        n = len(calls(stub))
        summary = proofread.analyze_reel("r1", clip_ids=["b"])
        assert len(calls(stub)) == n  # nothing to ask
        assert summary["words"] == 0 and summary["new"] == []
        assert list(proofread.load_result("r1")["read_clips"]) == ["a", "b"]
        assert by_text()["merhaba"]["status"] == "suggested"


class TestIds:
    def test_a_new_correction_never_takes_an_old_id(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("birşey tekrar geldi"))])
        fixes(monkeypatch, SPLIT, ("tekrar", "tekrar.", "punctuation", 0.9))
        proofread.analyze_reel("r1")
        c = by_text()
        proofread.reject_corrections("r1", [c["tekrar"]["id"]])  # its id names word 1
        proofread.apply_corrections("r1", [c["birşey"]["id"]])  # "tekrar" is word 2 now
        # found again on word 2, and a new correction for word 1 ("şey") with
        # the same replacement: the id the rejected one was given is its own
        fixes(monkeypatch, ("tekrar", "tekrar.", "punctuation", 0.9),
              ("şey", "tekrar.", "misheard", 0.96))
        proofread.analyze_reel("r1")
        res = proofread.load_result("r1")
        got = {x["text"]: (x["id"], x["status"], x["words"]) for x in res["corrections"]}
        assert got["tekrar"] == (c["tekrar"]["id"], "rejected", [[0, 2]])
        assert got["şey"][1:] == ("suggested", [[0, 1]]) and got["şey"][0] != c["tekrar"]["id"]
        assert len({x["id"] for x in res["corrections"]}) == len(res["corrections"]) == 3


# ---- endpoints ---------------------------------------------------------------------------------------------


def _wait_job(client, job_id, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = client.get(f"/api/jobs/{job_id}").json()
        if snap["state"] in ("done", "error"):
            return snap
        time.sleep(0.05)
    raise AssertionError("job did not finish")


class TestEndpoints:
    def test_full_flow(self, media, stub, monkeypatch):
        a = clip("a", flow("merhaba her kes geldi"))
        make_reel("r1", [a])
        original = raw("a")
        fixes(monkeypatch, CASE, JOIN, PUNCT, unclear="geldi")
        with TestClient(app) as client:
            body = client.get("/api/reels/r1/proofread").json()
            assert body["result"] is None and body["job"] is None
            assert body["llm"]["available"] is True

            r = client.post("/api/reels/r1/proofread", json={})
            snap = _wait_job(client, r.json()["job_id"])
            assert snap["state"] == "done" and "3 corrections" in snap["message"]
            assert raw("a") == original  # analysing changes no clip

            res = client.get("/api/reels/r1/proofread").json()["result"]
            assert res["counts"]["suggested"] == 3 and res["counts"]["unclear"] == 1
            ids = {c["text"]: c["id"] for c in res["corrections"]}

            r = client.post("/api/reels/r1/proofread/apply", json={"ids": [ids["her kes"]]})
            assert r.status_code == 200
            body = r.json()
            assert body["proofread"]["applied"] == [ids["her kes"]]
            # the join shifted "geldi": its correction (and unclear spot) moved along
            geldi = next(c for c in body["result"]["corrections"] if c["text"] == "geldi")
            assert geldi["words"] == [[0, 2]] and body["result"]["unclear"][0]["words"] == [[0, 2]]

            r = client.post("/api/reels/r1/proofread/reject", json={"ids": [geldi["id"]]})
            assert r.json()["proofread"]["rejected"] == [geldi["id"]]
            r = client.post("/api/reels/r1/proofread/apply", json={"ids": "all"})
            assert r.json()["proofread"]["applied"] == [ids["merhaba"]]
            assert texts("a") == [" Merhaba,", " herkes", " geldi"]

            r = client.post("/api/reels/r1/proofread/revert", json={"ids": "all"})
            assert len(r.json()["proofread"]["reverted"]) == 2
            assert raw("a") == original
            assert client.post("/api/reels/r1/proofread/revert",
                               json={"ids": "auto"}).status_code == 422

    def test_auto_apply_job(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes bugün"))])
        fixes(monkeypatch, CASE, ("bugün", "dün", "misheard", 0.9))
        with TestClient(app) as client:
            r = client.post("/api/reels/r1/proofread", json={"auto_apply": True})
            snap = _wait_job(client, r.json()["job_id"])
            assert snap["state"] == "done"
            assert "2 corrections, 1 applied, 1 to check" in snap["message"]
        assert texts("a") == [" Merhaba,", " her", " kes", " bugün"]

    def test_a_run_for_only_the_clips_not_read_yet(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes")), clip("b", flow("merhaba geldik", sid=3))])
        fixes(monkeypatch, CASE)
        proofread.analyze_reel("r1", clip_ids=["a"])

        def requests():
            return [json.loads(x)["stdin"] for x in stub.read_text().splitlines()
                    if "### Clip" in json.loads(x).get("stdin", "")]

        before = len(requests())
        with TestClient(app) as client:
            r = client.post("/api/reels/r1/proofread", json={"only_unread": True, "auto_apply": True})
            assert _wait_job(client, r.json()["job_id"])["state"] == "done"
            body = client.get("/api/reels/r1/proofread").json()
            assert body["unread_clips"] == []
            # only clip b was read now: its correction is made, a's waits as before
            assert texts("b")[0] == " Merhaba," and texts("a")[0] == " merhaba"
            assert {c["clip_id"]: c["status"] for c in body["result"]["corrections"]} == {
                "a": "suggested", "b": "applied"}
            # nothing is left to read
            r = client.post("/api/reels/r1/proofread", json={"only_unread": True})
            assert r.status_code == 409 and "proofread already" in r.json()["detail"]
        sent = requests()[before:]
        assert len(sent) == 1 and "### Clip 2 of 2" in sent[0] and "### Clip 1 of 2" not in sent[0]

    def test_only_unread_reads_everything_when_nothing_was_read(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba her kes")), clip("b", flow("merhaba geldik", sid=3))])
        fixes(monkeypatch, CASE)
        with TestClient(app) as client:
            r = client.post("/api/reels/r1/proofread", json={"only_unread": True})
            assert _wait_job(client, r.json()["job_id"])["state"] == "done"
            body = client.get("/api/reels/r1/proofread").json()
            assert sorted(c["clip_id"] for c in body["result"]["corrections"]) == ["a", "b"]
            assert body["unread_clips"] == []

    def test_second_start_returns_the_running_job(self, media, stub, monkeypatch, tmp_path):
        make_reel("r1", [clip("a", flow("merhaba"))])
        fixes(monkeypatch)
        monkeypatch.setenv("KITCUT_STUB_MODE", "slow")
        monkeypatch.setenv("KITCUT_STUB_EVENTS", str(tmp_path / "events"))
        monkeypatch.setenv("KITCUT_STUB_SLEEP", "0.5")
        with TestClient(app) as client:
            first = client.post("/api/reels/r1/proofread").json()
            second = client.post("/api/reels/r1/proofread", json={"auto_apply": True}).json()
            assert second == {"job_id": first["job_id"], "already_running": True}
            assert _wait_job(client, first["job_id"])["state"] == "done"

    def test_errors(self, media, stub):
        make_reel("r1", [clip("a", flow("merhaba"))])
        with TestClient(app) as client:
            assert client.get("/api/reels/nope/proofread").status_code == 404
            assert client.post("/api/reels/nope/proofread").status_code == 404
            for action in ("apply", "revert", "reject"):
                r = client.post(f"/api/reels/r1/proofread/{action}", json={"ids": "all"})
                assert r.status_code == 404
            r = client.post("/api/reels/r1/proofread", json={"min_confidence": 2})
            assert r.status_code == 422

    def test_delete_reel_removes_the_sidecar(self, media, stub, monkeypatch):
        make_reel("r1", [clip("a", flow("merhaba"))])
        fixes(monkeypatch)
        proofread.analyze_reel("r1")
        assert proofread.result_path("r1").exists()
        storage.delete_reel("r1")
        assert not proofread.result_path("r1").exists()


def test_follow_edit_moves_refs():
    items = [
        {"clip_id": "a", "words": [[0, 5]], "word_texts": [" x"]},
        {"clip_id": "a", "words": [[0, 2], [0, 3]], "word_texts": [" her", " kes"],
         "start": 0.6, "end": 1.1},
        {"clip_id": "a", "words": [[1, 5]], "word_texts": [" y"]},
        {"clip_id": "b", "words": [[0, 5]], "word_texts": [" z"]},
    ]
    edit = reeltext.WordEdit("a", 0, 2, 2, [" herkes"], 0.6, 1.1)
    assert reeltext.covers_part(items, edit, ("words",)) is False
    changed = reeltext.follow_edit(items, edit)
    assert [it["words"] for it in items] == [[[0, 4]], [[0, 2]], [[1, 5]], [[0, 5]]]
    assert items[1]["word_texts"] == [" herkes"] and len(changed) == 2
    split = reeltext.WordEdit("a", 0, 2, 1, [" her", " kes"], 0.6, 1.1)
    reeltext.follow_edit(items, split, texts="keep")
    assert items[0]["words"] == [[0, 5]]
    assert items[1]["words"] == [[0, 2], [0, 3]] and items[1]["word_texts"] == [None, None]
    assert reeltext.covers_part(
        [{"clip_id": "a", "words": [[0, 2]]}], reeltext.WordEdit("a", 0, 2, 2, [" x"], 0, 1), ("words",))
