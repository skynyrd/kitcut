"""autoclean: transcript building, chunking, validation, lexicon, analysis,
apply/reject, and the /autoclean endpoints. Storage lives in a temp dir and
Claude is a stub executable (tests/stub_claude.py)."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from app import autoclean, llm, storage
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
    return tmp_path / "calls.jsonl"


@pytest.fixture
def no_llm(monkeypatch):
    stub_claude.clean_env(monkeypatch)
    monkeypatch.setenv("KITCUT_LLM", "off")
    monkeypatch.setattr(llm, "_status_cache", None)


def seg(sid, *words):
    """words: (text, start, end[, removed])"""
    ws = [Word(text=" " + w[0], start=w[1], end=w[2], removed=bool(w[3:] and w[3]))
          for w in words]
    return Segment(id=sid, start=ws[0].start, end=ws[-1].end,
                   text="".join(w.text for w in ws).strip(), words=ws)


def flow(text, t0=0.0, step=0.3, sid=0):
    """A segment of evenly spaced words (0.25 s each, 0.05 s gaps)."""
    words = [(w, round(t0 + i * step, 3), round(t0 + i * step + 0.25, 3))
             for i, w in enumerate(text.split())]
    return seg(sid, *words)


def make_reel(reel_id, clips):
    for p in clips:
        storage.save_project(p)
    storage.save_reel(Reel(id=reel_id, name="r", clip_ids=[p.id for p in clips]))


# ---- transcript & index mapping ------------------------------------------------------


class TestTranscript:
    def test_global_indices_map_back_to_segment_word_pairs(self):
        a = Project(id="a", name="a", source_filename="s", duration=20, segments=[
            seg(0, ("bir", 0.0, 0.2), ("iki", 0.3, 0.5, True), ("üç", 0.6, 0.8)),
            seg(1, ("dört", 1.0, 1.2), ("beş", 1.3, 1.5)),
        ])
        b = Project(id="b", name="b", source_filename="s", duration=20, segments=[
            seg(5, ("altı", 0.0, 0.2), ("yedi", 0.3, 0.5)),
        ])
        t = autoclean.build_transcript([a, b])
        assert t.n_clips == 2
        assert [w.text.strip() for w in t.live] == ["bir", "üç", "dört", "beş", "altı", "yedi"]
        assert [(w.clip_id, w.seg_id, w.word_idx) for w in t.live] == [
            ("a", 0, 0), ("a", 0, 2), ("a", 1, 0), ("a", 1, 1), ("b", 5, 0), ("b", 5, 1),
        ]
        assert [w.gidx for w in t.live] == list(range(6))
        removed = [w for w in t.clips[0].words if w.removed]
        assert len(removed) == 1 and removed[0].gidx == -1 and removed[0].word_idx == 1
        assert [w.clip_pos for w in t.live] == [0, 0, 0, 0, 1, 1]

    def test_split_clip_windows_assign_words_by_midpoint(self):
        segments = [seg(0, ("sol", 1.0, 2.0), ("orta", 9.5, 10.5), ("sağ", 15.0, 16.0))]
        left = Project(id="L", name="L", source_filename="s", duration=40,
                       src_out=10.0, segments=segments)
        right = Project(id="R", name="R", source_filename="s", duration=40,
                        src_in=10.0, segments=[s.model_copy(deep=True) for s in segments])
        t = autoclean.build_transcript([left, right])
        assert [w.text.strip() for w in t.clips[0].words] == ["sol"]
        # midpoint 10.0 is not < src_out → belongs to the right half (merge's rule)
        assert [w.text.strip() for w in t.clips[1].words] == ["orta", "sağ"]
        assert [(w.clip_id, w.word_idx) for w in t.live] == [("L", 0), ("R", 1), ("R", 2)]

    def test_numbered_lines_pauses_and_removed_words(self):
        p = Project(id="a", name="a", source_filename="s", duration=20, segments=[
            seg(0, ("Bugün", 0.0, 0.3), ("size", 0.35, 0.6),  # 0.05 gap: no marker
                ("x", 0.6, 0.7, True), ("y", 0.75, 0.8, True),  # already cut
                ("bugün", 1.5, 1.8),  # 0.7 s pause before it
                ("sizlere", 1.8, 2.09), ("yeni", 2.38, 2.5)),  # 0.29 s: no marker
        ])
        t = autoclean.build_transcript([p])
        lines = autoclean.numbered_lines(t.clips[0].words)
        assert lines == [
            "[0]Bugün [1]size (already cut)",
            "(pause 0.7s)",
            "[2]bugün [3]sizlere [4]yeni",
        ]

    def test_render_chunk_headers_and_readonly_context(self):
        a = Project(id="a", name="a", source_filename="s", duration=20,
                    segments=[flow("bir iki üç dört")])
        b = Project(id="b", name="b", source_filename="s", duration=20,
                    segments=[flow("beş altı yedi")])
        t = autoclean.build_transcript([a, b])
        chunks = autoclean.make_chunks(t, max_words=4, context_words=2)
        assert len(chunks) == 2
        first = autoclean.render_chunk(chunks[0], t.n_clips)
        second = autoclean.render_chunk(chunks[1], t.n_clips)
        assert "### Clip 1 of 2" in first and "[3]dört" in first
        assert "READ-ONLY CONTEXT: the start of the next clip" in first
        assert "beş altı" in first and "[4]" not in first  # context has no indices
        assert "READ-ONLY CONTEXT: the end of the previous clip" in second
        assert "üç dört" in second and "[2]" not in second
        assert "### Clip 2 of 2" in second and "[4]beş" in second


# ---- chunking -------------------------------------------------------------------------


class TestChunking:
    def test_default_chunk_size(self):
        assert autoclean.MAX_CHUNK_WORDS == 2500
        t = self._reel([1500, 1500])
        assert len(autoclean.make_chunks(t)) == 2

    def _reel(self, sizes):
        clips = [
            Project(id=f"c{i}", name="c", source_filename="s", duration=999,
                    segments=[flow(" ".join(f"w{i}_{k}" for k in range(n)))])
            for i, n in enumerate(sizes)
        ]
        return autoclean.build_transcript(clips)

    def test_splits_at_clip_boundaries(self):
        t = self._reel([30, 30, 30, 30])
        chunks = autoclean.make_chunks(t, max_words=70, context_words=5)
        assert [[p.clip_pos for p in c.pieces] for c in chunks] == [[0, 1], [2, 3]]
        assert (chunks[0].lo, chunks[0].hi) == (0, 59)
        assert (chunks[1].lo, chunks[1].hi) == (60, 119)
        assert [w.gidx for w in chunks[1].before] == list(range(55, 60))
        assert [w.gidx for w in chunks[0].after] == list(range(60, 65))
        assert chunks[0].before == [] and chunks[1].after == []

    def test_every_live_word_in_exactly_one_chunk(self):
        t = self._reel([10, 120, 5, 40])
        chunks = autoclean.make_chunks(t, max_words=50, context_words=5)
        seen = [w.gidx for c in chunks for p in c.pieces for w in p.live]
        assert seen == list(range(len(t.live)))
        assert all(c.n_live <= 50 for c in chunks)
        # the 120-word clip was split into continued pieces of one clip
        pieces_of_1 = [p for c in chunks for p in c.pieces if p.clip_pos == 1]
        assert len(pieces_of_1) >= 3
        assert [p.continued for p in pieces_of_1] == [False] + [True] * (len(pieces_of_1) - 1)

    def test_long_clip_split_prefers_a_pause(self):
        # 20 words, a 2 s pause before word 13 (inside the last 30% of a 16-word piece)
        words = [(f"w{k}", k * 0.3 + (2.0 if k >= 13 else 0.0),
                  k * 0.3 + (2.0 if k >= 13 else 0.0) + 0.25) for k in range(20)]
        p = Project(id="c", name="c", source_filename="s", duration=99,
                    segments=[seg(0, *words)])
        t = autoclean.build_transcript([p])
        pieces = autoclean._split_long(t.clips[0].words, 16)
        assert [len(x) for x in pieces] == [13, 7]
        assert autoclean._split_long(t.clips[0].words, 20) == [t.clips[0].words]


# ---- validation & merging ---------------------------------------------------------------


class TestValidation:
    def test_strict_checks(self):
        data = {"removals": [
            {"start": 12, "end": 13, "kind": "retake", "confidence": 0.9, "note": "ok"},
            {"start": 14.0, "end": 14.0, "kind": "filler", "confidence": 1.4, "note": "x"},
            {"start": 9, "end": 12, "kind": "retake", "confidence": 0.9, "note": "out"},
            {"start": 15, "end": 21, "kind": "retake", "confidence": 0.9, "note": "out"},
            {"start": 16, "end": 15, "kind": "retake", "confidence": 0.9, "note": "rev"},
            {"start": 16, "end": 16, "kind": "joke", "confidence": 0.9, "note": "k"},
            {"start": 16, "end": 16, "kind": "filler", "confidence": "high", "note": "c"},
            {"start": "a", "end": 16, "kind": "filler", "confidence": 0.5, "note": "c"},
            {"start": True, "end": 16, "kind": "filler", "confidence": 0.5, "note": "c"},
            "nonsense",
        ]}
        ok, bad = autoclean.validate_removals(data, 10, 20)
        assert [(r.start, r.end, r.kind, r.confidence) for r in ok] == [
            (12, 13, "retake", 0.9), (14, 14, "filler", 1.0),
        ]
        assert len(bad) == 8
        assert autoclean.validate_removals({"nope": 1}, 0, 5) == ([], ["answer had no 'removals' list"])
        assert autoclean.validate_removals(None, 0, 5)[0] == []

    def test_merge_overlaps(self):
        R = autoclean.Range
        merged = autoclean.merge_ranges([
            R(10, 20, "retake", 0.8, "take", "claude"),
            R(15, 15, "filler", 0.95, "ııı", "lexicon"),  # other kind: stays its own
            R(30, 30, "filler", 0.7, "ee", "claude"),
            R(30, 30, "filler", 0.9, "ee", "lexicon"),  # same span: agreement → max
            R(31, 32, "false_start", 0.6, "x", "claude"),  # adjacent, not overlapping
            R(40, 44, "retake", 0.7, "a", "claude"),
            R(43, 50, "retake", 0.9, "b", "claude"),  # different confidence: separate
            R(60, 64, "retake", 0.8, "c", "claude"),
            R(63, 70, "retake", 0.8, "d", "claude"),  # same kind and confidence: joined
            R(80, 85, "false_start", 0.8, "e", "claude"),
            R(81, 81, "false_start", 0.55, "repeat", "lexicon"),  # inside, less sure: absorbed
        ])
        got = [(r.start, r.end, r.kind, r.confidence, r.source) for r in merged]
        assert got == [
            (10, 20, "retake", 0.8, "claude"),
            (15, 15, "filler", 0.95, "lexicon"),
            (30, 30, "filler", 0.9, "claude+lexicon"),
            (31, 32, "false_start", 0.6, "claude"),
            (40, 44, "retake", 0.7, "claude"),
            (43, 50, "retake", 0.9, "claude"),
            (60, 70, "retake", 0.8, "claude"),
            (80, 85, "false_start", 0.8, "claude+lexicon"),
        ]

    def test_sure_range_is_not_swallowed_by_an_unsure_one(self):
        R = autoclean.Range
        for kind in ("filler", "retake"):
            merged = autoclean.merge_ranges([
                R(0, 9, "retake", 0.6, "take", "claude"),
                R(3, 4, kind, 0.95, "ııı", "claude"),
            ])
            assert [(r.start, r.end, r.confidence) for r in merged] == [(0, 9, 0.6), (3, 4, 0.95)]

    def test_suggestions_split_at_clip_boundary_and_map_back(self):
        a = Project(id="a", name="a", source_filename="s", duration=20,
                    segments=[flow("bir iki üç dört", sid=3)])
        b = Project(id="b", name="b", source_filename="s", duration=20,
                    segments=[flow("üç dört beş altı", sid=7)])
        t = autoclean.build_transcript([a, b])
        sugg = autoclean.to_suggestions(
            [autoclean.Range(2, 5, "retake", 0.9, "cross", "claude")], t, context=2
        )
        assert [(s["clip_id"], s["words"], s["text"]) for s in sugg] == [
            ("a", [[3, 2], [3, 3]], "üç dört"),
            ("b", [[7, 0], [7, 1]], "üç dört"),
        ]
        assert sugg[0]["before"] == "bir iki" and sugg[0]["after"] == ""
        assert sugg[1]["before"] == "" and sugg[1]["after"] == "beş altı"
        assert all(s["status"] == "suggested" and not s["flagged"] for s in sugg)
        again = autoclean.to_suggestions(
            [autoclean.Range(2, 5, "retake", 0.5, "other note", "claude")], t
        )
        assert [s["id"] for s in again] == [s["id"] for s in sugg]  # stable ids

    def test_one_suggestion_per_id(self):
        # a range across the clip boundary and a surer one of the same kind
        # inside clip b leave the same words of clip b: listed once, the surer
        a = Project(id="a", name="a", source_filename="s", duration=20,
                    segments=[flow("bir iki üç dört", sid=3)])
        b = Project(id="b", name="b", source_filename="s", duration=20,
                    segments=[flow("üç dört beş altı", sid=7)])
        t = autoclean.build_transcript([a, b])
        merged = autoclean.merge_ranges([
            autoclean.Range(2, 5, "retake", 0.6, "cross", "claude"),
            autoclean.Range(4, 5, "retake", 0.9, "inside", "claude"),
        ])
        assert len(merged) == 2
        sugg = autoclean.to_suggestions(merged, t)
        assert [(s["clip_id"], s["words"], s["confidence"], s["note"]) for s in sugg] == [
            ("a", [[3, 2], [3, 3]], 0.6, "cross"),
            ("b", [[7, 0], [7, 1]], 0.9, "inside"),
        ]

    def test_over_removal_counts_distinct_words(self):
        a = Project(id="a", name="a", source_filename="s", duration=20,
                    segments=[flow("bir iki üç dört beş")])
        t = autoclean.build_transcript([a])
        R = autoclean.Range
        # 3 distinct words (60%) although the two suggestions list 4
        sugg = autoclean.to_suggestions(
            [R(0, 2, "retake", 0.6, "", "claude"), R(1, 1, "filler", 0.9, "", "lexicon")], t
        )
        stats = autoclean.flag_over_removal(sugg, t)
        assert stats[0]["suggested_words"] == 3 and stats[0]["flagged"] is False

    def test_over_removal_is_flagged(self):
        a = Project(id="a", name="a", source_filename="s", duration=20,
                    segments=[flow("bir iki üç dört beş")])
        b = Project(id="b", name="b", source_filename="s", duration=20,
                    segments=[flow("altı yedi sekiz dokuz on")])
        t = autoclean.build_transcript([a, b])
        R = autoclean.Range
        sugg = autoclean.to_suggestions(
            [R(0, 3, "retake", 0.9, "", "claude"), R(5, 5, "filler", 0.9, "", "claude")], t
        )
        stats = autoclean.flag_over_removal(sugg, t)
        assert [s["fraction"] for s in stats] == [0.8, 0.2]
        assert [s["flagged"] for s in sugg] == [True, False]
        assert "80%" in sugg[0]["flag_reason"]


# ---- deterministic pre-pass ---------------------------------------------------------------


class TestLexicon:
    @pytest.mark.parametrize("text,expected", [
        ("ııı", (0.9, True)), ("Iıı,", (0.9, True)), ("Eee...", (0.85, True)),
        ("ee", (0.7, False)), ("hmm", (0.85, True)), ("Hım", (0.8, True)),
        ("öööh", (0.85, True)), ("um,", (0.85, True)), ("uh", (0.85, True)),
        ("erm", (0.8, True)), ("mmm", (0.6, False)),
        ("II", None), ("I", None), ("him", None), ("şey", None), ("e", None),
        ("bugün", None), ("hem", None), ("eh", None), ("...", None),
    ])
    def test_filler_lexicon(self, text, expected):
        assert autoclean.filler_hit(text) == expected

    def _hits(self, text, pauses=()):
        words = []
        t = 0.0
        for i, w in enumerate(text.split()):
            if i in pauses:
                t += 0.8
            words.append((w, round(t, 3), round(t + 0.25, 3)))
            t += 0.3
        p = Project(id="a", name="a", source_filename="s", duration=99,
                    segments=[seg(0, *words)])
        t_ = autoclean.build_transcript([p])
        return [(r.start, r.end, r.kind, r.confidence) for r in autoclean.lexicon_pass(t_)]

    def test_repeats_and_fillers(self):
        assert self._hits("ben ben gittim") == [(0, 0, "false_start", 0.75)]
        assert self._hits("bu bu bu kamera") == [(0, 1, "false_start", 0.75)]
        assert self._hits("kamera kamera güzel") == [(0, 0, "false_start", 0.55)]
        # a pause between the repeats is restart evidence
        assert self._hits("kamera kamera güzel", pauses=(1,)) == [(0, 0, "false_start", 0.7)]
        # deliberate reduplication / emphasis, sentence ends and numbers are not stumbles
        assert self._hits("çok çok güzel yavaş yavaş") == []
        assert self._hits("otomatik netleme. Netleme hızlı") == []
        assert self._hits("2 2") == []
        assert self._hits("ve ııı açıkçası") == [(1, 1, "filler", 0.9)]
        # a repeated filler is reported as fillers only
        assert self._hits("eee eee") == [(0, 0, "filler", 0.85), (1, 1, "filler", 0.85)]

    def test_repeat_across_an_already_cut_word(self):
        p = Project(id="a", name="a", source_filename="s", duration=9, segments=[
            seg(0, ("ben", 0.0, 0.2), ("şey", 0.3, 0.5, True), ("Ben", 0.6, 0.8),
                ("gittim", 0.9, 1.1)),
        ])
        hits = autoclean.lexicon_pass(autoclean.build_transcript([p]))
        assert [(r.start, r.end) for r in hits] == [(0, 0)]


# ---- analysis, apply, reject ------------------------------------------------------------------


def _demo_reel(reel_id="r1"):
    a = Project(id=f"{reel_id}_a", name="A", source_filename="s", duration=30, segments=[
        flow("Merhaba arkadaşlar tekrar ııı bugün kamera", sid=0),
        flow("anlatacağım ben ben aldım", t0=5.0, sid=1),
    ])
    b = Project(id=f"{reel_id}_b", name="B", source_filename="s", duration=30, segments=[
        flow("Sonra tekrar görüşürüz", sid=4),
    ])
    a.segments[0].words[1].removed = True  # "arkadaşlar" already cut
    make_reel(reel_id, [a, b])
    return a, b


class TestAnalyze:
    def test_lexicon_only_when_claude_is_off(self, media, no_llm):
        _demo_reel()
        summary = autoclean.analyze_reel("r1")
        res = autoclean.load_result("r1")
        assert summary["engine"] == "lexicon" and res["engine"] == "lexicon"
        assert res["llm"]["used"] is False
        assert "KITCUT_LLM=off" in res["llm"]["error"]
        assert any("Claude was not used" in w for w in res["warnings"])
        assert [s["text"] for s in res["suggestions"]] == ["ııı", "ben"]
        assert res["read_at"] <= res["created_at"]  # when it read the words, when it was stored
        assert autoclean.result_path("r1").name == "r1.autoclean.json"
        # the sidecar never parses as a reel
        assert [r.id for r in storage.list_reels()] == ["r1"]

    def test_with_claude_stub_merges_model_and_lexicon(self, media, stub, monkeypatch):
        _demo_reel()
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "tekrar,ııı")
        events = []
        autoclean.analyze_reel("r1", progress=lambda v, m="": events.append(v))
        res = autoclean.load_result("r1")
        assert res["engine"] == "claude" and res["llm"]["used"] is True
        assert res["llm"]["chunks"] == 1 and res["llm"]["chunks_ok"] == 1
        assert res["llm"]["models"] == ["stub-model"]
        got = {(s["clip_id"], s["text"]): s for s in res["suggestions"]}
        assert set(got) == {("r1_a", "tekrar"), ("r1_a", "ııı"), ("r1_b", "tekrar")}
        assert got[("r1_a", "ııı")]["source"] == "claude+lexicon"
        # the weak "ben ben" hit was seen by the model and not confirmed → dropped
        assert ("r1_a", "ben") not in got
        assert got[("r1_a", "tekrar")]["words"] == [[0, 2]]
        assert got[("r1_b", "tekrar")]["words"] == [[4, 1]]
        assert events[-1] == 1.0
        # the model saw the already-cut word only as a marker, never with an index
        (call,) = [json.loads(x) for x in stub.read_text().splitlines()]
        assert "(already cut)" in call["stdin"] and "arkadaşlar" not in call["stdin"]
        assert "### Clip 2 of 2" in call["stdin"]

    def test_claude_unavailable_falls_back(self, media, stub, monkeypatch):
        _demo_reel()
        monkeypatch.setenv("KITCUT_STUB_MODE", "is_error0")
        autoclean.analyze_reel("r1")
        res = autoclean.load_result("r1")
        assert res["engine"] == "lexicon"
        assert "not signed in" in res["llm"]["error"]
        assert [s["text"] for s in res["suggestions"]] == ["ııı", "ben"]

    def test_failed_chunk_is_reported(self, media, stub, monkeypatch):
        _demo_reel()
        monkeypatch.setenv("KITCUT_STUB_MODE", "garbage")
        autoclean.analyze_reel("r1")
        res = autoclean.load_result("r1")
        assert res["llm"]["chunks_failed"] == 1 and res["engine"] == "lexicon"
        assert "could not read" in res["llm"]["errors"][0]

    def test_invalid_model_items_are_dropped(self, media, stub, monkeypatch):
        _demo_reel()
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", json.dumps({"removals": [
            {"start": 0, "end": 0, "kind": "filler", "confidence": 0.9, "note": "ok"},
            {"start": 500, "end": 501, "kind": "retake", "confidence": 0.9, "note": "bad"},
        ]}))
        autoclean.analyze_reel("r1")
        res = autoclean.load_result("r1")
        assert res["llm"]["rejected_items"] == ["part 1: range 500-501 outside 0-11"]
        assert "Merhaba" in [s["text"] for s in res["suggestions"]]

    def test_cancel(self, media, no_llm):
        _demo_reel()
        with pytest.raises(autoclean.Cancelled):
            autoclean.analyze_reel("r1", is_cancelled=lambda: True)
        assert autoclean.load_result("r1") is None

    def test_rejected_status_survives_reanalysis(self, media, no_llm):
        _demo_reel()
        autoclean.analyze_reel("r1")
        first = autoclean.load_result("r1")["suggestions"][0]
        autoclean.reject_suggestions("r1", [first["id"]])
        autoclean.analyze_reel("r1")
        again = {s["id"]: s["status"] for s in autoclean.load_result("r1")["suggestions"]}
        assert again[first["id"]] == "rejected"


class TestApply:
    def test_apply_adds_to_removed_set_and_never_unremoves(self, media, no_llm):
        a, _ = _demo_reel()
        autoclean.analyze_reel("r1")
        sugg = {s["text"]: s for s in autoclean.load_result("r1")["suggestions"]}
        out = autoclean.apply_suggestions("r1", [sugg["ııı"]["id"], "ac_unknown"])
        assert out == {"applied": [sugg["ııı"]["id"]], "skipped": [], "unknown": ["ac_unknown"]}
        p = storage.load_project(a.id)
        flags = [w.removed for w in p.segments[0].words]
        assert flags == [False, True, False, True, False, False]  # earlier cut kept
        res = autoclean.load_result("r1")
        status = {s["text"]: s["status"] for s in res["suggestions"]}
        assert status == {"ııı": "applied", "ben": "suggested"}
        # applying again is reported, not repeated
        again = autoclean.apply_suggestions("r1", [sugg["ııı"]["id"]])
        assert again["applied"] == [] and again["skipped"][0]["reason"] == "already applied"

    def test_apply_all_respects_confidence_and_flags(self, media, no_llm):
        _demo_reel()
        autoclean.analyze_reel("r1")
        out = autoclean.apply_suggestions("r1", "all", min_confidence=0.8)
        res = autoclean.load_result("r1")
        by_text = {s["text"]: s for s in res["suggestions"]}
        assert out["applied"] == [by_text["ııı"]["id"]]  # "ben" (0.75) is below 0.8
        # a flagged suggestion is not part of "all"
        res["suggestions"][1]["flagged"] = True
        autoclean.save_result("r1", res)
        assert autoclean.apply_suggestions("r1", "all", min_confidence=0.0)["applied"] == []

    def test_stale_suggestion_is_skipped(self, media, no_llm):
        a, _ = _demo_reel()
        autoclean.analyze_reel("r1")
        sid = next(s["id"] for s in autoclean.load_result("r1")["suggestions"] if s["text"] == "ııı")
        p = storage.load_project(a.id)
        p.segments[0].words[3].text = " eğer"  # re-edited since the analysis
        storage.save_project(p)
        out = autoclean.apply_suggestions("r1", [sid])
        assert out["applied"] == [] and "changed" in out["skipped"][0]["reason"]
        assert storage.load_project(a.id).segments[0].words[3].removed is False

    def test_reject(self, media, no_llm):
        _demo_reel()
        autoclean.analyze_reel("r1")
        autoclean.apply_suggestions("r1", "all", min_confidence=0.85)
        out = autoclean.reject_suggestions("r1", "all")
        statuses = sorted(s["status"] for s in autoclean.load_result("r1")["suggestions"])
        assert statuses == ["applied", "rejected"]  # applied stays applied
        assert len(out["rejected"]) == 1


def _words(project_id, seg_id=0):
    return [w.removed for w in storage.load_project(project_id).segments[seg_id].words]


class TestRevert:
    """Undo of applied suggestions, including suggestions that share words."""

    OVERLAP = json.dumps({"removals": [
        {"start": 0, "end": 3, "kind": "retake", "confidence": 0.6, "note": "take"},
    ]})

    def _overlapping(self, monkeypatch):
        a, _ = _demo_reel()
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", self.OVERLAP)
        autoclean.analyze_reel("r1")
        sugg = {s["kind"]: s for s in autoclean.load_result("r1")["suggestions"]}
        assert set(sugg) == {"retake", "filler"}  # the sure "ııı" kept its own suggestion
        assert sugg["retake"]["text"] == "Merhaba tekrar ııı bugün"
        assert sugg["filler"]["text"] == "ııı" and sugg["filler"]["confidence"] == 0.9
        return a, sugg["retake"]["id"], sugg["filler"]["id"]

    # seg 0 words: Merhaba, arkadaşlar (cut before the analysis), tekrar, ııı, bugün, kamera
    BEFORE = [False, True, False, False, False, False]
    ALL_CUT = [True, True, True, True, True, False]

    def test_apply_records_changed_words_and_revert_restores_them(self, media, stub, monkeypatch):
        a, retake, filler = self._overlapping(monkeypatch)
        autoclean.apply_suggestions("r1", [filler])
        autoclean.apply_suggestions("r1", [retake])
        res = {s["id"]: s for s in autoclean.load_result("r1")["suggestions"]}
        assert res[filler]["changed_words"] == [[0, 3]]
        assert res[retake]["changed_words"] == [[0, 0], [0, 2], [0, 4]]  # ııı was already cut
        assert _words(a.id) == self.ALL_CUT

        # the retake still removes "ııı": reverting the filler keeps it cut
        out = autoclean.revert_suggestions("r1", [filler])
        assert out == {"reverted": [filler], "skipped": [], "unknown": []}
        assert _words(a.id) == self.ALL_CUT
        res = {s["id"]: s for s in autoclean.load_result("r1")["suggestions"]}
        assert res[filler]["status"] == "suggested" and "changed_words" not in res[filler]
        # ...and reverting the retake now restores everything autoclean cut
        autoclean.revert_suggestions("r1", [retake])
        assert _words(a.id) == self.BEFORE  # the word cut before stays cut

    def test_revert_in_the_other_order(self, media, stub, monkeypatch):
        a, retake, filler = self._overlapping(monkeypatch)
        autoclean.apply_suggestions("r1", [retake])
        autoclean.apply_suggestions("r1", [filler])
        autoclean.revert_suggestions("r1", [retake])
        assert _words(a.id) == [False, True, False, True, False, False]  # filler holds ııı
        autoclean.revert_suggestions("r1", [filler])
        assert _words(a.id) == self.BEFORE

    def test_apply_all_then_revert_all(self, media, stub, monkeypatch):
        a, retake, filler = self._overlapping(monkeypatch)
        applied = autoclean.apply_suggestions("r1", "all", min_confidence=0.5)["applied"]
        assert set(applied) == {retake, filler}
        assert autoclean.load_result("r1")["counts"]["applied"] == 2
        out = autoclean.revert_suggestions("r1", "all")
        assert set(out["reverted"]) == {retake, filler}
        assert _words(a.id) == self.BEFORE
        counts = autoclean.load_result("r1")["counts"]
        assert counts["applied"] == 0 and counts["suggested"] == 2

    def test_what_the_user_undid_is_not_applied_again_by_itself(self, media, no_llm):
        a, _ = _demo_reel()
        autoclean.analyze_reel("r1")
        ids = {s["text"]: s["id"] for s in autoclean.load_result("r1")["suggestions"]}
        assert set(autoclean.apply_suggestions("r1", "all", min_confidence=0.5)["applied"]) == set(ids.values())
        autoclean.revert_suggestions("r1", [ids["ııı"]])
        word = lambda: storage.load_project(a.id).segments[0].words[3]  # noqa: E731
        assert word().removed is False
        # an application nobody asked for (a processing run's) leaves it alone,
        # now and after a new analysis has found it again
        assert autoclean.apply_suggestions("r1", "all", min_confidence=0.5, automatic=True)["applied"] == []
        run = autoclean.make_work("r1", use_llm=False, auto_apply=True, min_confidence=0.5)
        assert run(lambda *_: None, lambda: False)["applied"] == 0
        by_id = {s["id"]: s for s in autoclean.load_result("r1")["suggestions"]}
        assert by_id[ids["ııı"]]["status"] == "suggested" and by_id[ids["ııı"]]["undone"] is True
        assert word().removed is False
        # asked for, it is applied, and from then on it is an ordinary suggestion again
        assert autoclean.apply_suggestions("r1", "all", min_confidence=0.5)["applied"] == [ids["ııı"]]
        assert word().removed is True
        assert "undone" not in {s["id"]: s for s in autoclean.load_result("r1")["suggestions"]}[ids["ııı"]]

    def test_revert_skips(self, media, no_llm):
        a, _ = _demo_reel()
        autoclean.analyze_reel("r1")
        ids = {s["text"]: s["id"] for s in autoclean.load_result("r1")["suggestions"]}
        autoclean.apply_suggestions("r1", [ids["ııı"]])
        p = storage.load_project(a.id)
        p.segments[0].words[3].text = " eğer"
        storage.save_project(p)
        out = autoclean.revert_suggestions("r1", [ids["ııı"], ids["ben"], "ac_nope"])
        assert out["reverted"] == [] and out["unknown"] == ["ac_nope"]
        assert {(x["id"], x["reason"]) for x in out["skipped"]} == {
            (ids["ııı"], "transcript changed since the analysis"),
            (ids["ben"], "not applied"),
        }
        assert storage.load_project(a.id).segments[0].words[3].removed is True


class TestReanalysis:
    def test_applied_suggestions_are_carried_forward(self, media, no_llm):
        a, _ = _demo_reel()
        autoclean.analyze_reel("r1")
        ids = {s["text"]: s["id"] for s in autoclean.load_result("r1")["suggestions"]}
        autoclean.apply_suggestions("r1", [ids["ııı"]])
        summary = autoclean.analyze_reel("r1")
        assert summary["applied_before"] == 1
        res = autoclean.load_result("r1")
        by_id = {s["id"]: s for s in res["suggestions"]}
        assert by_id[ids["ııı"]]["status"] == "applied"
        assert by_id[ids["ııı"]]["changed_words"] == [[0, 3]]
        assert by_id[ids["ben"]]["status"] == "suggested"
        assert res["counts"] == {
            "suggested": 1, "applied": 1, "rejected": 0, "flagged": 0, "total": 2,
        }
        # still revertable after the re-analysis
        autoclean.revert_suggestions("r1", [ids["ııı"]])
        assert storage.load_project(a.id).segments[0].words[3].removed is False

    def test_carried_only_while_still_removed_and_unchanged(self, media, no_llm):
        a, _ = _demo_reel()
        autoclean.analyze_reel("r1")
        ids = {s["text"]: s["id"] for s in autoclean.load_result("r1")["suggestions"]}
        autoclean.apply_suggestions("r1", "all", min_confidence=0.5)
        p = storage.load_project(a.id)
        p.segments[0].words[3].removed = False  # the user put "ııı" back by hand
        p.segments[1].words[1].text = " sen"  # and re-typed the cut "ben"
        storage.save_project(p)
        autoclean.analyze_reel("r1")
        res = autoclean.load_result("r1")["suggestions"]
        assert [(s["text"], s["status"]) for s in res] == [("ııı", "suggested")]
        assert ids["ben"] not in {s["id"] for s in res}


class TestUnreadWords:
    """Words Claude did not read in a run keep what Claude said about them."""

    # global indices: clip a 0 Merhaba 1 tekrar 2 ııı 3 bugün 4 kamera | 5 anlatacağım
    # 6 ben 7 ben 8 aldım; clip b 9 Sonra 10 tekrar 11 görüşürüz
    CLAUDE = {"removals": [
        {"start": i, "end": i, "kind": k, "confidence": 0.9, "note": "x"}
        for i, k in [(1, "retake"), (2, "filler"), (4, "retake"), (10, "retake")]
    ]}

    def _first_run(self, monkeypatch):
        _demo_reel()
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", json.dumps(self.CLAUDE))
        autoclean.analyze_reel("r1", max_chunk_words=9)  # clip a, clip b: two parts
        res = autoclean.load_result("r1")
        assert res["parts"] == 2 and res["llm"]["chunks_ok"] == 2
        ids = {(s["clip_id"], s["text"]): s["id"] for s in res["suggestions"]}
        assert {k: s["source"] for k, s in zip(ids, res["suggestions"])} == {
            ("r1_a", "tekrar"): "claude", ("r1_a", "ııı"): "claude+lexicon",
            ("r1_a", "kamera"): "claude", ("r1_b", "tekrar"): "claude"}
        autoclean.reject_suggestions("r1", [ids[("r1_b", "tekrar")], ids[("r1_a", "kamera")],
                                            ids[("r1_a", "ııı")]])
        return ids

    def test_a_failed_run_keeps_claudes_suggestions_and_rejections(self, media, stub, monkeypatch):
        ids = self._first_run(monkeypatch)
        before = {s["id"]: s for s in autoclean.load_result("r1")["suggestions"]}
        monkeypatch.setenv("KITCUT_STUB_MODE", "exit1")
        monkeypatch.setattr(llm, "_status_cache", None)
        summary = autoclean.analyze_reel("r1", max_chunk_words=9)
        res = autoclean.load_result("r1")
        assert res["engine"] == "lexicon" and any("not used" in w for w in res["warnings"])
        got = {s["id"]: s for s in res["suggestions"]}
        for key in [("r1_a", "tekrar"), ("r1_a", "kamera"), ("r1_b", "tekrar")]:
            assert got[ids[key]] == before[ids[key]], key  # Claude's, kept as they were
        # the lexicon ran again: its "ııı" has the same id and replaces the old
        # one, still rejected; the weak "ben ben" is back as nobody checked it
        iii = got[ids[("r1_a", "ııı")]]
        assert (iii["source"], iii["status"]) == ("lexicon", "rejected")
        assert sorted(s["text"] for s in res["suggestions"]) == [
            "ben", "kamera", "tekrar", "tekrar", "ııı"]
        assert summary["kept"] == 3 and len(got) == len(res["suggestions"])
        # the next run (one step, auto-apply) still knows what was rejected
        monkeypatch.setenv("KITCUT_STUB_MODE", "ok")
        monkeypatch.setattr(llm, "_status_cache", None)
        autoclean.make_work("r1", auto_apply=True, min_confidence=0.5)(
            lambda v, m="": None, lambda: False)
        status = {s["id"]: s["status"] for s in autoclean.load_result("r1")["suggestions"]}
        assert status == {ids[("r1_a", "tekrar")]: "applied", ids[("r1_a", "ııı")]: "rejected",
                          ids[("r1_a", "kamera")]: "rejected", ids[("r1_b", "tekrar")]: "rejected"}
        assert _words("r1_b") == [False, False, False]
        assert _words("r1_a") == [False, True, True, False, False, False]

    def test_a_failed_part_keeps_only_its_own_words(self, media, stub, monkeypatch):
        ids = self._first_run(monkeypatch)
        p = storage.load_project("r1_a")
        p.segments[0].words[5].removed = True  # "kamera" cut by hand: no longer numbered
        storage.save_project(p)
        # clip b's part fails; clip a is read again and Claude finds nothing there now
        monkeypatch.setenv("KITCUT_STUB_FAIL_IF", "### Clip 2 of 2")
        monkeypatch.setenv("KITCUT_STUB_OUTPUT", json.dumps({"removals": []}))
        summary = autoclean.analyze_reel("r1", max_chunk_words=9)
        res = autoclean.load_result("r1")
        assert res["llm"]["chunks_failed"] == 1 and "1 of 2 parts failed" in res["warnings"][0]
        got = {(s["clip_id"], s["text"]): (s["id"], s["status"], s["source"])
               for s in res["suggestions"]}
        assert got == {
            ("r1_a", "ııı"): (ids[("r1_a", "ııı")], "rejected", "lexicon"),  # new, same id
            ("r1_b", "tekrar"): (ids[("r1_b", "tekrar")], "rejected", "claude"),  # kept
        }
        assert summary["kept"] == 1

    def test_a_lexicon_only_run_keeps_claudes_suggestions(self, media, stub, monkeypatch):
        ids = self._first_run(monkeypatch)
        autoclean.analyze_reel("r1", use_llm=False)
        got = {(s["clip_id"], s["text"]): (s["id"], s["status"], s["source"])
               for s in autoclean.load_result("r1")["suggestions"]}
        assert got == {
            ("r1_a", "tekrar"): (ids[("r1_a", "tekrar")], "suggested", "claude"),
            ("r1_a", "ııı"): (ids[("r1_a", "ııı")], "rejected", "lexicon"),
            ("r1_a", "kamera"): (ids[("r1_a", "kamera")], "rejected", "claude"),
            ("r1_a", "ben"): (got[("r1_a", "ben")][0], "suggested", "lexicon"),
            ("r1_b", "tekrar"): (ids[("r1_b", "tekrar")], "rejected", "claude"),
        }


# ---- endpoints ----------------------------------------------------------------------------------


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
        a, b = _demo_reel()
        monkeypatch.setenv("KITCUT_STUB_REMOVE", "tekrar")
        with TestClient(app) as client:
            r = client.get("/api/reels/r1/autoclean")
            assert r.status_code == 200
            body = r.json()
            assert body["result"] is None and body["job"] is None
            assert body["llm"]["available"] is True and body["llm"]["version"]

            r = client.post("/api/reels/r1/autoclean", json={})
            assert r.status_code == 200
            snap = _wait_job(client, r.json()["job_id"])
            assert snap["state"] == "done", snap
            # analysing changes no clip
            assert storage.load_project(a.id) == a

            body = client.get("/api/reels/r1/autoclean").json()
            assert body["job"]["state"] == "done"
            sugg = body["result"]["suggestions"]
            ids = {(s["clip_id"], s["text"]): s["id"] for s in sugg}
            assert set(ids) == {("r1_a", "tekrar"), ("r1_a", "ııı"), ("r1_b", "tekrar")}

            r = client.post("/api/reels/r1/autoclean/apply",
                            json={"ids": [ids[("r1_b", "tekrar")]]})
            assert r.status_code == 200
            detail = r.json()
            assert detail["reel"]["id"] == "r1"
            assert [c["id"] for c in detail["clips"]] == ["r1_a", "r1_b"]
            assert detail["autoclean"]["applied"] == [ids[("r1_b", "tekrar")]]
            assert [w.removed for w in storage.load_project(b.id).segments[0].words] == [
                False, True, False,
            ]

            r = client.post("/api/reels/r1/autoclean/reject",
                            json={"ids": [ids[("r1_a", "ııı")]]})
            assert r.status_code == 200
            status = {s["id"]: s["status"] for s in r.json()["result"]["suggestions"]}
            assert status[ids[("r1_a", "ııı")]] == "rejected"

            r = client.post("/api/reels/r1/autoclean/apply",
                            json={"ids": "all", "min_confidence": 0.5})
            assert r.json()["autoclean"]["applied"] == [ids[("r1_a", "tekrar")]]
            assert storage.load_project(a.id).segments[0].words[2].removed is True
            assert storage.load_project(a.id).segments[0].words[3].removed is False  # rejected

    def test_auto_apply_and_revert_endpoint(self, media, no_llm):
        a, _ = _demo_reel()
        with TestClient(app) as client:
            r = client.post("/api/reels/r1/autoclean", json={
                "use_llm": False, "auto_apply": True, "min_confidence": 0.8,
            })
            snap = _wait_job(client, r.json()["job_id"])
            assert snap["state"] == "done" and "1 applied" in snap["message"]
            assert _words(a.id) == [False, True, False, True, False, False]  # ııı cut
            res = client.get("/api/reels/r1/autoclean").json()["result"]
            assert res["counts"]["applied"] == 1 and res["counts"]["suggested"] == 1
            applied = [s["id"] for s in res["suggestions"] if s["status"] == "applied"]

            r = client.post("/api/reels/r1/autoclean/revert", json={"ids": applied + ["x"]})
            assert r.status_code == 200
            body = r.json()
            assert body["reel"]["id"] == "r1" and len(body["clips"]) == 2
            assert body["autoclean"] == {"reverted": applied, "skipped": [], "unknown": ["x"]}
            assert _words(a.id) == [False, True, False, False, False, False]
            r = client.post("/api/reels/r1/autoclean/revert", json={"ids": "all"})
            assert r.json()["autoclean"]["reverted"] == []

    def test_default_start_does_not_apply(self, media, no_llm):
        a, _ = _demo_reel()
        with TestClient(app) as client:
            job = client.post("/api/reels/r1/autoclean").json()
            snap = _wait_job(client, job["job_id"])
            assert snap["state"] == "done" and "applied" not in snap["message"]
        assert _words(a.id) == [False, True, False, False, False, False]

    def test_lexicon_only_request(self, media, stub):
        _demo_reel()
        with TestClient(app) as client:
            job = client.post("/api/reels/r1/autoclean", json={"use_llm": False}).json()
            assert _wait_job(client, job["job_id"])["state"] == "done"
            res = client.get("/api/reels/r1/autoclean").json()["result"]
        assert res["engine"] == "lexicon" and res["llm"]["skipped"] is True
        assert not stub.exists()  # Claude was never called

    def test_errors(self, media, no_llm):
        _demo_reel()
        with TestClient(app) as client:
            assert client.get("/api/reels/nope/autoclean").status_code == 404
            assert client.post("/api/reels/nope/autoclean").status_code == 404
            r = client.post("/api/reels/r1/autoclean/apply", json={"ids": "all"})
            assert r.status_code == 404
            r = client.post("/api/reels/r1/autoclean/reject", json={"ids": ["x"]})
            assert r.status_code == 404
            r = client.post("/api/reels/r1/autoclean/revert", json={"ids": "all"})
            assert r.status_code == 404
            r = client.post("/api/reels/r1/autoclean/apply", json={"ids": "some"})
            assert r.status_code == 422
