"""Subtitles of a reel end to end (app/subtitle_store.py, app/subtitles_api.py):
settings, the build job with and without Claude (a stub CLI), translation
memory and hand edits across rebuilds, the out-of-date check, file
downloads, and the sidecar's place among the reel files. Storage lives in a
temp dir; the real `claude` CLI is never reached."""

from __future__ import annotations

import json
import re
import time
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from app import llm, storage, subtitles_api
from app import subtitle_store as store
from app import subtitles as S
from app.main import app
from app.models import CutRegion, Project, Reel, Segment, Word
from tests import stub_claude
from tests.test_subtitles_translate import ANSWER, calls, numbered

REEL = "r1"
REEL_NAME = "Kamera incelemesi: Şişli çekimi"

CLIP_A = [
    "Bugün size yeni kameramı tanıtacağım.",
    "Önce kutudan çıkaralım, bakalım içinden neler çıkacak.",
    "İki batarya, bir şarj aleti ve kısa bir kullanım kılavuzu var.",
    "Ekran tamamen dönebiliyor.",
    "Bu da vlog çekenler için büyük bir avantaj.",
]
CLIP_B = [
    "Şimdi görüntü kalitesine bakalım.",
    "Gün ışığında renkler gerçekten çok doğal görünüyor.",
    "Akşam ise kamera biraz zorlanıyor ve odak arıyor.",
    "Sizce bu fiyata değer mi?",
    "Yorumlarda yazın, görüşmek üzere.",
]


def clip(cid: str, sentences: list[str], lang: str = "tr", fps: float = 25.0, filler: bool = False) -> Project:
    segs, t = [], 0.5
    for sid, sent in enumerate(sentences):
        ws = []
        for k, tok in enumerate(sent.split()):
            d = max(0.15, len(tok) / 14)
            ws.append(Word(text=" " + tok, start=round(t, 3), end=round(t + d, 3)))
            t += d + 0.05
            if filler and sid == 1 and k == 1:  # "ııı" removed in the editor, and a long pause
                ws.append(Word(text=" ııı", start=round(t, 3), end=round(t + 0.4, 3), removed=True))
                t += 0.45
        segs.append(Segment(id=sid, start=ws[0].start, end=ws[-1].end, text=sent, words=ws))
        t += 0.6
    return Project(id=cid, name=f"Klip {cid}", source_filename=f"{cid}.mov", duration=round(t + 1.0, 3),
                   fps=fps, language=lang, segments=segs)


def make_reel(*clips: Project) -> None:
    for p in clips:
        storage.save_project(p)
    storage.save_reel(Reel(id=REEL, name=REEL_NAME, clip_ids=[p.id for p in clips]))


def demo_reel(lang_b: str = "tr") -> tuple[Project, Project]:
    a = clip("a", CLIP_A, filler=True)
    b = clip("b", CLIP_B, lang=lang_b, fps=29.97)
    b.cuts = [CutRegion(id="cut1", start=b.segments[1].end + 0.1, end=b.segments[2].start - 0.1)]
    make_reel(a, b)
    return a, b


def edit_word(clip_id: str, seg: int, idx: int, text: str) -> None:
    p = storage.load_project(clip_id)
    p.segments[seg].words[idx].text = " " + text
    storage.save_project(p)


def wait_job(client, job_id, timeout=20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = client.get(f"/api/jobs/{job_id}").json()
        if snap["state"] in ("done", "error"):
            return snap
        time.sleep(0.03)
    raise AssertionError("job did not finish")


def build(client, **body) -> dict:
    r = client.post(f"/api/reels/{REEL}/subtitles/build", json=body or None)
    assert r.status_code == 200, r.text
    snap = wait_job(client, r.json()["job_id"])
    assert snap["state"] == "done", snap
    return r.json()


def get(client) -> dict:
    r = client.get(f"/api/reels/{REEL}/subtitles")
    assert r.status_code == 200, r.text
    return r.json()


def set_languages(client, langs) -> dict:
    r = client.put(f"/api/reels/{REEL}/subtitles/settings", json={"languages": langs})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(autouse=True)
def never_real_claude(monkeypatch):
    stub_claude.clean_env(monkeypatch)
    monkeypatch.setenv("KITCUT_LLM", "off")
    monkeypatch.setattr(llm, "_status_cache", None)
    subtitles_api._build_jobs.clear()
    store._FP_CACHE.clear()


@pytest.fixture
def media(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(storage, "REELS_DIR", tmp_path / "media" / "reels")
    return tmp_path / "media"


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


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---- settings -------------------------------------------------------------------------------


class TestSettings:
    def test_before_any_build(self, media, client):
        demo_reel()
        body = get(client)
        assert body["built"] is False and body["tracks"] == {} and body["out_of_date"] is None
        assert body["spoken"] == "tr"
        assert body["settings"]["languages"] == ["tr"] and body["settings"]["languages_auto"] is True
        assert body["settings"]["rules"]["max_chars"] == 42
        assert body["job"] is None and "llm" not in body

    def test_change_and_validate(self, media, client):
        demo_reel()
        r = client.put(f"/api/reels/{REEL}/subtitles/settings",
                       json={"languages": ["tr", "en"], "rules": {"max_chars": 37, "max_cps": 15}})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["settings"]["languages"] == ["tr", "en"]
        assert body["settings"]["rules"]["max_chars"] == 37 and body["settings"]["rules"]["max_lines"] == 2
        assert body["llm"]["available"] is False  # a translation is configured: Claude's status is shown
        side = json.loads(store.sidecar_path(REEL).read_text(encoding="utf-8"))
        assert side["settings"]["rules"] == {"max_chars": 37, "max_cps": 15.0}  # only what differs
        r = client.put(f"/api/reels/{REEL}/subtitles/settings", json={"rules": {"max_lines": 1}})
        assert r.json()["settings"]["rules"]["max_chars"] == 37  # partial changes keep the rest
        r = client.put(f"/api/reels/{REEL}/subtitles/settings", json={"reset_rules": True})
        assert r.json()["settings"]["rules"] == store.CueRules().to_dict()
        assert r.json()["settings"]["languages"] == ["tr", "en"]

    def test_back_to_automatic_languages(self, media, client):
        demo_reel()
        set_languages(client, ["tr", "en"])
        r = client.put(f"/api/reels/{REEL}/subtitles/settings", json={"auto_languages": True})
        assert r.status_code == 200, r.text
        assert r.json()["settings"]["languages"] == ["tr"] and r.json()["settings"]["languages_auto"] is True
        assert json.loads(store.sidecar_path(REEL).read_text(encoding="utf-8"))["settings"]["languages"] is None
        # automatic follows the spoken language when the transcripts change language
        for cid in ("a", "b"):
            p = storage.load_project(cid)
            p.language = "en"
            storage.save_project(p)
        assert get(client)["settings"]["languages"] == ["en"]
        r = client.put(f"/api/reels/{REEL}/subtitles/settings", json={"auto_languages": True, "languages": ["tr"]})
        assert r.status_code == 400 and "either" in r.json()["detail"]

    @pytest.mark.parametrize("body,msg", [
        ({"languages": []}, "non-empty"),
        ({"languages": ["xx"]}, "unknown subtitle language"),
        ({"languages": ["tr", "TR"]}, "twice"),
        ({"languages": ["tr", "en", "de", "fr", "es"]}, "at most"),
        ({"rules": {"max_chars": 5}}, "between"),
        ({"rules": {"font": 3}}, "unknown subtitle rule"),
        ({"rules": {"min_duration": 2.5, "max_duration": 2.0}}, "shorter"),
    ])
    def test_bad_settings_are_refused(self, media, client, body, msg):
        demo_reel()
        r = client.put(f"/api/reels/{REEL}/subtitles/settings", json=body)
        assert r.status_code == 400 and msg in r.json()["detail"], r.text

    def test_unknown_reel(self, media, client):
        assert client.get("/api/reels/nope/subtitles").status_code == 404
        assert client.post("/api/reels/nope/subtitles/build").status_code == 404
        assert client.get("/api/reels/nope/subtitles/tr.srt").status_code == 404


# ---- building -------------------------------------------------------------------------------------


class TestBuild:
    def test_spoken_language_without_claude(self, media, client):
        a, b = demo_reel()
        r = build(client)
        assert "warning" not in r
        body = get(client)
        assert body["built"] and body["built_spoken"] == "tr"
        assert body["job"]["state"] == "done" and body["job"]["result"]["cues"] == body["counts"]["cues"]
        cues = body["tracks"]["tr"]["cues"]
        assert body["tracks"]["tr"]["kind"] == "spoken" and len(cues) >= 8
        text = " ".join(c["text"] for c in cues)
        assert "ııı" not in text  # removed in the editor
        assert text == " ".join(" ".join(s.split()) for s in CLIP_A + CLIP_B)
        assert body["warnings"] == [] and body["out_of_date"] == {"stale": False, "reasons": []}
        # on the timeline's frame grid (the first clip's: 25 fps), no overlaps
        assert body["frame"][0] / body["frame"][1] == 1 / 25
        for c, d in zip(cues, cues[1:]):
            assert d["start"] >= c["end"] + 2 / 25 - 1e-6
        for c in cues:
            assert abs(c["start"] * 25 - round(c["start"] * 25)) < 1e-3
        # the second clip starts right after the first one's last kept frame
        first_b = next(c for c in cues if c["text"].startswith("Şimdi"))
        pieces = S.pieces_from_cuts([(a, None), (b, None)])
        b_start = next(p.out_start for p in pieces if p.clip_id == "b")
        assert b_start - 0.08 - 1e-6 <= first_b["start"] <= b_start + b.segments[0].start + 0.05

    def test_translation_wanted_but_claude_unavailable(self, media, client):
        demo_reel()
        set_languages(client, ["tr", "en"])
        r = build(client)
        assert r["warning"] == (
            "English subtitles need Claude, which is not available: Claude is turned off for kitcut "
            "(KITCUT_LLM=off). Only the Turkish subtitles (and earlier translations) will be built."
        )
        body = get(client)
        assert body["tracks"]["tr"]["counts"]["cues"] >= 8
        en = body["tracks"]["en"]
        assert en["kind"] == "translation"
        assert all(c["flags"] == ["untranslated"] and c["text"] == "" for c in en["cues"])
        assert en["counts"]["untranslated"] == len(en["cues"])
        assert any("KITCUT_LLM=off" in w for w in body["warnings"])
        srt = client.get(f"/api/reels/{REEL}/subtitles/en.srt")
        assert srt.status_code == 200 and srt.text == ""  # no empty cues in the file

    def test_translation_with_claude(self, media, client, stub):
        demo_reel()
        set_languages(client, ["tr", "en"])
        r = build(client)
        assert "warning" not in r
        body = get(client)
        tr_cues, en_cues = body["tracks"]["tr"]["cues"], body["tracks"]["en"]["cues"]
        assert len(en_cues) == len(tr_cues)
        for s, t in zip(tr_cues, en_cues):
            assert t["id"] == s["id"] and t["start"] == s["start"] and t["end"] >= s["end"]
            assert t["text"] == "EN " + s["text"] or t["text"].startswith("EN ")
            assert t["origin"] == "claude" and t["source_text"] == s["text"]
            assert all(len(x) <= 42 for x in t["lines"]) and len(t["lines"]) <= 2
        assert body["counts"]["untranslated"] == 0
        assert body["translation"]["en"]["calls"] == 1
        assert body["llm"]["available"] is True
        assert len(calls(stub)) == 1

    def test_english_only_for_a_turkish_video(self, media, client, stub):
        demo_reel()
        set_languages(client, ["en"])
        build(client)
        body = get(client)
        assert list(body["tracks"]) == ["en"] and body["built_spoken"] == "tr"
        assert all(c["text"].startswith("EN ") for c in body["tracks"]["en"]["cues"])

    def test_already_running(self, media, client, stub, tmp_path, monkeypatch):
        demo_reel()
        set_languages(client, ["tr", "en"])
        monkeypatch.setenv("KITCUT_STUB_MODE", "slow")
        monkeypatch.setenv("KITCUT_STUB_SLEEP", "0.8")
        monkeypatch.setenv("KITCUT_STUB_EVENTS", str(tmp_path / "events.txt"))
        first = client.post(f"/api/reels/{REEL}/subtitles/build").json()
        second = client.post(f"/api/reels/{REEL}/subtitles/build").json()
        assert second == {"job_id": first["job_id"], "already_running": True}
        assert wait_job(client, first["job_id"])["state"] == "done"
        third = client.post(f"/api/reels/{REEL}/subtitles/build").json()
        assert third["job_id"] != first["job_id"] and "already_running" not in third
        wait_job(client, third["job_id"])

    def test_cancel(self, media, client, stub, tmp_path, monkeypatch):
        demo_reel()
        set_languages(client, ["tr", "en"])
        events = tmp_path / "events.txt"
        monkeypatch.setenv("KITCUT_STUB_MODE", "slow")
        monkeypatch.setenv("KITCUT_STUB_SLEEP", "5")
        monkeypatch.setenv("KITCUT_STUB_EVENTS", str(events))
        job_id = client.post(f"/api/reels/{REEL}/subtitles/build").json()["job_id"]
        deadline = time.monotonic() + 10
        while not (events.exists() and "start" in events.read_text()):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        t = time.monotonic()
        assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
        snap = wait_job(client, job_id)
        assert snap["state"] == "error" and "cancelled" in snap["error"]
        assert time.monotonic() - t < 4  # the Claude call was stopped, not waited for
        body = get(client)
        assert body["built"] is False  # nothing half-built was stored

    def test_make_work_for_a_pipeline(self, media):
        demo_reel()
        seen = []
        summary = store.make_work(REEL)(lambda v, m="": seen.append(v), lambda: False)
        assert summary["spoken"] == "tr" and summary["cues"] >= 8
        assert summary["tracks"]["tr"]["cues"] == summary["cues"]
        assert seen[-1] == 1.0 and seen == sorted(seen)
        with pytest.raises(store.Cancelled):
            store.make_work(REEL)(lambda v, m="": None, lambda: True)

    def test_empty_reel_builds_with_a_warning(self, media, client):
        p = Project(id="e", name="e", source_filename="e.mov", duration=10.0, fps=25.0, language="tr")
        make_reel(p)
        build(client)
        body = get(client)
        assert body["counts"]["cues"] == 0 and "transcribe" in body["warnings"][0]


# ---- translation memory and hand edits ------------------------------------------------------------


def en_cues(client) -> list[dict]:
    return get(client)["tracks"]["en"]["cues"]


class TestMemory:
    def test_unchanged_cues_are_not_sent_again(self, media, client, stub):
        demo_reel()
        set_languages(client, ["tr", "en"])
        build(client)
        before = en_cues(client)
        build(client)
        assert len(calls(stub)) == 1  # everything came from the memory
        after = en_cues(client)
        assert [c["text"] for c in after] == [c["text"] for c in before]
        assert all(c["origin"] == "memory" for c in after)
        assert get(client)["translation"]["en"]["requested"] == 0

    def test_a_changed_sentence_is_the_only_thing_sent(self, media, client, stub):
        demo_reel()
        set_languages(client, ["tr", "en"])
        build(client)
        edit_word("b", 1, 0, "Gündüz")  # "Gün ışığında ..." -> "Gündüz ışığında ..."
        stale = get(client)["out_of_date"]
        assert stale["stale"] and "Klip b" in stale["reasons"][0]
        build(client)
        new_calls = calls(stub)[1:]
        assert len(new_calls) == 1
        sent = numbered(new_calls[0]["stdin"])
        assert len(sent) == 1 and "Gündüz ışığında" in sent[0]
        cues = en_cues(client)
        assert any(c["text"].startswith("EN Gündüz") for c in cues)
        assert sum(c["origin"] == "claude" for c in cues) == 1

    def test_hand_edits_survive_rebuilds(self, media, client, stub):
        demo_reel()
        set_languages(client, ["tr", "en"])
        build(client)
        cue = next(c for c in en_cues(client) if "Ekran tamamen" in c["source_text"])
        r = client.put(f"/api/reels/{REEL}/subtitles/en/cues/{cue['id']}",
                       json={"text": "The  screen flips all the way round."})
        assert r.status_code == 200, r.text
        assert r.json()["cue"]["text"] == "The screen flips all the way round."
        assert r.json()["cue"]["origin"] == "edited" and r.json()["counts"]["edited"] == 1
        edit_word("b", 1, 0, "Gündüz")  # something else changes
        monkeypatch_rules = client.put(f"/api/reels/{REEL}/subtitles/settings", json={"rules": {"max_chars": 38}})
        assert monkeypatch_rules.status_code == 200
        build(client)
        cues = {c["id"]: c for c in en_cues(client)}
        assert cues[cue["id"]]["text"] == "The screen flips all the way round."
        assert cues[cue["id"]]["origin"] == "edited"
        assert not any("Ekran tamamen" in x for c in calls(stub)[1:] for x in numbered(c["stdin"]))

    def test_an_edit_follows_its_words_when_the_cue_changes(self, media, client, stub):
        demo_reel()
        set_languages(client, ["tr", "en"])
        build(client)
        cue = next(c for c in en_cues(client) if "Ekran tamamen" in c["source_text"])
        client.put(f"/api/reels/{REEL}/subtitles/en/cues/{cue['id']}", json={"text": "The screen flips fully."})
        edit_word("a", 3, 1, "neredeyse")  # "Ekran tamamen ..." -> "Ekran neredeyse ..."
        build(client)
        c = next(c for c in en_cues(client) if "Ekran neredeyse" in c["source_text"])
        assert c["text"] == "The screen flips fully." and c["origin"] == "edited"
        assert "source_changed" in c["flags"]
        assert not any("Ekran neredeyse" in x for k in calls(stub)[1:] for x in numbered(k["stdin"]))

    def test_cues_with_the_same_key_are_asked_once_and_read_the_same(self, media, client, stub, monkeypatch):
        # the same sentence said in both videos: same text, same (no) sentence context
        a = clip("a", CLIP_A + ["Bu kısım gerçekten çok önemli."])
        b = clip("b", ["Bu kısım gerçekten çok önemli."] + CLIP_B, fps=29.97)
        make_reel(a, b)
        set_languages(client, ["tr", "en"])
        monkeypatch.setenv("SUBS_MODE", "numbered")  # every answer is told apart
        build(client)
        (call,) = calls(stub)
        assert sum("Bu kısım gerçekten çok önemli." in x for x in numbered(call["stdin"])) == 1
        en = en_cues(client)
        same = [c for c in en if c["source_text"] == "Bu kısım gerçekten çok önemli."]
        assert len(same) == 2 and same[0]["text"] == same[1]["text"]
        assert get(client)["translation"]["en"]["requested"] == len(en) - 1
        # building again asks nothing and shows the same
        build(client)
        shown = [{k: v for k, v in c.items() if k != "origin"} for c in en_cues(client)]
        assert len(calls(stub)) == 1 and shown == [{k: v for k, v in c.items() if k != "origin"} for c in en]
        # a hand edit of one of them is the text of both
        r = client.put(f"/api/reels/{REEL}/subtitles/en/cues/{same[0]['id']}", json={"text": "This part matters."})
        assert r.status_code == 200
        assert [c["text"] for c in en_cues(client) if c["source_text"] == same[0]["source_text"]] == [
            "This part matters.", "This part matters."]

    def test_retranslate_asks_again_but_keeps_hand_edits(self, media, client, stub, monkeypatch):
        demo_reel()
        set_languages(client, ["tr", "en"])
        build(client)
        first = en_cues(client)
        edited = first[2]
        client.put(f"/api/reels/{REEL}/subtitles/en/cues/{edited['id']}", json={"text": "My own words."})
        monkeypatch.setenv("SUBS_MODE", "alt")
        r = client.post(f"/api/reels/{REEL}/subtitles/build", json={"retranslate": True})
        assert wait_job(client, r.json()["job_id"])["state"] == "done"
        sent = numbered(calls(stub)[1]["stdin"])
        assert len(sent) == len(first) - 1 and not any(edited["source_text"] in x for x in sent)
        again = en_cues(client)
        for c in again:
            if c["id"] == edited["id"]:
                assert c["text"] == "My own words." and c["origin"] == "edited"
            else:
                assert c["text"].startswith("ALT ") and c["origin"] == "claude"
        # the new translations are what the memory holds now
        build(client)
        assert len(calls(stub)) == 2 and [c["text"] for c in en_cues(client)] == [c["text"] for c in again]

    def test_retranslate_without_claude_keeps_the_earlier_translations(self, media, client, stub, monkeypatch):
        demo_reel()
        set_languages(client, ["tr", "en"])
        build(client)
        before = [c["text"] for c in en_cues(client)]
        monkeypatch.setenv("KITCUT_LLM", "off")
        summary = store.build_reel_subtitles(REEL, retranslate=True)
        assert [c["text"] for c in en_cues(client)] == before
        assert any("kept their earlier translation" in w for w in summary["warnings"])
        # with translation off for the build, retranslate changes nothing
        summary = store.build_reel_subtitles(REEL, translate=False, retranslate=True)
        assert [c["text"] for c in en_cues(client)] == before and summary["warnings"] == []

    def test_reset_goes_back_to_the_machine_translation(self, media, client, stub):
        demo_reel()
        set_languages(client, ["tr", "en"])
        build(client)
        cue = en_cues(client)[0]
        client.put(f"/api/reels/{REEL}/subtitles/en/cues/{cue['id']}", json={"text": "Hand made."})
        r = client.put(f"/api/reels/{REEL}/subtitles/en/cues/{cue['id']}", json={"reset": True})
        assert r.json()["cue"]["text"] == cue["text"] and r.json()["cue"]["origin"] == "memory"

    def test_edit_refusals(self, media, client, stub):
        demo_reel()
        set_languages(client, ["tr", "en"])
        url = f"/api/reels/{REEL}/subtitles/en/cues/x"
        assert client.put(url, json={"text": "a"}).status_code == 404  # nothing built yet
        build(client)
        tr_cue = get(client)["tracks"]["tr"]["cues"][0]
        r = client.put(f"/api/reels/{REEL}/subtitles/tr/cues/{tr_cue['id']}", json={"text": "x"})
        assert r.status_code == 409 and "transcript" in r.json()["detail"]
        en_cue = en_cues(client)[0]
        r = client.put(f"/api/reels/{REEL}/subtitles/en/cues/{en_cue['id']}", json={"text": "   "})
        assert r.status_code == 400 and "empty" in r.json()["detail"]
        assert client.put(f"/api/reels/{REEL}/subtitles/en/cues/nope", json={"text": "a"}).status_code == 404
        assert client.put(f"/api/reels/{REEL}/subtitles/de/cues/{en_cue['id']}", json={"text": "a"}).status_code == 404

    def test_mixed_language_reel(self, media, client, stub):
        _a, b = demo_reel(lang_b="en")
        # clip b speaks English: its cues are copied into the English track
        b.segments = clip("b", ["Now let's look at the image quality.", "In daylight the colours look natural.",
                                "At night the camera struggles a little.", "Is it worth the price?"],
                          lang="en", fps=29.97).segments
        b.cuts = []
        storage.save_project(b)
        set_languages(client, ["tr", "en"])
        build(client)
        body = get(client)
        assert body["built_spoken"] == "tr"
        en = body["tracks"]["en"]["cues"]
        same = [c for c in en if c["origin"] == "same_language"]
        assert same and all(c["text"] == c["source_text"] for c in same)
        sent = numbered(calls(stub)[0]["stdin"])
        assert not any("daylight" in x for x in sent)
        r = client.put(f"/api/reels/{REEL}/subtitles/en/cues/{same[0]['id']}", json={"text": "x"})
        assert r.status_code == 409
        # line breaks of the English cues follow English rules
        tr_track = body["tracks"]["tr"]["cues"]
        assert any(c["lang"] == "en" for c in tr_track) and any(c["lang"] == "tr" for c in tr_track)


# ---- out of date ------------------------------------------------------------------------------------


class TestOutOfDate:
    def test_what_marks_the_subtitles_stale(self, media, client):
        demo_reel()
        build(client)
        assert get(client)["out_of_date"]["stale"] is False
        # saving a clip without changing what the subtitles use
        p = storage.load_project("a")
        p.name = "renamed"
        time.sleep(0.01)
        storage.save_project(p)
        assert get(client)["out_of_date"]["stale"] is False
        # a word removed in the editor
        p.segments[0].words[1].removed = True
        storage.save_project(p)
        stale = get(client)["out_of_date"]
        assert stale["stale"] and "transcript or the cuts" in stale["reasons"][0]
        build(client)
        assert get(client)["out_of_date"]["stale"] is False
        # a new cut
        p = storage.load_project("b")
        p.cuts.append(CutRegion(id="c9", start=0.0, end=0.3))
        storage.save_project(p)
        assert get(client)["out_of_date"]["stale"]
        build(client)
        # settings
        client.put(f"/api/reels/{REEL}/subtitles/settings", json={"rules": {"max_chars": 30}})
        assert get(client)["out_of_date"]["reasons"] == ["the subtitle settings changed"]
        client.put(f"/api/reels/{REEL}/subtitles/settings", json={"reset_rules": True})
        assert get(client)["out_of_date"]["stale"] is False
        # clip order
        storage.save_reel(Reel(id=REEL, name=REEL_NAME, clip_ids=["b", "a"]))
        assert get(client)["out_of_date"]["reasons"] == ["videos were added, removed or reordered"]
        storage.save_reel(Reel(id=REEL, name=REEL_NAME, clip_ids=["a", "b"]))
        assert get(client)["out_of_date"]["stale"] is False

    def test_a_timeline_of_its_own_and_its_tag(self, media, client):
        a, b = demo_reel()
        clips = [(a, None), (b, None)]
        pieces = S.pieces_from_cuts(clips)
        # another edit: the second clip's first piece is left out
        drop = next(k for k, p in enumerate(pieces) if p.clip_id == "b")
        shift = pieces[drop].out_end - pieces[drop].out_start
        other = [S.Piece(p.clip_id, p.src_in, p.src_out, p.out_start - (shift if k > drop else 0))
                 for k, p in enumerate(pieces) if k != drop]
        timeline = S.Timeline(other, S.sequence_frame(clips), "plan-1")
        store.build_reel_subtitles(REEL, timeline=timeline)
        body = store.payload(REEL, timeline_tag="plan-1")
        assert body["out_of_date"] == {"stale": False, "reasons": []}
        texts = " ".join(c["text"] for c in body["tracks"]["tr"]["cues"])
        assert "Şimdi görüntü kalitesine bakalım." not in texts  # in the piece that was left out
        later = next(c for c in body["tracks"]["tr"]["cues"] if c["text"].startswith("Sizce"))
        store.build_reel_subtitles(REEL)
        by_cuts = next(c for c in get(client)["tracks"]["tr"]["cues"] if c["text"].startswith("Sizce"))
        assert later["start"] == pytest.approx(by_cuts["start"] - shift, abs=0.04)
        # the tag of the build is compared only when a current tag is given
        assert store.out_of_date(REEL)["stale"] is False
        assert store.out_of_date(REEL, timeline_tag="plan-1")["reasons"] == ["the edit changed"]
        store.build_reel_subtitles(REEL, timeline=timeline)
        assert store.out_of_date(REEL, timeline_tag="plan-2")["reasons"] == ["the edit changed"]
        assert store.payload(REEL, timeline_tag="plan-1")["out_of_date"]["stale"] is False

    def test_glossary_counts_only_for_translations(self, media, client):
        demo_reel()
        build(client)
        (media / "glossary.json").write_text(json.dumps({"terms": [{"term": "Sony"}]}), encoding="utf-8")
        assert get(client)["out_of_date"]["stale"] is False
        set_languages(client, ["tr", "en"])
        build(client)
        assert get(client)["out_of_date"]["stale"] is False
        (media / "glossary.json").write_text(json.dumps({"terms": [{"term": "Canon"}]}), encoding="utf-8")
        assert get(client)["out_of_date"]["reasons"] == ["the glossary changed"]

    def test_a_check_reads_only_changed_project_files(self, media, client, monkeypatch):
        demo_reel()
        build(client)
        loads = []
        real = storage.load_project
        monkeypatch.setattr(storage, "load_project", lambda cid: (loads.append(cid), real(cid))[1])
        store.out_of_date(REEL)
        assert loads == []
        p = real("a")
        p.name = "x"
        storage.save_project(p)
        store.out_of_date(REEL)
        assert loads == ["a"]


# ---- files and the reel ------------------------------------------------------------------------------


class TestFiles:
    def test_downloads(self, media, client):
        demo_reel()
        assert client.get(f"/api/reels/{REEL}/subtitles/tr.srt").status_code == 404
        build(client)
        r = client.get(f"/api/reels/{REEL}/subtitles/tr.srt")
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/x-subrip; charset=utf-8"
        cd = r.headers["content-disposition"]
        assert 'filename="Kamera incelemesi_ Sisli cekimi.tr.srt"' in cd
        assert "filename*=UTF-8''" + quote(f"{REEL_NAME}.tr.srt", safe="") in cd
        assert "x-subtitles-out-of-date" not in r.headers
        text = r.content.decode("utf-8")
        blocks = text.strip().split("\n\n")
        assert blocks[0].startswith("1\n00:00:00,")
        for n, block in enumerate(blocks, start=1):
            head, stamps, *lines = block.split("\n")
            assert head == str(n) and 1 <= len(lines) <= 2 and all(lines)
            assert re.fullmatch(r"\d\d:\d\d:\d\d,\d\d\d --> \d\d:\d\d:\d\d,\d\d\d", stamps)
        assert "Şimdi görüntü kalitesine bakalım." in text and "değer mi?" in text
        v = client.get(f"/api/reels/{REEL}/subtitles/tr.vtt")
        assert v.headers["content-type"] == "text/vtt; charset=utf-8"
        assert v.text.startswith("WEBVTT\n\n00:00:00.")
        assert 'filename="Kamera incelemesi_ Sisli cekimi.tr.vtt"' in v.headers["content-disposition"]
        assert client.get(f"/api/reels/{REEL}/subtitles/en.srt").status_code == 404
        edit_word("a", 0, 0, "Merhaba")
        assert client.get(f"/api/reels/{REEL}/subtitles/tr.srt").headers["x-subtitles-out-of-date"] == "1"

    def test_sidecar_is_not_a_reel_and_goes_with_it(self, media, client):
        demo_reel()
        build(client)
        assert store.sidecar_path(REEL).exists()
        assert [r.id for r in storage.list_reels()] == [REEL]
        assert client.get("/api/reels").status_code == 200
        assert client.delete(f"/api/reels/{REEL}").status_code == 200
        assert not store.sidecar_path(REEL).exists()

    def test_broken_sidecar_starts_fresh(self, media, client):
        demo_reel()
        store.sidecar_path(REEL).parent.mkdir(parents=True, exist_ok=True)
        store.sidecar_path(REEL).write_text("{broken", encoding="utf-8")
        assert get(client)["built"] is False
        build(client)
        assert get(client)["built"] is True


# ---- the words of a spoken cue ------------------------------------------------------------------------


class TestCueWords:
    def test_each_spoken_cue_names_its_words_in_order(self, media, client, stub):
        demo_reel()
        set_languages(client, ["tr", "en"])
        build(client)
        body = get(client)
        cues = body["tracks"]["tr"]["cues"]
        seen = []
        for c in cues:
            assert c["words"], c
            texts = []
            for cid, seg, idx in c["words"]:
                assert isinstance(cid, str) and isinstance(seg, int) and isinstance(idx, int)
                texts.append(storage.load_project(cid).segments[seg].words[idx].text.strip())
            assert " ".join(texts) == c["text"]
            seen += [tuple(w) for w in c["words"]]
        # every kept word once, in playing order; the removed filler is not among them
        kept = [(p.id, s.id, i) for p in (storage.load_project("a"), storage.load_project("b"))
                for s in p.segments for i, w in enumerate(s.words) if not w.removed]
        assert seen == kept
        assert all("words" not in c for c in body["tracks"]["en"]["cues"])  # translations need none

    def test_the_ids_are_the_ones_a_word_correction_takes(self, media, client):
        demo_reel()
        build(client)
        cue = get(client)["tracks"]["tr"]["cues"][0]
        cid, seg, idx = cue["words"][0]
        r = client.put(f"/api/projects/{cid}/word-text",
                       json={"segment_id": seg, "word_index": idx, "text": " Yarın"})
        assert r.status_code == 200, r.text
        build(client)
        assert get(client)["tracks"]["tr"]["cues"][0]["text"].startswith("Yarın size")

    def test_a_sidecar_from_before_reads_as_before(self, media, client):
        demo_reel()
        build(client)
        side = json.loads(store.sidecar_path(REEL).read_text(encoding="utf-8"))
        assert all("words" not in c for c in side["tracks"]["tr"]["cues"])  # derived, never stored
        side["source"]["cues"][0].pop("refs")  # a cue that names no words
        side["source"]["cues"][1]["refs"] = ["broken"]
        store.sidecar_path(REEL).write_text(json.dumps(side), encoding="utf-8")
        cues = get(client)["tracks"]["tr"]["cues"]
        assert cues[0]["words"] == [] and cues[1]["words"] == []
        assert cues[2]["words"] and cues[2]["text"] == side["tracks"]["tr"]["cues"][2]["text"]
        assert client.get(f"/api/reels/{REEL}/subtitles/tr.srt").status_code == 200


# ---- the subtitles on another layout of the same edit ----------------------------------------------


LONG_EDIT = "The screen turns all the way round, which is a much longer sentence than the Turkish one."


class TestAnotherLayout:
    """`store.retimed`: the stored subtitles on a layout of the same edit whose
    cuts lie a few frames elsewhere (the clips' own sound in Final Cut) are
    the same cues, lines, translations and hand edits; only their times move."""

    def layouts(self) -> tuple[list[Project], S.Timeline, S.Timeline]:
        clips = [(storage.load_project(cid), None) for cid in ("a", "b")]
        pieces = S.pieces_from_cuts(clips)
        frame = S.sequence_frame(clips)
        sd = frame[0] / frame[1]
        other, pos = [], 0.0
        for k, p in enumerate(pieces):  # every cut after the first piece a few frames elsewhere
            a = p.src_in + (2 * sd if k else 0.0)
            b = p.src_out - (sd if k + 1 < len(pieces) else 0.0)
            other.append(S.Piece(p.clip_id, a, b, pos))
            pos += b - a
        assert len(pieces) >= 3
        return [p for p, _ in clips], S.Timeline(pieces, frame, "here"), S.Timeline(other, frame, "there")

    def checked(self, client) -> tuple[S.Timeline, int]:
        """Turkish and English: the English by Claude, one cue by hand (much longer than
        the Turkish: it needs more reading time; the cue with the most room after it) and
        the first one the user left without a translation. Returns the layout they are
        built on and the hand-edited cue's index."""
        demo_reel()
        set_languages(client, ["tr", "en"])
        clips, here, _there = self.layouts()
        store.build_reel_subtitles(REEL, translate=False, timeline=here)
        first = en_cues(client)[0]
        store.edit_cue(REEL, "en", first["id"], "Mine, for now.")
        store.build_reel_subtitles(REEL, timeline=here)  # Claude translates the others
        assert store.edit_cue(REEL, "en", first["id"], None, reset=True)["flags"] == ["untranslated"]
        src = store.load(REEL)["source"]["cues"]
        k = max(range(1, len(src)), key=lambda i: src[i]["slot_end"] - src[i]["end"])
        store.edit_cue(REEL, "en", en_cues(client)[k]["id"], LONG_EDIT)
        en = en_cues(client)
        assert en[0]["origin"] is None and en[k]["origin"] == "edited" and len(en) >= 8
        assert sum(c["origin"] == "claude" for c in en) == len(en) - 2
        assert en[k]["end"] > src[k]["end"]  # it reads longer than its Turkish
        assert store.out_of_date(REEL, timeline_tag="here")["stale"] is False
        return here, k

    def test_on_the_layout_they_were_built_on_they_are_what_is_stored(self, media, client, stub):
        here, _k = self.checked(client)
        data = store.load(REEL)
        clips = [storage.load_project(cid) for cid in ("a", "b")]
        got = store.retimed(data, clips, here)
        assert got["tracks"] == data["tracks"] and got["source"] == data["source"]

    def test_on_another_layout_only_the_times_change(self, media, client, stub):
        _here, k = self.checked(client)
        clips, _here, there = self.layouts()
        data = store.load(REEL)
        before = store.sidecar_path(REEL).read_bytes()
        got = store.retimed(data, clips, there)
        assert store.sidecar_path(REEL).read_bytes() == before  # nothing stored
        rules = S.CueRules.from_dict(store.effective_settings(data, "tr")["rules"])
        src = got["source"]["cues"]
        assert sum(abs(c["start"] - s["start"]) > 1e-6 for c, s in zip(src, data["source"]["cues"])) >= len(src) // 2
        timing = ("start", "end", "slot_end")
        for lang in ("tr", "en"):
            new, old = got["tracks"][lang]["cues"], data["tracks"][lang]["cues"]
            # cue for cue what the Subtitles screen shows: lines, text, translation, hand edit, flags
            assert [{k: v for k, v in c.items() if k not in timing} for c in new] == [
                {k: v for k, v in c.items() if k not in timing} for c in old]
            for c, s in zip(new, src):
                assert c["id"] == s["id"] and c["start"] == s["start"]
                if lang == "tr":
                    assert c["end"] == s["end"]
                elif not c["lines"]:  # not translated: left as it is, with no text
                    assert c["flags"] == ["untranslated"] and c["end"] == s["end"]
                else:  # a translation ends where a build ends it: more reading time when it needs it
                    want = S.reading_end(s["start"], s["slot_end"], s["end"], len(c["text"]), rules)
                    assert c["end"] == round(want, 4)
        en = got["tracks"]["en"]["cues"]
        assert en[k]["text"] == LONG_EDIT and en[k]["origin"] == "edited" and en[k]["end"] > src[k]["end"]
        assert en[0]["lines"] == [] and "untranslated" in en[0]["flags"]
        for a, b in zip(src, src[1:]):  # in order, never overlapping
            assert a["start"] < a["end"] <= b["start"]

    def test_nothing_built_and_an_empty_track(self, media, client):
        demo_reel()
        clips, here, there = self.layouts()
        assert store.retimed(store.load(REEL), clips, there) == {"source": None, "tracks": {}}
        for p in clips:  # every word hidden from the subtitles (the picture keeps them)
            for s in p.segments:
                for w in s.words:
                    w.hidden = True
            storage.save_project(p)
        store.build_reel_subtitles(REEL, timeline=here)
        data = store.load(REEL)
        assert data["source"]["cues"] == [] and data["tracks"]["tr"]["cues"] == []
        got = store.retimed(data, [storage.load_project(cid) for cid in ("a", "b")], there)
        assert got["source"]["cues"] == [] and got["tracks"] == data["tracks"]
