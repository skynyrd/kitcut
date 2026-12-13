"""Hand edits survive cut-setting changes (`cuts.reconcile_cuts`).

The UI saves edits by replacing the whole cut list (a resized auto cut keeps
`source: auto`, a deleted one just vanishes) and undoes by re-sending an older
list. These tests drive that exact flow through the API, hermetically: VAD is
stubbed with fixed speech regions per threshold and audio.wav is a dummy file.

Speech at threshold 0.5 leaves five 1 s pauses → default params (pad 80 ms) cut
[g+0.08, g+0.92] for g in 2, 5, 9, 12, 16. Threshold 0.7 is stricter: the
pauses grow (different gaps, not just different padding).
"""
import json
import random
import uuid

import pytest
from fastapi.testclient import TestClient

from app import cuts as cutlib
from app import main as main_mod
from app import storage
from app.main import app
from app.models import CutParams, CutRegion, CutSource, Project

SPEECH = {
    0.5: [(0.0, 2.0), (3.0, 5.0), (6.0, 9.0), (10.0, 12.0), (13.0, 16.0), (17.0, 30.0)],
    0.7: [(0.0, 1.8), (3.2, 4.8), (6.2, 8.7), (10.3, 11.8), (13.2, 15.6), (17.2, 30.0)],
    0.3: [(0.0, 2.1), (2.9, 5.1), (5.9, 9.2), (9.8, 12.0), (13.0, 16.2), (16.8, 30.0)],
    # so strict that the 10..12 speech is lost: the 9..10 and 12..13 pauses merge
    0.9: [(0.0, 2.0), (3.0, 5.0), (6.0, 9.0), (13.0, 16.0), (17.0, 30.0)],
}
BASE = [(2.08, 2.92), (5.08, 5.92), (9.08, 9.92), (12.08, 12.92), (16.08, 16.92)]
EPS = 1e-6


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture(autouse=True)
def stub_vad(monkeypatch):
    monkeypatch.setattr(
        main_mod.vad,
        "detect_speech",
        lambda audio, th: [tuple(r) for r in SPEECH[round(th, 2)]],
    )


def _new_clip(reel_id=None, cid=None) -> str:
    cid = cid or "cp_" + uuid.uuid4().hex[:8]
    d = storage.ensure_project_dir(cid)
    (d / "source.mp4").write_bytes(b"fake-video")
    storage.audio_path(cid).write_bytes(b"fake-wav")
    storage.save_project(
        Project(
            id=cid, name="talk", source_filename="source.mp4", reel_id=reel_id,
            duration=30.0, fps=25.0,
        )
    )
    return cid


@pytest.fixture
def clip():
    cid = _new_clip()
    yield cid
    storage.delete_project(cid)


def params(**kw) -> dict:
    return CutParams(**kw).model_dump(mode="json")


def put_params(client, cid, **kw) -> dict:
    r = client.put(f"/api/projects/{cid}/cut-params", json=params(**kw))
    assert r.status_code == 200, r.text
    return r.json()


def put_cuts(client, cid, cuts) -> dict:
    r = client.put(f"/api/projects/{cid}/cuts", json=cuts)
    assert r.status_code == 200, r.text
    return r.json()


def spans(cuts, source=None):
    return [
        (round(c["start"], 6), round(c["end"], 6))
        for c in sorted(cuts, key=lambda c: c["start"])
        if source is None or c["source"] == source
    ]


def approx_spans(expected):
    return [pytest.approx(sp, abs=1e-9) for sp in expected]


def overlap(a, b) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def covers(cuts, region) -> bool:
    """Any cut overlapping `region` by more than float noise."""
    return any(overlap((c["start"], c["end"]), region) > EPS for c in cuts)


def assert_clean(project: Project):
    """Structural invariants after any recompute: unique ids, automatic cuts
    never overlap user cuts or restored regions, no automatic slivers (a piece
    < SLIVER_S must be an unreduced automatic cut), and no kept island shorter
    than SLIVER_S between an automatic cut and a user cut."""
    cuts = project.cuts
    assert len({c.id for c in cuts}) == len(cuts)
    user = [c for c in cuts if c.source == CutSource.manual]
    auto = [c for c in cuts if c.source == CutSource.auto]
    pure = {(c.start, c.end) for c in cutlib.build_auto_cuts(project.silences, project.cut_params)}
    ucover = cutlib._merge([(u.start, u.end) for u in user])
    for a in auto:
        if (a.start, a.end) not in pure:
            assert a.end - a.start >= cutlib.SLIVER_S - EPS, (a.start, a.end)
        for r in project.restored_spans:
            assert overlap((a.start, a.end), r) <= EPS, (a, r)
        for u in user:
            assert overlap((a.start, a.end), (u.start, u.end)) <= EPS, (a, u)
        # kept island between this auto cut and the nearest user coverage on
        # each side (unless another automatic cut sits in between)
        left = [ue for _us, ue in ucover if ue <= a.start + EPS]
        right = [us for us, _ue in ucover if us >= a.end - EPS]
        for lo, hi in (
            ([(max(left), a.start)] if left else []) + ([(a.end, min(right))] if right else [])
        ):
            between = any(o is not a and o.end > lo + EPS and o.start < hi - EPS for o in auto)
            if not between:
                assert hi - lo <= EPS or hi - lo >= cutlib.SLIVER_S - EPS, (a, (lo, hi))


class TestEditsSurviveSettingChanges:
    def test_reproduction_resize_and_delete(self, client, clip):
        """(a)+(b): the reported bug — hand-edit one auto cut's start, delete
        another, nudge pad by 10 ms with apply=all → both edits must hold."""
        rid = client.post("/api/reels", json={"name": "repro"}).json()["reel"]["id"]
        reel = storage.load_reel(rid)
        reel.clip_ids = [clip]
        storage.save_reel(reel)
        try:
            r = client.put(f"/api/reels/{rid}/cut-params?apply=all", json=params())
            assert r.status_code == 200
            cuts = client.get(f"/api/projects/{clip}/cuts").json()["cuts"]
            assert spans(cuts) == approx_spans(BASE)
            assert all(c["source"] == "auto" for c in cuts)

            edited = [dict(c) for c in sorted(cuts, key=lambda c: c["start"])]
            edited[0]["start"] = 2.3  # hand-resized: the UI keeps source "auto"
            resized_id = edited[0]["id"]
            del edited[1]  # deleted: the user keeps the 5..6 pause
            put_cuts(client, clip, edited)

            r = client.put(f"/api/reels/{rid}/cut-params?apply=all", json=params(pad_ms=90))
            assert r.status_code == 200
            out = client.get(f"/api/projects/{clip}/cuts").json()["cuts"]
            mine = next(c for c in out if c["id"] == resized_id)
            assert (mine["start"], mine["end"]) == (2.3, 2.92)  # exactly as edited
            assert mine["source"] == "manual"
            assert not covers(out, (5.0, 6.0))  # deleted cut did not come back
            # nothing re-cut in the part of the first pause the user un-cut
            assert not covers(out, (2.0, 2.3))
            # untouched cuts follow the new setting
            assert spans(out, "auto") == approx_spans(
                [(9.09, 9.91), (12.09, 12.91), (16.09, 16.91)]
            )
            assert_clean(storage.load_project(clip))
        finally:
            storage.delete_reel(rid)

    def test_moved_cut_survives_and_vacated_part_stays_kept(self, client, clip):
        cuts = put_params(client, clip)["cuts"]
        edited = [dict(c) for c in cuts]
        moved = next(c for c in edited if abs(c["start"] - 9.08) < EPS)
        moved["start"], moved["end"] = 9.3, 10.1  # dragged right into speech
        put_cuts(client, clip, edited)
        for kw in ({"pad_ms": 60}, {"pad_ms": 120}, {"speech_min_silence_ms": 300}):
            out = put_params(client, clip, **kw)["cuts"]
            m = next(c for c in out if c["id"] == moved["id"])
            assert (m["start"], m["end"]) == (9.3, 10.1)
            assert not covers(out, (9.0, 9.3))  # vacated part of the pause stays
            assert_clean(storage.load_project(clip))

    def test_shrunk_part_never_recut_across_thresholds(self, client, clip):
        """(c) + different thresholds (the gaps themselves change)."""
        cuts = put_params(client, clip)["cuts"]
        edited = [dict(c) for c in cuts]
        target = next(c for c in edited if abs(c["start"] - 9.08) < EPS)
        target["end"] = 9.6  # keep the last 0.32 s of the pause
        put_cuts(client, clip, edited)

        steps = [
            {"pad_ms": 60},
            {"pad_ms": 60, "vad_threshold": 0.7},  # gap 8.7..10.3
            {"pad_ms": 100, "vad_threshold": 0.3},  # gap 9.2..9.8
            {"pad_ms": 40, "vad_threshold": 0.7},
            {},
        ]
        for kw in steps:
            out = put_params(client, clip, **kw)["cuts"]
            t = next(c for c in out if c["id"] == target["id"])
            assert (t["start"], t["end"]) == (9.08, 9.6)
            assert not covers(out, (9.6, 9.92)), kw  # un-cut part stays kept
            p = storage.load_project(clip)
            assert any(r[0] <= 9.6 + EPS and r[1] >= 9.92 - EPS for r in p.restored_spans)
            assert_clean(p)
        # the user's version of that pause stands: the strict threshold's wider
        # gap (8.7..10.3) adds no automatic cutting around the hand-trimmed cut
        out = put_params(client, clip, pad_ms=60, vad_threshold=0.7)["cuts"]
        assert spans([c for c in out if c["end"] > 8.7 and c["start"] < 10.3]) == [(9.08, 9.6)]

    def test_deleted_cut_stays_away_when_the_pause_is_detected_wider(self, client, clip):
        """A stricter threshold sees the restored pause as wider (4.8..6.2
        instead of 5..6). The wider edges belong to the same pause the user
        wanted kept, so nothing is cut there — not even the 0.2 s margins."""
        cuts = put_params(client, clip)["cuts"]
        put_cuts(client, clip, [c for c in cuts if abs(c["start"] - 5.08) > EPS])
        for kw in (
            {"vad_threshold": 0.7},
            {"vad_threshold": 0.7, "pad_ms": 0},
            {"vad_threshold": 0.3, "pad_ms": 10},
            {"vad_threshold": 0.7, "pad_ms": 20, "speech_min_silence_ms": 200},
            {},
        ):
            out = put_params(client, clip, **kw)["cuts"]
            assert not covers(out, (4.8, 6.2)), (kw, spans(out))
            assert len(out) == 4, (kw, spans(out))  # the other pauses still follow
            assert_clean(storage.load_project(clip))

    def test_merged_pause_still_cuts_the_part_the_user_never_touched(self, client, clip):
        """The 9..10 pause was restored; the 12..13 one never touched. Settings
        that merge the two into one long pause keep cutting the untouched part
        (starting right where the restored one ends), and only that."""
        cuts = put_params(client, clip)["cuts"]
        put_cuts(client, clip, [c for c in cuts if abs(c["start"] - 9.08) > EPS])
        out = put_params(client, clip, vad_threshold=0.9, broll_min_ms=6000)["cuts"]
        assert not covers(out, (9.0, 9.92))
        merged = next(c for c in out if c["end"] > 12.0 and c["start"] < 13.0)
        assert (merged["start"], merged["end"]) == pytest.approx((9.92, 12.92))
        assert merged["source"] == "auto"
        assert_clean(storage.load_project(clip))
        # and back: the restored pause is still kept, the untouched one is back
        out = put_params(client, clip)["cuts"]
        assert spans(out) == approx_spans([(2.08, 2.92), (5.08, 5.92), (12.08, 12.92), (16.08, 16.92)])

    def test_tiny_restored_region_leaves_no_kept_sliver(self, client, clip):
        """(d): shrinking a cut by 50 ms, then a threshold that widens the gap
        must not leave a 50 ms kept island (a flash frame) beside the edit."""
        cuts = put_params(client, clip)["cuts"]
        edited = [dict(c) for c in cuts]
        target = next(c for c in edited if abs(c["start"] - 9.08) < EPS)
        target["end"] = 9.87
        put_cuts(client, clip, edited)
        put_params(client, clip, pad_ms=60)
        out = put_params(client, clip, pad_ms=60, vad_threshold=0.7)["cuts"]
        assert not covers(out, (9.87, 9.92))
        nxt = min((c for c in out if c["start"] >= 9.87), key=lambda c: c["start"])
        assert nxt["start"] - 9.87 >= cutlib.SLIVER_S - EPS
        assert_clean(storage.load_project(clip))

    def test_no_overlap_duplicates_or_slivers_around_user_cuts(self, client, clip):
        """(d): user cuts partly overlapping / ending next to automatic ones."""
        cuts = put_params(client, clip)["cuts"]
        added = [
            {"id": "m-over", "start": 5.5, "end": 6.5, "source": "manual", "kind": "speech"},
            {"id": "m-left", "start": 9.0, "end": 9.2, "source": "manual", "kind": "speech"},
            # leaves only 60 ms of the 12.09..12.91 cut → that piece must drop
            {"id": "m-sliver", "start": 12.15, "end": 12.95, "source": "manual", "kind": "speech"},
            # ends 50 ms before the 16.08 cut → the auto cut pulls back
            {"id": "m-near", "start": 15.5, "end": 16.03, "source": "manual", "kind": "speech"},
            # exact duplicate of an automatic cut, made by the user
            {"id": "m-dup", "start": 2.08, "end": 2.92, "source": "manual", "kind": "speech"},
        ]
        put_cuts(client, clip, cuts + added)
        for kw in ({"pad_ms": 90}, {"pad_ms": 70, "vad_threshold": 0.7}, {}):
            out = put_params(client, clip, **kw)["cuts"]
            for a in added:  # every user cut survives exactly
                m = next(c for c in out if c["id"] == a["id"])
                assert (m["start"], m["end"]) == (a["start"], a["end"])
            p = storage.load_project(clip)
            assert_clean(p)
            # no automatic duplicate of the user's 2.08..2.92 cut
            assert not covers([c for c in out if c["source"] == "auto"], (2.08, 2.92))
        out = put_params(client, clip, pad_ms=90)["cuts"]
        auto = spans(out, "auto")
        assert (5.09, 5.5) in auto  # abuts the overlapping user cut
        assert (9.2, 9.91) in auto
        assert not any(s < 12.15 < e or (12.0 < s < 12.15) for s, e in auto)
        # next to m-near: pulled back to leave a ≥ SLIVER_S kept gap
        near = next(s for s, e in auto if 16.0 < s < 17.0)
        assert near >= 16.03 + cutlib.SLIVER_S - EPS

    def test_deleting_a_preserved_user_cut_keeps_its_pause(self, client, clip):
        """(b) also holds for a cut that was already preserved as manual."""
        cuts = put_params(client, clip)["cuts"]
        edited = [dict(c) for c in cuts]
        t = next(c for c in edited if abs(c["start"] - 12.08) < EPS)
        t["end"] = 12.5
        put_cuts(client, clip, edited)
        out = put_params(client, clip, pad_ms=90)["cuts"]
        assert next(c for c in out if c["id"] == t["id"])["source"] == "manual"
        put_cuts(client, clip, [c for c in out if c["id"] != t["id"]])
        # what stays kept is the automatic territory the user un-cut: the pad-90
        # cut's span (12.09..) under their cut, plus the part they had shrunk off
        for kw in ({"pad_ms": 60}, {"pad_ms": 60, "vad_threshold": 0.7}):
            out = put_params(client, clip, **kw)["cuts"]
            assert not covers(out, (12.09, 12.92))
            assert_clean(storage.load_project(clip))

    def test_deleting_a_user_cut_frees_all_of_it(self, client, clip):
        """A deleted user cut stays un-cut over its whole length, including the
        parts that were outside the automatic cut of the settings in force when
        it was deleted (pad 300 only reached 12.3..12.7)."""
        cuts = put_params(client, clip)["cuts"]
        edited = [dict(c) for c in cuts]
        t = next(c for c in edited if abs(c["start"] - 12.08) < EPS)
        t["start"] = 12.2
        put_cuts(client, clip, edited)
        out = put_params(client, clip, pad_ms=300)["cuts"]
        mine = next(c for c in out if c["id"] == t["id"])
        assert (mine["start"], mine["end"]) == (12.2, 12.92)
        put_cuts(client, clip, [c for c in out if c["id"] != t["id"]])
        for kw in ({"pad_ms": 0}, {"pad_ms": 0, "vad_threshold": 0.7}, {}):
            out = put_params(client, clip, **kw)["cuts"]
            assert not covers(out, (11.8, 13.2)), (kw, spans(out))
            p = storage.load_project(clip)
            assert any(r[0] <= 12.2 + EPS and r[1] >= 12.92 - EPS for r in p.restored_spans)
            assert_clean(p)


class TestIdentityAndTransitions:
    def test_ids_stable_and_transition_carried(self, client, clip):
        """(f): recomputed automatic cuts keep their ids; a transition flag on
        an automatic cut moves to the recomputed cut."""
        cuts = put_params(client, clip)["cuts"]
        ids = {c["id"] for c in cuts}
        edited = [dict(c) for c in cuts]
        flagged = next(c for c in edited if abs(c["start"] - 5.08) < EPS)
        flagged["transition"] = True
        put_cuts(client, clip, edited)

        out = put_params(client, clip, pad_ms=100)["cuts"]
        assert {c["id"] for c in out} == ids  # mostly-overlapping → same ids
        f = next(c for c in out if c["id"] == flagged["id"])
        assert f["transition"] is True and f["source"] == "auto"
        assert (f["start"], f["end"]) == pytest.approx((5.1, 5.9))
        assert sum(c["transition"] for c in out) == 1

        # a different threshold changes the gap itself; still the same cut
        out = put_params(client, clip, pad_ms=100, vad_threshold=0.7)["cuts"]
        f = next(c for c in out if abs(c["start"] - 4.9) < EPS)
        assert f["id"] == flagged["id"] and f["transition"] is True
        # a flag-only edit (toggle transition) is NOT a geometry edit: the cut
        # stays automatic and keeps following the settings
        out = put_params(client, clip)["cuts"]
        f = next(c for c in out if c["id"] == flagged["id"])
        assert (f["start"], f["end"]) == pytest.approx((5.08, 5.92))
        assert f["source"] == "auto" and f["transition"] is True

    def test_transition_moves_to_largest_overlap_when_a_cut_splits(self):
        old = [CutRegion(id="a", start=1.0, end=3.0, transition=True)]
        pieces = [(1.0, 1.5, "speech"), (1.7, 3.0, "speech")]
        new = cutlib._carry_identity(pieces, old, set())
        assert [c.transition for c in new] == [False, True]
        assert new[1].id == "a" and new[0].id != "a"


class TestUndoResend:
    """(g): undo re-sends an earlier full list — before or after a recompute."""

    def test_undo_delete_before_recompute(self, client, clip):
        cuts = put_params(client, clip)["cuts"]
        put_cuts(client, clip, cuts[1:])  # delete
        put_cuts(client, clip, cuts)  # undo: original list back
        out = put_params(client, clip, pad_ms=100)["cuts"]
        assert spans(out) == approx_spans([(s + 0.02, e - 0.02) for s, e in BASE])
        assert all(c["source"] == "auto" for c in out)
        assert storage.load_project(clip).restored_spans == []

    def test_undo_resize_before_recompute(self, client, clip):
        cuts = put_params(client, clip)["cuts"]
        edited = [dict(c) for c in cuts]
        edited[0]["end"] = 2.5
        put_cuts(client, clip, edited)
        put_cuts(client, clip, cuts)  # undo
        out = put_params(client, clip, pad_ms=100)["cuts"]
        assert all(c["source"] == "auto" for c in out)
        assert spans(out)[0] == pytest.approx((2.1, 2.9))

    def test_undo_resize_after_recompute(self, client, clip):
        """resize → setting change → undo (stale pre-resize list, from the old
        setting) → setting change: the cut is automatic again, nothing frozen,
        no restored leftovers."""
        cuts = put_params(client, clip)["cuts"]
        edited = [dict(c) for c in cuts]
        edited[0]["end"] = 2.5
        put_cuts(client, clip, edited)
        after = put_params(client, clip, pad_ms=60)["cuts"]
        assert next(c for c in after if c["id"] == edited[0]["id"])["source"] == "manual"

        put_cuts(client, clip, cuts)  # undo sends the pre-resize list back
        out = put_params(client, clip, pad_ms=100)["cuts"]
        assert spans(out) == approx_spans([(s + 0.02, e - 0.02) for s, e in BASE])
        assert all(c["source"] == "auto" for c in out)
        assert storage.load_project(clip).restored_spans == []

        # redo: the post-recompute list with the user's cut comes back
        put_cuts(client, clip, after)
        out = put_params(client, clip, pad_ms=80)["cuts"]
        r = next(c for c in out if c["id"] == edited[0]["id"])
        assert (r["start"], r["end"]) == (2.08, 2.5) and r["source"] == "manual"
        assert not covers(out, (2.5, 2.92))
        assert_clean(storage.load_project(clip))

    def test_undo_delete_after_recompute(self, client, clip):
        cuts = put_params(client, clip)["cuts"]
        put_cuts(client, clip, [c for c in cuts if abs(c["start"] - 5.08) > EPS])
        out = put_params(client, clip, pad_ms=60)["cuts"]
        assert not covers(out, (5.0, 6.0))

        put_cuts(client, clip, cuts)  # undo: the deleted cut is sent back as it was
        out = put_params(client, clip, pad_ms=100)["cuts"]
        assert spans(out) == approx_spans([(s + 0.02, e - 0.02) for s, e in BASE])
        assert storage.load_project(clip).restored_spans == []

    def test_undo_delete_after_settings_round_trip(self, client, clip):
        """delete → setting change → setting back (the undo of that step) → undo
        the delete. The re-sent list then differs from what the server holds in
        that one cut only; it is the old automatic cut and follows again."""
        cuts = put_params(client, clip)["cuts"]
        put_cuts(client, clip, [c for c in cuts if abs(c["start"] - 5.08) > EPS])
        put_params(client, clip, pad_ms=200)
        back = put_params(client, clip, pad_ms=80)["cuts"]
        assert not covers(back, (5.0, 6.0))

        put_cuts(client, clip, cuts)  # undo the delete
        out = put_params(client, clip, pad_ms=160)["cuts"]
        assert spans(out) == approx_spans([(s + 0.08, e - 0.08) for s, e in BASE])
        assert all(c["source"] == "auto" for c in out)
        assert storage.load_project(clip).restored_spans == []
        assert_clean(storage.load_project(clip))

    @pytest.mark.parametrize("new_end", [2.5, 2.97])  # shrunk / grown by hand
    def test_undo_resize_after_settings_round_trip(self, client, clip, new_end):
        cuts = put_params(client, clip)["cuts"]
        edited = [dict(c) for c in cuts]
        edited[0]["end"] = new_end
        put_cuts(client, clip, edited)
        put_params(client, clip, pad_ms=200)
        back = put_params(client, clip, pad_ms=80)["cuts"]
        mine = next(c for c in back if c["id"] == edited[0]["id"])
        assert (mine["start"], mine["end"], mine["source"]) == (2.08, new_end, "manual")

        put_cuts(client, clip, cuts)  # undo the resize
        out = put_params(client, clip, pad_ms=160)["cuts"]
        assert spans(out) == approx_spans([(s + 0.08, e - 0.08) for s, e in BASE])
        assert all(c["source"] == "auto" for c in out)
        assert storage.load_project(clip).restored_spans == []
        assert_clean(storage.load_project(clip))

    def test_hand_resize_onto_old_automatic_bounds_stays_the_users(self, client, clip):
        """The latest recompute has an automatic cut in this pause; dragging it
        by hand to where an older setting had put it is still a hand edit."""
        put_params(client, clip)  # pad 80: (2.08, 2.92)
        cuts = put_params(client, clip, pad_ms=200)["cuts"]  # (2.2, 2.8)
        assert spans(cuts)[0] == pytest.approx((2.2, 2.8))
        edited = [dict(c) for c in cuts]
        edited[0]["start"], edited[0]["end"] = 2.08, 2.92
        put_cuts(client, clip, edited)
        out = put_params(client, clip, pad_ms=100)["cuts"]
        mine = next(c for c in out if c["id"] == edited[0]["id"])
        assert (mine["start"], mine["end"], mine["source"]) == (2.08, 2.92, "manual")
        assert spans(out)[1:] == approx_spans([(s + 0.02, e - 0.02) for s, e in BASE[1:]])

    def test_resent_original_after_many_recomputes_is_still_cut(self, client, clip):
        """Past the remembered history an old list reads as user cuts — the
        re-sent cut is still honoured (cut, not dropped; restored cleared)."""
        cuts = put_params(client, clip)["cuts"]
        put_cuts(client, clip, [c for c in cuts if abs(c["start"] - 5.08) > EPS])
        for pad in range(81, 81 + cutlib.AUTO_HISTORY_MAX + 2):
            put_params(client, clip, pad_ms=pad)
        put_cuts(client, clip, cuts)
        out = put_params(client, clip, pad_ms=100)["cuts"]
        assert covers(out, (5.08, 5.92))
        assert not any(overlap(r, (5.08, 5.92)) > EPS for r in storage.load_project(clip).restored_spans)
        assert_clean(storage.load_project(clip))


class TestLegacyProjects:
    """(e): project.json files from before this change."""

    def _write_legacy(self, cid: str, cuts: list[dict]) -> None:
        silences = [{"start": s, "end": s + 1.0, "kind": "speech"} for s in (2, 5, 9, 12, 16)]
        legacy = {
            "id": cid, "name": "old", "source_filename": "source.mp4",
            "duration": 30.0, "fps": 25.0, "status": "transcribed",
            "speech_regions": SPEECH[0.5], "speech_threshold": 0.5,
            "silences": silences, "cuts": cuts,
            "cut_params": params(),
        }
        storage.project_json_path(cid).write_text(json.dumps(legacy))

    def test_legacy_project_loads_and_old_edits_are_honoured(self, client, clip):
        # what the OLD code produced (plain auto cuts + appended manual), then
        # edited by the user before this fix: first cut resized, second deleted
        old = [
            {"id": f"auto-{i}", "start": s, "end": e, "source": "auto", "kind": "speech"}
            for i, (s, e) in enumerate(BASE)
        ]
        old[0]["start"] = 2.4
        del old[1]
        old.append({"id": "m1", "start": 20.0, "end": 21.0, "source": "manual", "kind": "speech"})
        self._write_legacy(clip, old)

        p = storage.load_project(clip)
        assert p is not None and p.restored_spans == [] and p.auto_history is None
        assert client.get(f"/api/projects/{clip}/cuts").status_code == 200

        out = put_params(client, clip, pad_ms=90)["cuts"]
        assert next(c for c in out if c["id"] == "auto-0")["start"] == 2.4
        assert next(c for c in out if c["id"] == "m1")["end"] == 21.0
        assert not covers(out, (5.0, 6.0))
        assert not covers(out, (2.0, 2.4))
        # untouched legacy auto cuts were recognised and recomputed (ids kept)
        assert {c["id"] for c in out if c["source"] == "auto"} == {"auto-2", "auto-3", "auto-4"}
        assert spans(out, "auto") == approx_spans([(9.09, 9.91), (12.09, 12.91), (16.09, 16.91)])

    def test_legacy_untouched_project_recomputes_like_before(self, client, clip):
        old = [
            {"id": f"auto-{i}", "start": s, "end": e, "source": "auto", "kind": "speech"}
            for i, (s, e) in enumerate(BASE)
        ]
        self._write_legacy(clip, old)
        out = put_params(client, clip, pad_ms=50)["cuts"]
        assert spans(out) == approx_spans([(s - 0.03, e + 0.03) for s, e in BASE])
        assert storage.load_project(clip).restored_spans == []


class TestResetToAutomatic:
    """(h): explicit way back to purely automatic cuts."""

    def _edit(self, client, cid):
        cuts = put_params(client, cid)["cuts"]
        edited = [dict(c) for c in cuts[1:]]  # delete the first
        edited[0]["end"] = 5.5  # shrink the next
        edited.append({"id": "m", "start": 20.0, "end": 21.0, "source": "manual", "kind": "speech"})
        put_cuts(client, cid, edited)
        put_params(client, cid, pad_ms=90)  # edits are now preserved state

    def test_reset_clip(self, client, clip):
        self._edit(client, clip)
        p = storage.load_project(clip)
        assert p.restored_spans and any(c.source == CutSource.manual for c in p.cuts)
        r = client.post(f"/api/projects/{clip}/cuts/reset")
        assert r.status_code == 200
        out = r.json()["cuts"]
        assert spans(out) == approx_spans([(s + 0.01, e - 0.01) for s, e in BASE])
        assert all(c["source"] == "auto" for c in out)
        p = storage.load_project(clip)
        assert p.restored_spans == [] and p.cut_params.pad_ms == 90
        # and it stays automatic on the next change
        out = put_params(client, clip, pad_ms=80)["cuts"]
        assert spans(out) == approx_spans(BASE)

    def test_reset_reel(self, client):
        rid = client.post("/api/reels", json={"name": "rr"}).json()["reel"]["id"]
        a, b = _new_clip(rid), _new_clip(rid)
        reel = storage.load_reel(rid)
        reel.clip_ids = [a, b]
        storage.save_reel(reel)
        try:
            self._edit(client, a)
            self._edit(client, b)
            r = client.post(f"/api/reels/{rid}/cuts/reset")
            assert r.status_code == 200
            assert [c["id"] for c in r.json()["clips"]] == [a, b]
            for cid in (a, b):
                p = storage.load_project(cid)
                assert [(c.start, c.end) for c in p.cuts] == approx_spans(
                    [(s + 0.01, e - 0.01) for s, e in BASE]
                )
                assert p.restored_spans == []
                assert all(c.source == CutSource.auto for c in p.cuts)
        finally:
            storage.delete_reel(rid)

    def test_reset_unknown_ids_404(self, client):
        assert client.post("/api/projects/nope_x/cuts/reset").status_code == 404
        assert client.post("/api/reels/nope_x/cuts/reset").status_code == 404


class TestReelSplitMerge:
    def test_reel_wide_apply_keeps_each_clips_edits(self, client):
        rid = client.post("/api/reels", json={"name": "ra"}).json()["reel"]["id"]
        a, b = _new_clip(rid), _new_clip(rid)
        reel = storage.load_reel(rid)
        reel.clip_ids = [a, b]
        storage.save_reel(reel)
        try:
            client.put(f"/api/reels/{rid}/cut-params?apply=all", json=params())
            for cid, keep in ((a, 2.08), (b, 12.08)):
                cuts = client.get(f"/api/projects/{cid}/cuts").json()["cuts"]
                put_cuts(client, cid, [c for c in cuts if abs(c["start"] - keep) > EPS])
            client.put(f"/api/reels/{rid}/cut-params?apply=all", json=params(pad_ms=60))
            client.put(
                f"/api/reels/{rid}/cut-params?apply=all", json=params(pad_ms=60, vad_threshold=0.7)
            )
            pa, pb = storage.load_project(a), storage.load_project(b)
            ca = [c.model_dump() for c in pa.cuts]
            cb = [c.model_dump() for c in pb.cuts]
            # the deleted cut's span stays kept (the stricter threshold's wider
            # gap around it is new territory and may be cut)
            assert not covers(ca, (2.08, 2.92)) and covers(ca, (12.08, 12.92))
            assert not covers(cb, (12.08, 12.92)) and covers(cb, (2.08, 2.92))
            assert_clean(pa)
            assert_clean(pb)
        finally:
            storage.delete_reel(rid)

    def _reel_with_clip(self, client):
        rid = client.post("/api/reels", json={"name": "sm"}).json()["reel"]["id"]
        cid = _new_clip(rid)
        reel = storage.load_reel(rid)
        reel.clip_ids = [cid]
        storage.save_reel(reel)
        return rid, cid

    def test_split_edit_diverge_merge_then_recompute(self, client):
        """Halves edited separately, one half moved to other settings, merged:
        every edit is still honoured by the merged clip's next recompute, and
        the right half's different padding leaves no fake restored margins."""
        rid, cid = self._reel_with_clip(client)
        try:
            put_params(client, cid)
            r = client.post(f"/api/projects/{cid}/split", json={"t": 11.0})
            twin = r.json()["clips"][1]["id"]
            # left half: delete the 5..6 cut
            left_cuts = client.get(f"/api/projects/{cid}/cuts").json()["cuts"]
            put_cuts(client, cid, [c for c in left_cuts if abs(c["start"] - 5.08) > EPS])
            # right half: shrink the 12..13 cut, then its own setting change
            right = [dict(c) for c in client.get(f"/api/projects/{twin}/cuts").json()["cuts"]]
            rc = next(c for c in right if abs(c["start"] - 12.08) < EPS)
            rc["start"] = 12.3
            put_cuts(client, twin, right)
            put_params(client, twin, pad_ms=120)

            r = client.post(f"/api/reels/{rid}/merge", json={"left_id": cid})
            assert r.status_code == 200
            merged = storage.load_project(cid)
            assert covers([c.model_dump() for c in merged.cuts], (16.12, 16.88))

            out = put_params(client, cid, pad_ms=100)["cuts"]
            assert not covers(out, (5.0, 6.0))  # left deletion honoured
            m = next(c for c in out if c["id"] == rc["id"])
            assert (m["start"], m["end"]) == (12.3, 12.92)  # right resize exact
            assert not covers(out, (12.0, 12.3))
            # the right half's pad-120 cut was automatic → follows pad 100 now
            assert (16.1, 16.9) in spans(out, "auto")
            p = storage.load_project(cid)
            assert not any(overlap(r, (16.0, 17.0)) > EPS for r in p.restored_spans)
            assert_clean(p)
        finally:
            storage.delete_reel(rid)

    @pytest.mark.parametrize("right_pad", [None, 80, 120])
    def test_cut_crossing_split_point_stays_automatic(self, client, right_pad):
        rid, cid = self._reel_with_clip(client)
        try:
            put_params(client, cid)
            twin = client.post(
                f"/api/projects/{cid}/split", json={"t": 9.5}
            ).json()["clips"][1]["id"]
            if right_pad is not None:
                put_params(client, twin, pad_ms=right_pad)
            client.post(f"/api/reels/{rid}/merge", json={"left_id": cid})
            out = put_params(client, cid, pad_ms=100)["cuts"]
            assert spans(out) == approx_spans([(s + 0.02, e - 0.02) for s, e in BASE])
            assert all(c["source"] == "auto" for c in out)
            assert storage.load_project(cid).restored_spans == []
        finally:
            storage.delete_reel(rid)


class TestRandomEditSequences:
    """Property-style: random hand edits interleaved with random setting
    changes (pad, min silence, threshold → different gaps). Oracle-tracked:
    every hand-edited cut survives exactly, every un-cut region stays uncut
    unless the user cut it again, plus the structural invariants."""

    PARAMS = [
        ({"pad_ms": 80}, 0.5), ({"pad_ms": 40}, 0.5), ({"pad_ms": 140}, 0.5),
        ({"pad_ms": 60}, 0.7), ({"pad_ms": 100}, 0.3), ({"speech_min_silence_ms": 1300}, 0.7),
        ({"pad_ms": 20, "speech_min_silence_ms": 200}, 0.3),
    ]

    def _recompute(self, p: Project, rng) -> None:
        kw, th = rng.choice(self.PARAMS)
        prm = CutParams(vad_threshold=th, **kw)
        cutlib.reconcile_cuts(p, cutlib.recompute_auto(p, SPEECH[th], prm), prm)

    def test_random_sequences(self):
        rng = random.Random(20261212)
        for _trial in range(150):
            p = Project(id="rnd", name="r", source_filename="s.mp4", duration=30.0)
            self._recompute(p, rng)
            edited: dict[str, tuple[float, float, bool]] = {}  # must survive exactly
            uncut: list[tuple[float, float]] = []  # must stay uncut
            pristine = {c.id for c in p.cuts}
            snapshots: list = []  # the UI's undo stack: full lists before each edit
            for _step in range(16):
                act = rng.choice(
                    ["delete", "shrink", "move", "add", "flag", "recompute", "recompute", "undo"]
                )
                autos = [c for c in p.cuts if c.id in pristine]
                if act in ("delete", "shrink", "move", "add", "flag"):
                    snapshots.append(([c.model_copy() for c in p.cuts], dict(edited)))
                if act == "undo" and snapshots:
                    # re-send an earlier full list (maybe from before several
                    # recomputes) and recompute: its hand edits must survive
                    cuts, edited = rng.choice(snapshots)
                    p.cuts = [c.model_copy() for c in cuts]
                    # Known, benign ambiguity: a re-sent edited cut can equal the
                    # automatic cut the latest recompute put in the same place
                    # (its own restored region bounds that cut). It then reads
                    # as automatic; its restored side stays honoured.
                    latest = cutlib._SpanIndex((p.auto_history or [[]])[-1])
                    edited = {
                        cid: v for cid, v in edited.items()
                        if not latest.has(v[0], v[1])
                        or next(c for c in p.cuts if c.id == cid).source == CutSource.manual
                    }
                    uncut, autos = [], []
                    act = "recompute"
                if act == "recompute":
                    before_flags = [c for c in autos if c.transition]
                    self._recompute(p, rng)
                    assert_clean(p)
                    by_id = {c.id: c for c in p.cuts}
                    for cid, (s, e, tr) in edited.items():
                        c = by_id[cid]
                        assert (c.start, c.end, c.transition) == (s, e, tr), cid
                        assert c.source == CutSource.manual
                    # never re-cut automatically (where no user cut covers it;
                    # remnants under SPAN_TOL are float noise by design)
                    ucov = [(c.start, c.end) for c in p.cuts if c.source == CutSource.manual]
                    live = cutlib._subtract(uncut, ucov)
                    for r in (r for r in live if r[1] - r[0] > cutlib.SPAN_TOL):
                        assert not any(
                            overlap((c.start, c.end), r) > EPS
                            for c in p.cuts
                            if c.source == CutSource.auto
                        ), r
                    for f in before_flags:  # transition flag carried
                        hits = [
                            c for c in p.cuts
                            if c.source == CutSource.auto and overlap((c.start, c.end), (f.start, f.end)) > 0
                        ]
                        if hits:
                            assert any(c.transition for c in hits)
                    pristine = {c.id for c in p.cuts if c.source == CutSource.auto}
                elif act == "delete" and autos:
                    c = rng.choice(autos)
                    p.cuts = [x for x in p.cuts if x.id != c.id]
                    uncut.append((c.start, c.end))
                elif act == "shrink" and autos:
                    c = rng.choice(autos)
                    d = rng.uniform(0.01, (c.end - c.start) * 0.8)
                    if rng.random() < 0.5:
                        new = c.model_copy(update={"start": c.start + d})
                        uncut.append((c.start, c.start + d))
                    else:
                        new = c.model_copy(update={"end": c.end - d})
                        uncut.append((c.end - d, c.end))
                    p.cuts = [new if x.id == c.id else x for x in p.cuts]
                    pristine.discard(c.id)
                    edited[c.id] = (new.start, new.end, new.transition)
                elif act == "move" and autos:
                    c = rng.choice(autos)
                    # (a move within SPAN_TOL reads as untouched, by design)
                    d = rng.uniform(0.01, 0.5) * rng.choice([-1, 1])
                    new = c.model_copy(update={"start": c.start + d, "end": c.end + d})
                    # where it lands the user cut again; where it left is un-cut
                    uncut = cutlib._subtract(uncut, [(new.start, new.end)])
                    uncut.extend(cutlib._subtract([(c.start, c.end)], [(new.start, new.end)]))
                    p.cuts = [new if x.id == c.id else x for x in p.cuts]
                    pristine.discard(c.id)
                    edited[c.id] = (new.start, new.end, new.transition)
                elif act == "add":
                    s = rng.uniform(0.5, 28.0)
                    new = CutRegion(
                        id=f"m{rng.random()}", start=s, end=s + rng.uniform(0.05, 1.5),
                        source=CutSource.manual,
                    )
                    p.cuts = p.cuts + [new]
                    edited[new.id] = (new.start, new.end, False)
                    # the user cut it again → no longer an un-cut region
                    uncut = cutlib._subtract(uncut, [(new.start, new.end)])
                elif act == "flag" and autos:
                    c = rng.choice(autos)
                    p.cuts = [
                        x.model_copy(update={"transition": not x.transition}) if x.id == c.id else x
                        for x in p.cuts
                    ]
                # edited cuts stay untouched by the user from here on
                for x in p.cuts:
                    if x.id in edited:
                        edited[x.id] = (x.start, x.end, x.transition)


def test_subtract_and_merge_helpers():
    assert cutlib._subtract([(0.0, 10.0)], [(2.0, 3.0), (2.5, 4.0), (9.0, 12.0)]) == [
        (0.0, 2.0), (4.0, 9.0)
    ]
    assert cutlib._subtract([(0.0, 1.0)], []) == [(0.0, 1.0)]
    assert cutlib._subtract([(0.0, 1.0)], [(0.0, 1.0)]) == []
    assert cutlib.merge_split_spans([(1.0, 5.0)], [(3.0, 8.0)], 4.0) == [(1.0, 8.0)]
    assert cutlib.merge_split_spans([(5.0, 6.0)], [(1.0, 2.0)], 4.0) == []
