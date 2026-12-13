"""The edit plan's rules (`engine.plan.problems`) on small hand-made plans."""
import copy

import pytest

from app.engine import plan as P

FD30 = (1, 30)
FD2997 = (1001, 30000)
FD25 = (1, 25)


def make_plan(fd=FD30, seq_fd=None, deltas=(0.004, -0.011), xfade=0.012):
    """Three pieces of clip "a" with a gap between them, joined with the given
    sub-frame audio offsets."""
    seq_fd = seq_fd or fd
    pieces = [(0, 60), (90, 45), (200, 30)]  # (first source frame, timeline frames)
    segs = []
    for v_in, n in pieces:
        s = P.Segment("a", v_in, n, 0.0, 0.0, 0.0, 0.0)
        s.a_in, s.a_out = P.p_in(s, fd), P.p_out(s, fd, seq_fd)
        s.src_start, s.src_end = s.a_in, s.a_out
        segs.append(s)
    seams = []
    for i, d in enumerate(deltas):
        segs[i].a_out += d
        segs[i + 1].a_in += d
        seams.append(P.Seam(left=i, kind="pause", delta=d, xfade=xfade, pause=0.25, target_pause=0.25))
    return segs, seams, {"a": fd}, seq_fd


@pytest.mark.parametrize("fd,seq_fd", [(FD30, None), (FD2997, None), (FD25, FD2997), (FD2997, FD25)])
def test_a_sound_plan_has_no_problems(fd, seq_fd):
    segs, seams, fds, seq = make_plan(fd, seq_fd)
    assert P.problems(segs, seams, fds, seq, P.PlanParams()) == []


@pytest.mark.parametrize("fd,seq_fd", [(FD30, None), (FD2997, None), (FD25, FD2997)])
def test_sound_is_exactly_as_long_as_picture(fd, seq_fd):
    """Both sides of a seam shift by the same delta, so nothing drifts."""
    segs, seams, fds, seq = make_plan(fd, seq_fd)
    sound = sum(s.a_out - s.a_in for s in segs)
    picture = sum(P.frames_s(s.n, seq) for s in segs)
    assert sound == pytest.approx(picture, abs=1e-9)


def test_picture_times_are_exact_for_fractional_rates():
    s = P.Segment("a", 30000, 1001, 0.0, 0.0, 0.0, 0.0)
    assert P.p_in(s, FD2997) == pytest.approx(1001.0, abs=1e-12)
    # 1001 timeline frames at 25 fps after frame 30000 of a 29.97 clip
    assert P.p_out(s, FD2997, FD25) == pytest.approx(1001.0 + 1001 / 25, abs=1e-12)
    assert P.frame_s(FD2997) == pytest.approx(0.0333666667, abs=1e-9)


def _broken(mutate, params=None):
    segs, seams, fds, seq = make_plan()
    segs, seams = copy.deepcopy(segs), copy.deepcopy(seams)
    mutate(segs, seams)
    return P.problems(segs, seams, fds, seq, params or P.PlanParams())


def test_one_sided_shift_is_caught():
    def m(segs, seams):
        segs[0].a_out += 0.003  # the left sound alone moved: sound would slide
    out = _broken(m)
    assert any("left sound end" in p for p in out)


def test_delta_larger_than_half_a_frame_is_caught():
    def m(segs, seams):
        d = 0.02 - seams[0].delta
        seams[0].delta += d
        segs[0].a_out += d
        segs[1].a_in += d
    assert any("exceeds" in p for p in _broken(m))


def test_any_delta_is_caught_when_subframe_audio_is_off():
    out = _broken(lambda segs, seams: None, P.PlanParams(subframe_audio=False))
    assert sum("exceeds" in p for p in out) == 2


def test_missing_and_duplicate_seams_are_caught():
    assert any("no seam after" in p for p in _broken(lambda segs, seams: seams.pop()))

    def dup(segs, seams):
        seams.append(copy.deepcopy(seams[0]))
    assert any("second seam" in p for p in _broken(dup))


def test_overlapping_pieces_and_empty_ranges_are_caught():
    def overlap(segs, seams):
        segs[1].v_in = 30  # starts before the first piece ends
    assert any("overlaps" in p for p in _broken(overlap))

    def empty(segs, seams):
        segs[2].n = 0
    assert any("plays for 0 frames" in p for p in _broken(empty))


def test_junction_kind_must_match_the_clips():
    def m(segs, seams):
        seams[0].kind = "junction"  # same clip on both sides
    assert any("does not match its clips" in p for p in _broken(m))

    segs, seams, fds, seq = make_plan()
    segs[2].clip_id = "b"
    fds["b"] = FD30
    assert any("does not match its clips" in p for p in P.problems(segs, seams, fds, seq))
    seams[1].kind = "junction"
    assert P.problems(segs, seams, fds, seq) == []


def test_outer_edges_carry_no_offset():
    def m(segs, seams):
        segs[0].a_in += 0.01
        segs[-1].a_out -= 0.01
    out = _broken(m)
    assert any("first segment" in p for p in out) and any("last segment" in p for p in out)


def test_plan_serialises_to_plain_data():
    segs, seams, fds, seq = make_plan()
    plan = P.EditPlan(segs, seams, fds, seq, P.PlanParams(feel=P.Feel.natural))
    d = plan.to_dict()
    assert d["params"]["feel"] == "natural" and d["seq_fd"] == [1, 30] and d["fds"] == {"a": [1, 30]}
    assert d["segments"][1]["v_in"] == 90 and d["seams"][0]["kind"] == "pause"
    import json
    json.dumps(d)


def test_cut_keys_identify_the_removal_not_the_settings():
    assert P.cut_key("clipA", 12.3449, 13.0001) == "clipA:12345-13000"
    assert P.cut_key("clipA", 12.3451, 13.0004) == P.cut_key("clipA", 12.345, 13.0)
    assert P.cut_key("clipA", 12.345, 13.0) != P.cut_key("clipB", 12.345, 13.0)
    assert P.cut_key("clipA", 12.345, 13.0) != P.cut_key("clipA", 12.345, 13.1)
    assert P.junction_key("clipA", "clipB") == "clipA|clipB"
    assert P.junction_key("clipA", "clipB") != P.junction_key("clipB", "clipA")


def test_seam_adjust_round_trips_and_knows_when_it_is_empty():
    assert P.SeamAdjust().is_empty()
    adj = P.SeamAdjust(pause=0.25, left_frames=-2, right_frames=1, breaths="keep")
    assert not adj.is_empty()
    assert P.SeamAdjust.from_dict(adj.to_dict()) == adj
    assert P.SeamAdjust.from_dict({}) == P.SeamAdjust()
    assert not P.SeamAdjust(pause=0.0).is_empty()   # a pause of zero is a choice, not "nothing"


def test_seam_key_is_part_of_the_serialised_plan():
    seam = P.Seam(left=0, kind="pause", key=P.cut_key("c", 1.0, 2.0))
    assert seam.to_dict()["key"] == "c:1000-2000"
    assert P.Seam(left=0, kind="pause").key == ""
