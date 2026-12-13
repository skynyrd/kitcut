"""Ground-truth tests for app.engine.breaths (synthetic audio, fixed seeds)."""
from __future__ import annotations

import numpy as np
import pytest

from app.engine.breaths import find_breaths
from app.engine.features import analyze
from tests.engine_synth import SceneBuilder, audible_span, breath_scene

ROOMS = (-70.0, -60.0, -50.0)
SEEDS = range(6)


@pytest.fixture(scope="module")
def results():
    """Run find_breaths on every pause of 18 scenes (~300 breaths, ~430 pauses)."""
    tp = fp = fn = 0
    contain, split, split_free, fp_kinds = [], [], [], []
    per_room = {}
    for room in ROOMS:
        r_tp = r_fp = r_fn = 0
        for seed in SEEDS:
            sc, pauses = breath_scene(seed, room)
            f = analyze(sc.x, sc.sr)
            for kind, w0, w1, truth in pauses:
                det = find_breaths(f, w0 - 0.05, w1 + 0.05)
                matched = set()
                for ev in truth:
                    span = audible_span(sc, ev, 0.0)
                    if span is None:
                        continue
                    hit = [d for d in det
                           if min(d.end, span[1]) - max(d.start, span[0]) >= 0.5 * (span[1] - span[0])]
                    if not hit:
                        r_fn += 1
                        continue
                    r_tp += 1
                    d = hit[0]
                    matched.add(id(d))
                    lo_ms = (span[0] - d.start) * 1000  # ≥ 0: the start is outside the breath
                    hi_ms = (d.end - span[1]) * 1000
                    if kind == "pre":  # the end is the transition into the word
                        (split if d.touches_speech_after else split_free).append((d.end - w1) * 1000)
                        hi_ms = 0.0
                    if kind == "post0":
                        lo_ms = 0.0
                    contain.append(min(lo_ms, hi_ms))
                for d in det:
                    if id(d) not in matched:
                        r_fp += 1
                        fp_kinds.append(kind)
        per_room[room] = (r_tp, r_fp, r_fn)
        tp, fp, fn = tp + r_tp, fp + r_fp, fn + r_fn
    return dict(tp=tp, fp=fp, fn=fn, per_room=per_room, contain=np.array(contain),
                split=np.array(split), split_free=np.array(split_free), fp_kinds=fp_kinds)


def test_precision_and_recall(results):
    r = results
    assert r["tp"] + r["fn"] >= 250
    precision = r["tp"] / max(r["tp"] + r["fp"], 1)
    recall = r["tp"] / max(r["tp"] + r["fn"], 1)
    assert precision >= 0.9, (precision, r["fp_kinds"])
    assert recall >= 0.9, (recall, r["per_room"])
    for room, (tp, fp, fn) in r["per_room"].items():
        assert tp / max(tp + fp, 1) >= 0.9 and tp / max(tp + fn, 1) >= 0.9, (room, tp, fp, fn)


def test_reported_spans_contain_the_breath(results):
    # every free side lies outside the audible breath (tolerance: one frame)
    assert results["contain"].min() >= -5.0


def test_breath_then_speech_is_split_at_the_transition(results):
    split = results["split"]
    assert split.size >= 20
    assert np.all(np.abs(split) <= 30.0), split
    # a breath that ends visibly before the word never runs into it
    assert np.all(results["split_free"] <= 30.0)


def test_no_breaths_in_speech_with_soft_consonants_clicks_and_noise():
    """Words full of fricative onsets/tails (s, ş, f, h) and stops, pauses with
    clicks, lip smacks, mouse clicks and steady noise, and no breath at all."""
    for seed in (0, 1):
        b = SceneBuilder(seed=100 + seed)
        rng = np.random.default_rng(seed)
        t = 0.4
        for k in range(30):
            _, e = b.word(t, onset=str(rng.choice(["s", "sh", "f", "h"])),
                          tail=str(rng.choice(["s", "sh"])) if k % 2 else None,
                          n_syl=int(rng.integers(1, 4)), stop=bool(k % 3 == 0))
            t = e + rng.uniform(0.05, 0.5)
            if k % 4 == 1:
                b.click(t - 0.15, level_db=-16 - rng.uniform(5, 25),
                        style=str(rng.choice(["single", "smack", "mouse"])))
            if k % 10 == 5:
                ev = b.steady_noise(t + 0.1, 1.5, level_db=-60 + rng.uniform(10, 20))
                t = ev.end + 0.2
        sc = b.render(t + 0.5, room_db=-60.0)
        f = analyze(sc.x, sc.sr)
        found = find_breaths(f)
        assert found == [], found


def test_breath_fields():
    b = SceneBuilder(seed=4)
    ev = b.breath(0.5, 0.45, level_db=-36.0)
    s, _ = b.word(ev.end + 0.01, f0=140.0)
    sc = b.render(s + 1.0, room_db=-65.0)
    f = analyze(sc.x, sc.sr)
    found = find_breaths(f, 0.3, s)
    assert len(found) == 1
    br = found[0]
    assert 0.0 < br.confidence <= 1.0
    assert br.touches_speech_after and not br.touches_speech_before
    assert br.start <= ev.start + 0.02 and abs(br.end - s) <= 0.03
    # restricting the window to part of the breath still reports all of it
    part = find_breaths(f, br.start + 0.1, br.start + 0.15)
    assert len(part) == 1 and part[0].start == br.start and part[0].end == br.end
    assert find_breaths(f, 0.0, 0.2) == []
