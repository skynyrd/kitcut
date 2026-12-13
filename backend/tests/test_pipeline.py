"""The reel processing pipeline (app/pipeline.py): stage machine, ordering and
concurrency limits, cancel, failure isolation, clips added/removed mid-run,
restart recovery, the reel-wide steps (proofreading, clean-up, subtitles),
and the HTTP/WebSocket surface.

Speech recognition, ffmpeg and VAD are fakes (tests/fakes.py); Claude is
off (KITCUT_LLM=off) or the stand-in CLI (tests/stub_claude.py), so nothing
reaches the real `claude`."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import (autoclean, ffmpeg_utils, glossary, llm, pipeline, planning, proofread, proofread_api, storage,
                 subtitle_store)
from app import main as main_mod
from app import subtitles_api
from app import transcribe as transcribe_mod
from app.models import Project, ProjectStatus, Reel
from tests.fakes import FakeASR, Tracker, fake_media, isolate_storage, segments, write_wav


@pytest.fixture
def base(tmp_path, monkeypatch):
    """Fake media and recogniser; the real reel-wide steps (Claude off). The
    fake sound is a second of faint hiss, too little to plan an edit on: the
    subtitles are timed on the cut list's layout instead (what they fall
    back to when a reel has no plan)."""
    isolate_storage(monkeypatch, tmp_path)
    monkeypatch.setattr(planning, "reel_subtitle_timeline", lambda reel_id: None)
    monkeypatch.setattr(planning, "subtitle_tag", lambda reel_id: None)
    audio = fake_media(monkeypatch)
    asr = FakeASR()
    monkeypatch.setattr(main_mod, "transcribe", asr)
    proxies: list[str] = []
    monkeypatch.setattr(main_mod, "_enqueue_proxy", lambda cid: proxies.append(cid))
    monkeypatch.setattr(pipeline, "_runs", {})
    monkeypatch.setattr(proofread_api, "_jobs", {})
    monkeypatch.setattr(subtitles_api, "_build_jobs", {})
    monkeypatch.setattr(main_mod, "_autoclean_jobs", {})
    return SimpleNamespace(tmp=tmp_path, audio=audio, asr=asr, proxies=proxies, cleanups=[],
                           proofreads=[], builds=[], order=[], hooks={})


@pytest.fixture
def env(base, monkeypatch):
    """`base` with the reel-wide steps replaced by recorders, and Claude
    counted as there (none of them asks it). A hook in `env.hooks[name]`
    runs inside that step's work (to fail it, or hold it)."""
    monkeypatch.setattr(llm, "problem", lambda: None)

    def statuses(reel_id):
        reel = storage.load_reel(reel_id)
        return [storage.load_project(c).status.value for c in reel.clip_ids]

    def fake_autoclean(reel_id, use_llm=True, auto_apply=False, min_confidence=0.7):
        def work(progress, is_cancelled):
            base.order.append("autoclean")
            reel = storage.load_reel(reel_id)
            base.cleanups.append({
                "reel_id": reel_id,
                "use_llm": use_llm,
                "auto_apply": auto_apply,
                "statuses": statuses(reel_id),
                "cut": [storage.load_project(c).auto_history is not None for c in reel.clip_ids],
            })
            progress(0.5, "thinking")
            base.hooks.get("autoclean", lambda p, c: None)(progress, is_cancelled)
            return {"suggestions": 0, "engine": "lexicon", "warnings": []}

        return work

    def fake_proofread(reel_id, auto_apply=False, clip_ids=None, **kw):
        def work(progress, is_cancelled):
            started = time.time()
            base.order.append("proofread")
            base.proofreads.append({"reel_id": reel_id, "auto_apply": auto_apply,
                                    "clip_ids": clip_ids, "statuses": statuses(reel_id)})
            progress(0.5, "asking Claude")
            base.hooks.get("proofread", lambda p, c: None)(progress, is_cancelled)
            # a result that names the clips it read, as the real one does
            result = proofread.load_result(reel_id) or {"corrections": [], "unclear": []}
            result["read_clips"] = {**(proofread.read_clips(result) or {}),
                                    **{cid: started for cid in clip_ids}}
            proofread.save_result(reel_id, result)
            return {"corrections": 3, "new": ["x", "y", "z"], "words": 30, "engine": "claude",
                    "applied": [{"id": "x"}, {"id": "y"}], "review": [{"id": "z"}], "warnings": []}

        return work

    def fake_subtitles(reel_id, translate=True, retranslate=False):
        def work(progress, is_cancelled):
            base.order.append("subtitles")
            base.builds.append({"reel_id": reel_id, "translate": translate, "statuses": statuses(reel_id)})
            progress(0.5, "placing words")
            base.hooks.get("subtitles", lambda p, c: None)(progress, is_cancelled)
            return {"spoken": "tr", "languages": ["tr", "en"], "cues": 12,
                    "tracks": {"tr": {"cues": 12, "untranslated": 0}, "en": {"cues": 12, "untranslated": 0}},
                    "warnings": []}

        return work

    monkeypatch.setattr(pipeline.autoclean, "make_work", fake_autoclean)
    monkeypatch.setattr(pipeline.proofread, "make_work", fake_proofread)
    monkeypatch.setattr(subtitles_api, "make_work", fake_subtitles)
    return base


def make_reel(tmp, n, reel_id="reel_t", start=0) -> list[str]:
    """A reel of `n` clips whose sources are symlinks to files in `tmp/shoot`."""
    folder = tmp / "shoot"
    folder.mkdir(exist_ok=True)
    ids = []
    for i in range(start, start + n):
        f = folder / f"{reel_id}_C{i + 1:04d}.mov"
        f.write_bytes(b"not really a video")
        ids.append(main_mod._create_clip_from_path(str(f), reel_id=reel_id).id)
    reel = storage.load_reel(reel_id) or Reel(id=reel_id, name="shoot")
    reel.clip_ids += ids
    storage.save_reel(reel)
    return ids


def run_pipeline(reel_id, during=None, **kw):
    async def go():
        pipeline.start(reel_id, **kw)
        run = pipeline._runs[reel_id]
        if during is not None:
            await during(run)
        await run.task
        return run

    return asyncio.run(go())


async def wait_for(event: threading.Event) -> None:
    assert await asyncio.to_thread(event.wait, 10), "timed out"


def stages(run) -> dict[str, str]:
    return {cid: c.stage for cid, c in run.clips.items()}


def step(run, name: str) -> dict:
    """A reel-wide step's status, by name."""
    return next(s for s in run.status()["reel_steps"] if s["name"] == name)


class TestStageMachine:
    def test_every_clip_goes_audio_transcribe_cut_in_order(self, env, monkeypatch):
        ids = make_reel(env.tmp, 4)
        seen: list[tuple[str, str]] = []
        orig = pipeline.ReelRun.set_stage

        def spy(self, c, stage, **fields):
            seen.append((c.id, stage))
            return orig(self, c, stage, **fields)

        monkeypatch.setattr(pipeline.ReelRun, "set_stage", spy)
        run = run_pipeline("reel_t")

        assert run.state == "done"
        assert stages(run) == {cid: "done" for cid in ids}
        for cid in ids:
            mine = [s for c, s in seen if c == cid]
            assert mine == ["audio", "queued", "transcribing", "cutting", "done"]
            p = storage.load_project(cid)
            assert p.status == ProjectStatus.transcribed
            assert p.segments and p.auto_history is not None  # transcribed and cut
            assert p.probe_fp is not None  # export metadata read while connected
        assert env.asr.tracker.calls == ids  # reel order
        assert env.proxies == ids  # every clip's proxy was asked for
        status = run.status()
        assert status["progress"] == 1.0
        assert status["counts"]["done"] == 4
        assert status["message"] == "done: 4 of 4 clips ready"

    def test_the_sound_is_measured_for_the_plan_while_processing(self, env, monkeypatch):
        from app import planning
        from app.engine import cache as feature_cache

        ids = make_reel(env.tmp, 3)
        measured, real = [], feature_cache.features_for_path

        def spy(audio, **kw):
            measured.append(str(audio))
            if len(measured) == 2:
                raise OSError("disk full")  # one clip's measurements fail: no harm done
            return real(audio, **kw)

        monkeypatch.setattr(feature_cache, "features_for_path", spy)
        run = run_pipeline("reel_t")
        assert run.state == "done" and stages(run) == {cid: "done" for cid in ids}
        audios = [storage.audio_path(cid).resolve() for cid in ids]
        # the cut settings use the same measurements (dead air): a clip measured
        # while processing is not measured again; the one that failed is, when
        # its cut settings need it
        failed = measured[1]
        assert sorted(set(measured)) == sorted(str(a) for a in audios)
        assert len(measured) == 4 and measured.count(failed) == 2
        assert all(feature_cache.cache_path(a).exists() for a in audios)
        # the plan finds them in memory: nothing is measured again
        for a in audios:
            planning.clip_features(a)
        assert len(measured) == 4

    def test_audio_already_extracted_does_not_stall_the_run(self, env, monkeypatch):
        # After a restart the audio is usually there already, so the worker
        # can finish before the loop even waits on it: the await then returns
        # at once and the worker's "extracting" notice lands afterwards. It
        # must not put a clip that has moved on back in "audio" (that once
        # left the coordinator looping without yielding, freezing the server).
        # An executor that finishes each job before submit() returns makes
        # that timing certain.
        import concurrent.futures as cf

        class FinishedOnSubmit(cf.Executor):
            def submit(self, fn, /, *args, **kwargs):
                fut: cf.Future = cf.Future()

                def job():
                    try:
                        fut.set_result(fn(*args, **kwargs))
                    except BaseException as exc:  # noqa: BLE001
                        fut.set_exception(exc)

                t = threading.Thread(target=job)
                t.start()
                t.join()
                return fut

        monkeypatch.setattr(pipeline, "_AUDIO_POOL", FinishedOnSubmit())
        ids = make_reel(env.tmp, 5)
        passes = {"n": 0}
        orig = pipeline.ReelRun.sync_clips

        def counting(self):
            passes["n"] += 1
            if passes["n"] > 100:
                raise RuntimeError("the coordinator is spinning")
            return orig(self)

        monkeypatch.setattr(pipeline.ReelRun, "sync_clips", counting)
        run = run_pipeline("reel_t")
        assert run.state == "done", run.error
        assert stages(run) == {cid: "done" for cid in ids}
        assert env.asr.tracker.calls == ids

    def test_transcriptions_never_overlap_but_audio_extractions_do(self, env, monkeypatch):
        audio = fake_media(monkeypatch, audio_s=0.2)
        a = make_reel(env.tmp, 3, reel_id="reel_a")
        b = make_reel(env.tmp, 3, reel_id="reel_b")

        async def go():
            pipeline.start("reel_a")
            pipeline.start("reel_b")  # two reels at once still share one recogniser
            await asyncio.gather(pipeline._runs["reel_a"].task, pipeline._runs["reel_b"].task)

        asyncio.run(go())
        assert env.asr.tracker.max_active == 1
        assert sorted(env.asr.tracker.calls) == sorted(a + b)
        assert [c for c in env.asr.tracker.calls if c in a] == a
        assert 2 <= audio.max_active <= pipeline.AUDIO_JOBS

    def test_already_processed_clips_are_skipped(self, env):
        ids = make_reel(env.tmp, 2)
        run_pipeline("reel_t")
        assert len(env.asr.tracker.calls) == 2
        # a transcribed clip whose cut settings were never applied (the old
        # browser loop died before it got there) only gets the cut stage
        cut_missing = make_reel(env.tmp, 1, start=10)[0]
        p = storage.load_project(cut_missing)
        p.status, p.segments = ProjectStatus.transcribed, segments()
        storage.save_project(p)
        # a library clip never needs transcribing
        asset = make_reel(env.tmp, 1, start=20)[0]
        p = storage.load_project(asset)
        p.asset_id, p.status = "asset_x", ProjectStatus.transcribed
        storage.save_project(p)
        fresh = make_reel(env.tmp, 1, start=30)[0]

        run = run_pipeline("reel_t")
        assert env.asr.tracker.calls[2:] == [fresh]  # only the new clip was transcribed
        assert run.clips[ids[0]].stage == "skipped" and run.clips[ids[0]].note == "already processed"
        assert run.clips[asset].stage == "skipped"
        assert run.clips[cut_missing].stage == "done"
        assert storage.load_project(cut_missing).auto_history is not None
        assert run.clips[fresh].stage == "done"


class TestFailuresAndCancel:
    def test_a_failed_clip_does_not_stop_the_others(self, env):
        ids = make_reel(env.tmp, 3)
        env.asr.fail = {ids[1]}
        run = run_pipeline("reel_t")
        assert run.state == "done"
        assert stages(run) == {ids[0]: "done", ids[1]: "error", ids[2]: "done"}
        assert "recogniser exploded" in run.clips[ids[1]].error
        p = storage.load_project(ids[1])
        assert p.status == ProjectStatus.error and "recogniser exploded" in p.error
        assert len(env.cleanups) == 1  # the clean-up still runs on the others
        # a second run retries just the failed clip
        env.asr.fail = set()
        run = run_pipeline("reel_t")
        assert env.asr.tracker.calls[-1] == ids[1]
        assert run.clips[ids[1]].stage == "done"

    def test_cancel_finishes_the_current_clip_and_starts_nothing_new(self, env):
        ids = make_reel(env.tmp, 4)
        gate = threading.Event()
        env.asr.gates[ids[1]] = gate
        env.asr.started[ids[1]] = threading.Event()

        async def during(run):
            await wait_for(env.asr.started[ids[1]])
            status = pipeline.cancel("reel_t")
            assert status["cancel_requested"] is True
            assert status["message"] == "cancelling after the current step…"
            gate.set()

        run = run_pipeline("reel_t", during=during)
        assert run.state == "cancelled"
        assert env.asr.tracker.calls == ids[:2]
        assert stages(run) == {ids[0]: "done", ids[1]: "done", ids[2]: "queued", ids[3]: "queued"}
        assert run.clips[ids[3]].note == "not started (cancelled)"
        for cid in ids[:2]:  # finished clips intact
            assert storage.load_project(cid).status == ProjectStatus.transcribed
        for cid in ids[2:]:  # the rest untouched
            p = storage.load_project(cid)
            assert p.status == ProjectStatus.created and p.error is None
        assert env.cleanups == [] and env.order == []  # no reel-wide steps after a cancel
        assert [s.state for s in run.steps] == ["cancelled"] * 3
        assert run.job.state.value == "done"

    def test_the_generic_job_cancel_also_stops_it(self, env):
        ids = make_reel(env.tmp, 3)
        env.asr.gates[ids[0]] = gate = threading.Event()
        env.asr.started[ids[0]] = threading.Event()

        async def during(run):
            await wait_for(env.asr.started[ids[0]])
            assert main_mod.cancel_job(run.job.id) == {"cancelled": True}
            gate.set()

        run = run_pipeline("reel_t", during=during)
        assert run.state == "cancelled" and env.asr.tracker.calls == ids[:1]

    def test_clip_removed_mid_run_is_skipped(self, env):
        ids = make_reel(env.tmp, 3)
        env.asr.gates[ids[0]] = gate = threading.Event()
        env.asr.started[ids[0]] = threading.Event()

        async def during(run):
            await wait_for(env.asr.started[ids[0]])
            reel = storage.load_reel("reel_t")
            reel.clip_ids.remove(ids[2])
            storage.save_reel(reel)
            gate.set()

        run = run_pipeline("reel_t", during=during)
        assert run.clips[ids[2]].stage == "skipped"
        assert run.clips[ids[2]].note == "removed from the reel"
        assert ids[2] not in env.asr.tracker.calls

    def test_clip_added_mid_run_is_processed_too(self, env):
        ids = make_reel(env.tmp, 2)
        env.asr.gates[ids[0]] = gate = threading.Event()
        env.asr.started[ids[0]] = threading.Event()
        added: list[str] = []

        async def during(run):
            await wait_for(env.asr.started[ids[0]])
            added.extend(make_reel(env.tmp, 1, start=5))
            gate.set()

        run = run_pipeline("reel_t", during=during)
        assert env.asr.tracker.calls == ids + added
        assert run.clips[added[0]].stage == "done"
        assert env.proxies == ids + added

    def test_missing_source_is_a_clear_per_clip_error(self, env):
        ids = make_reel(env.tmp, 2)
        original = env.tmp / "shoot" / "reel_t_C0001.mov"
        original.rename(env.tmp / "elsewhere.mov")  # the drive is unplugged
        run = run_pipeline("reel_t")
        c = run.clips[ids[0]]
        assert c.stage == "error"
        assert c.error.startswith("source missing: reconnect the drive")
        assert str(original) in c.error
        assert run.clips[ids[1]].stage == "done"


class TestReelSteps:
    def test_cleanup_runs_once_after_the_last_clip(self, env):
        make_reel(env.tmp, 3)
        run = run_pipeline("reel_t")
        assert len(env.cleanups) == 1
        call = env.cleanups[0]
        assert call["statuses"] == ["transcribed"] * 3 and all(call["cut"])
        assert call["auto_apply"] is True and call["use_llm"] is True
        assert step(run, "autoclean")["state"] == "done"
        # registered as the reel's clean-up job (GET /autoclean shows it)
        assert main_mod._autoclean_jobs["reel_t"]

    def test_cleanup_skipped_when_turned_off(self, env):
        make_reel(env.tmp, 2)
        run = run_pipeline("reel_t", autoclean=False)
        assert env.cleanups == []
        cleanup = step(run, "autoclean")
        assert cleanup["state"] == "skipped" and cleanup["message"] == "turned off"
        assert run.progress() == 1.0

    def test_cleanup_not_rerun_when_nothing_new(self, env):
        make_reel(env.tmp, 2)
        run_pipeline("reel_t")
        autoclean.save_result("reel_t", {"suggestions": []})  # a clean-up exists
        run = run_pipeline("reel_t")
        assert len(env.cleanups) == 1
        assert step(run, "autoclean")["message"] == "no new clips since the last clean-up"

    def test_cleanup_runs_again_for_a_clip_transcribed_again_by_its_own_button(self, env):
        ids = make_reel(env.tmp, 2)
        run_pipeline("reel_t")
        autoclean.save_result("reel_t", {"suggestions": [], "read_at": time.time()})  # that run's clean-up
        run = run_pipeline("reel_t")
        assert len(env.cleanups) == 1
        # its words are new, and what was removed from them is back
        main_mod.transcribe_clip(ids[0], "small", None, lambda *a: None, lambda: False)
        run = run_pipeline("reel_t")
        assert set(stages(run).values()) == {"skipped"}  # nothing to transcribe or cut
        assert len(env.cleanups) == 2 and step(run, "autoclean")["state"] == "done"
        # a result that says only when it was stored is compared by that
        autoclean.save_result("reel_t", {"suggestions": [], "created_at": time.time()})
        run = run_pipeline("reel_t")
        assert len(env.cleanups) == 2
        assert step(run, "autoclean")["message"] == "no new clips since the last clean-up"

    def test_real_cleanup_without_claude_reports_it_plainly(self, base, monkeypatch):
        def with_filler(*a, **kw):
            out = base.asr(*a, **kw)
            out["segments"] = segments("bugün ııı yeni bir kamera")
            return out

        monkeypatch.setattr(main_mod, "transcribe", with_filler)
        make_reel(base.tmp, 2)
        run = run_pipeline("reel_t")  # Claude wanted, but KITCUT_LLM=off
        cleanup = step(run, "autoclean")
        assert cleanup["state"] == "done"
        assert cleanup["summary"] == "2 removed, 0 to check"  # the "ııı" of each clip
        assert cleanup["note"].startswith("Claude was not used, so only the built-in list")
        assert "Reason: Claude is turned off" in cleanup["note"]
        assert "built-in list" in cleanup["note"]
        result = autoclean.load_result("reel_t")
        assert result["counts"]["applied"] == 2 and result["engine"] == "lexicon"


class TestProofreadingAndSubtitles:
    def test_proofreading_then_clean_up_then_subtitles(self, env):
        ids = make_reel(env.tmp, 3)
        run = run_pipeline("reel_t")
        assert env.order == ["proofread", "autoclean", "subtitles"]
        assert env.proofreads == [{"reel_id": "reel_t", "auto_apply": True, "clip_ids": ids,
                                   "statuses": ["transcribed"] * 3}]
        assert env.builds == [{"reel_id": "reel_t", "translate": True, "statuses": ["transcribed"] * 3}]
        steps = run.status()["reel_steps"]
        assert [(s["name"], s["label"], s["state"]) for s in steps] == [
            ("proofread", "Proofreading", "done"), ("autoclean", "Clean-up", "done"),
            ("subtitles", "Subtitles", "done")]
        assert step(run, "proofread")["summary"] == "2 corrected, 0 to check"
        assert step(run, "subtitles")["summary"] == "Turkish, English: 12 subtitles"
        # registered where the features' own endpoints look for their jobs
        assert proofread_api._jobs["reel_t"] and subtitles_api._build_jobs["reel_t"]
        assert run.status()["options"] == {"model_size": run.options.model_size, "language": None,
                                           "autoclean": True, "proofread": True, "subtitles": True,
                                           "use_llm": True}

    def test_turned_off_or_without_claude(self, env, monkeypatch):
        make_reel(env.tmp, 2)
        run = run_pipeline("reel_t", proofread=False, subtitles=False)
        assert env.order == ["autoclean"]
        assert step(run, "proofread")["message"] == step(run, "subtitles")["message"] == "turned off"
        assert run.status()["options"]["proofread"] is False and run.status()["options"]["subtitles"] is False
        make_reel(env.tmp, 1, start=5)
        run = run_pipeline("reel_t", use_llm=False)
        assert step(run, "proofread")["message"] == "it needs Claude, which is turned off for this run"
        assert env.proofreads == [] and env.builds[-1]["translate"] is False
        make_reel(env.tmp, 1, start=6)
        monkeypatch.setattr(llm, "problem", lambda: "Claude Code is not installed (no `claude` command found)")
        run = run_pipeline("reel_t")
        assert step(run, "proofread")["message"] == (
            "it needs Claude: Claude Code is not installed (no `claude` command found)")
        assert env.proofreads == [] and step(run, "subtitles")["state"] == "done"

    def test_a_second_run_reads_only_what_is_new(self, env):
        ids = make_reel(env.tmp, 2)
        run_pipeline("reel_t")
        run = run_pipeline("reel_t")  # nothing new
        assert len(env.proofreads) == 1
        assert step(run, "proofread")["message"] == "nothing new to proofread since the last proofreading"
        more = make_reel(env.tmp, 1, start=5)
        run_pipeline("reel_t")
        assert env.proofreads[-1]["clip_ids"] == more
        # a clip this run transcribes again is read again
        p = storage.load_project(ids[0])
        p.status = ProjectStatus.created
        storage.save_project(p)
        run_pipeline("reel_t")
        assert env.proofreads[-1]["clip_ids"] == [ids[0]]
        # a result from before results named the clips they read: what this run transcribed
        result = proofread.load_result("reel_t")
        del result["read_clips"]
        proofread.save_result("reel_t", result)
        later = make_reel(env.tmp, 1, start=7)
        run_pipeline("reel_t")
        assert env.proofreads[-1]["clip_ids"] == later and len(env.proofreads) == 4

    def test_a_clip_transcribed_again_by_its_own_button_is_read_again(self, env):
        ids = make_reel(env.tmp, 2)
        run_pipeline("reel_t")
        read = proofread.read_clips(proofread.load_result("reel_t"))
        assert all(storage.load_project(c).transcribed_at <= read[c] for c in ids)
        with TestClient(main_mod.app) as client:
            assert client.get("/api/reels/reel_t/proofread").json()["unread_clips"] == []
            job = client.post(f"/api/projects/{ids[1]}/transcribe", json={"model_size": "small"}).json()
            for _ in range(300):
                if client.get(f"/api/jobs/{job['job_id']}").json()["state"] in ("done", "error"):
                    break
                time.sleep(0.02)
            # its words are new, and what was corrected in them is gone: it is named as not read
            assert [c["id"] for c in client.get("/api/reels/reel_t/proofread").json()["unread_clips"]] == [ids[1]]
        # the next run has nothing to transcribe or cut, and reads that clip
        run = run_pipeline("reel_t")
        assert set(stages(run).values()) == {"skipped"}
        assert len(env.proofreads) == 2 and env.proofreads[-1]["clip_ids"] == [ids[1]]
        run = run_pipeline("reel_t")
        assert len(env.proofreads) == 2
        assert step(run, "proofread")["message"] == "nothing new to proofread since the last proofreading"
        # a transcription thrown away is forgotten with its words
        with TestClient(main_mod.app) as client:
            assert client.post(f"/api/projects/{ids[0]}/reset-transcription").json()["transcribed_at"] is None

    def test_a_failing_step_leaves_the_next_ones_running(self, env):
        make_reel(env.tmp, 2)

        def boom(progress, cancelled):
            raise RuntimeError("Claude fell over")

        env.hooks["proofread"] = boom
        run = run_pipeline("reel_t")
        assert run.state == "done" and env.order == ["proofread", "autoclean", "subtitles"]
        failed = step(run, "proofread")
        assert failed["state"] == "error" and failed["error"] == "Claude fell over"
        assert step(run, "autoclean")["state"] == step(run, "subtitles")["state"] == "done"
        env.hooks["proofread"] = lambda p, c: None
        run = run_pipeline("reel_t")  # nothing was read: the next run reads it
        assert step(run, "proofread")["state"] == "done" and len(env.proofreads) == 2

    def test_cancel_stops_the_running_step_and_the_rest(self, env):
        from app.jobs import jobs

        make_reel(env.tmp, 2)
        entered = threading.Event()

        def hold(progress, cancelled):
            entered.set()
            deadline = time.monotonic() + 10
            while not cancelled() and time.monotonic() < deadline:
                time.sleep(0.01)
            raise subtitle_store.Cancelled("subtitle build cancelled")

        env.hooks["subtitles"] = hold

        async def during(run):
            await wait_for(entered)
            pipeline.cancel("reel_t")

        run = run_pipeline("reel_t", during=during)
        assert run.state == "cancelled"
        assert [(s.name, s.state) for s in run.steps] == [
            ("proofread", "done"), ("autoclean", "done"), ("subtitles", "cancelled")]
        assert jobs.get(subtitles_api._build_jobs["reel_t"]).error == "subtitle build cancelled"
        # cancelled during the first step: none of the others starts
        env.order.clear()
        entered.clear()
        env.hooks.clear()
        env.hooks["proofread"] = hold
        make_reel(env.tmp, 1, start=5)
        run = run_pipeline("reel_t", during=during)
        assert env.order == ["proofread"]
        assert [s.state for s in run.steps] == ["cancelled"] * 3

    def test_the_steps_fill_the_rest_of_the_bar(self, env):
        make_reel(env.tmp, 1)
        seen = []

        def look(name):
            def hook(progress, cancelled):
                run = pipeline._runs["reel_t"]
                st = next(s for s in run.steps if s.name == name)
                deadline = time.monotonic() + 10
                while st.progress < 0.5 and time.monotonic() < deadline:  # the step's own 0.5
                    time.sleep(0.01)
                seen.append((name, run.progress(), run.message()))

            return hook

        for name in ("proofread", "autoclean", "subtitles"):
            env.hooks[name] = look(name)
        run = run_pipeline("reel_t")
        assert seen == [("proofread", 0.9167, "proofreading: asking Claude"),
                        ("autoclean", 0.95, "clean-up: thinking"),
                        ("subtitles", 0.9833, "subtitles: placing words")]
        assert run.progress() == 1.0

    def test_a_job_started_by_hand_is_waited_for_and_not_done_twice(self, env, monkeypatch):
        from app.jobs import JobState, jobs

        monkeypatch.setattr(pipeline, "WAIT_POLL_S", 0.02)
        ids = make_reel(env.tmp, 2)
        mine = jobs.create("proofread")  # the user's, started while the clips were transcribed
        mine.state = JobState.running
        proofread_api._jobs["reel_t"] = mine.id
        waiting = []

        async def during(run):
            deadline = time.monotonic() + 10
            while step(run, "proofread")["message"] != "waiting for the proofreading started by hand":
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            waiting.append(run.status()["message"])
            # it reads every clip as they are now, then ends
            proofread.save_result("reel_t", {"corrections": [], "unclear": [],
                                             "read_clips": {cid: time.time() for cid in ids}})
            mine.state = JobState.done

        run = run_pipeline("reel_t", during=during)
        assert waiting == ["proofreading: waiting for the proofreading started by hand"]
        assert env.proofreads == [] and proofread_api._jobs["reel_t"] == mine.id
        assert step(run, "proofread")["state"] == "skipped"
        assert step(run, "proofread")["message"] == (
            "nothing new to proofread since the last proofreading (after the proofreading started by hand)")
        # one that read the clips before this run transcribed them again does not cover them
        p = storage.load_project(ids[1])
        p.status = ProjectStatus.created
        storage.save_project(p)
        mine.state = JobState.running

        async def ends(run):
            await asyncio.sleep(0.1)
            mine.state = JobState.done

        run = run_pipeline("reel_t", during=ends)
        assert [c["clip_ids"] for c in env.proofreads] == [[ids[1]]]
        assert step(run, "proofread")["state"] == "done"

    def test_cancel_while_waiting_leaves_the_users_job_alone(self, env, monkeypatch):
        from app.jobs import JobState, jobs

        monkeypatch.setattr(pipeline, "WAIT_POLL_S", 0.02)
        make_reel(env.tmp, 1)
        mine = jobs.create("subtitles")
        mine.state = JobState.running
        subtitles_api._build_jobs["reel_t"] = mine.id

        async def during(run):
            deadline = time.monotonic() + 10
            while step(run, "subtitles")["message"] != "waiting for the subtitles started by hand":
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            pipeline.cancel("reel_t")

        run = run_pipeline("reel_t", during=during)
        assert run.state == "cancelled" and step(run, "subtitles")["state"] == "cancelled"
        assert env.builds == [] and mine.state == JobState.running and not mine.cancel_requested

    def test_subtitle_languages_are_stored_and_checked(self, env):
        make_reel(env.tmp, 1)
        run_pipeline("reel_t", subtitle_languages=["tr", "en"])
        assert subtitle_store.load("reel_t")["settings"]["languages"] == ["tr", "en"]
        with TestClient(main_mod.app) as client:
            for bad, msg in ((["tr", "xx"], "unknown subtitle language"), ([], "non-empty"),
                             (["tr", "tr"], "twice")):
                r = client.post("/api/reels/reel_t/process", json={"subtitle_languages": bad})
                assert r.status_code == 400 and msg in r.json()["detail"], r.text
            assert client.get("/api/reels/reel_t/process").json()["state"] == "done"  # nothing started
            r = client.post("/api/reels/reel_t/process",
                            json={"subtitle_languages": ["en"], "proofread": False, "subtitles": True})
            assert r.status_code == 200 and r.json()["options"]["proofread"] is False
            for _ in range(300):
                if client.get("/api/reels/reel_t/process").json()["state"] != "running":
                    break
                time.sleep(0.02)
        assert subtitle_store.load("reel_t")["settings"]["languages"] == ["en"]

    def test_the_real_steps_without_claude(self, base):
        make_reel(base.tmp, 2)
        run = run_pipeline("reel_t", subtitle_languages=["tr", "en"])
        assert step(run, "proofread")["state"] == "skipped"
        assert step(run, "proofread")["message"] == "it needs Claude: Claude is turned off for kitcut (KITCUT_LLM=off)"
        subs = step(run, "subtitles")
        assert subs["state"] == "done", subs
        n = subs["result"]["cues"]
        assert n >= 2 and subs["summary"] == f"Turkish, English: {n} subtitles ({n} English not translated)"
        assert "English subtitles need Claude, which is not available" in subs["note"]
        assert set(subtitle_store.load("reel_t")["tracks"]) == {"tr", "en"}
        # nothing new: every step says why it has nothing to do
        run = run_pipeline("reel_t")
        assert [(s["name"], s["state"], s["message"]) for s in run.status()["reel_steps"]] == [
            ("proofread", "skipped", "it needs Claude: Claude is turned off for kitcut (KITCUT_LLM=off)"),
            ("autoclean", "skipped", "no new clips since the last clean-up"),
            ("subtitles", "skipped", "already up to date")]


# The stand-in Claude for a whole run: proofreading ("her kes" is one word,
# sure; "geldi" might end a sentence, unsure), no retakes, and an English text
# for every subtitle.
STUB_ANSWERS = r"""
import json, re

def answer(stdin, args):
    schema = args[args.index("--json-schema") + 1]
    words = [(int(m.group(1)), m.group(2)) for m in re.finditer(r"\[(\d+)\](\S+)", stdin)]
    if '"translations"' in schema:
        cues = re.finditer(r'^\[(\d+)\] \(max (\d+)\) (.*)$', stdin, re.M)
        return {"translations": [{"n": int(n), "text": ("EN " + t)[:int(most)]} for n, most, t in
                                 (m.groups() for m in cues)]}
    if '"corrections"' in schema:
        fixes = []
        for (i, a), (j, b) in zip(words, words[1:]):
            if (a, b) == ("her", "kes") and j == i + 1:
                fixes.append({"start": i, "end": j, "text": "herkes", "kind": "spacing",
                              "confidence": 0.95, "note": "stub"})
        fixes += [{"start": i, "end": i, "text": "geldi.", "kind": "punctuation", "confidence": 0.5,
                   "note": "stub"} for i, w in words if w == "geldi"]
        return {"corrections": fixes, "unclear": [], "glossary_candidates": []}
    return {"removals": []}
"""


@pytest.fixture
def claude(base, monkeypatch):
    """`base` with the stand-in Claude answering every request, and clips
    that say "merhaba her kes geldi"."""
    from tests import stub_claude

    stub_claude.clean_env(monkeypatch)
    monkeypatch.delenv("KITCUT_LLM", raising=False)
    script = base.tmp / "answers.py"
    script.write_text(STUB_ANSWERS, encoding="utf-8")
    monkeypatch.setenv("KITCUT_CLAUDE_BIN", str(stub_claude.install(base.tmp)))
    monkeypatch.setenv("KITCUT_STUB_MODE", "ok")
    monkeypatch.setenv("KITCUT_STUB_SCRIPT", str(script))
    monkeypatch.setenv("KITCUT_STUB_RECORD", str(base.tmp / "calls.jsonl"))
    monkeypatch.setattr(llm, "_status_cache", None)
    monkeypatch.setattr(llm, "_UNSUPPORTED", set())

    def speech(*a, **kw):
        out = base.asr(*a, **kw)
        out["segments"] = segments("merhaba her kes geldi")
        return out

    monkeypatch.setattr(main_mod, "transcribe", speech)
    return base


class TestWithClaude:
    def test_a_rerun_keeps_what_the_user_changed_by_hand(self, claude):
        base = claude
        ids = make_reel(base.tmp, 2)
        run = run_pipeline("reel_t", subtitle_languages=["tr", "en"])
        assert [(s["name"], s["state"]) for s in run.status()["reel_steps"]] == [
            ("proofread", "done"), ("autoclean", "done"), ("subtitles", "done")], run.status()["reel_steps"]
        assert step(run, "proofread")["summary"] == "2 corrected, 2 to check"
        n = step(run, "subtitles")["result"]["cues"]
        assert step(run, "subtitles")["summary"] == f"Turkish, English: {n} subtitles"

        def words(cid):
            return [w.text.strip() for w in storage.load_project(cid).segments[0].words]

        assert words(ids[0]) == words(ids[1]) == ["merhaba", "herkes", "geldi"]
        # by hand: one correction undone, one suggestion rejected, one English subtitle rewritten
        result = proofread.load_result("reel_t")
        joined = next(c for c in result["corrections"] if c["clip_id"] == ids[0] and c["status"] == "applied")
        assert proofread.revert_corrections("reel_t", [joined["id"]])["reverted"] == [joined["id"]]
        unsure = next(c for c in result["corrections"] if c["clip_id"] == ids[1] and c["status"] == "suggested")
        proofread.reject_corrections("reel_t", [unsure["id"]])
        first = subtitle_store.load("reel_t")["tracks"]["en"]["cues"][0]
        assert first["text"].startswith("EN ")
        subtitle_store.edit_cue("reel_t", "en", first["id"], "My own words.")

        calls = base.tmp / "calls.jsonl"
        before = len(calls.read_text().splitlines())
        new = make_reel(base.tmp, 1, start=5)
        run = run_pipeline("reel_t")
        assert all(s["state"] == "done" for s in run.status()["reel_steps"]), run.status()["reel_steps"]
        asked = [json.loads(x) for x in calls.read_text().splitlines()[before:]]
        proofreading = [c["stdin"] for c in asked if '"corrections"' in c["args"][c["args"].index("--json-schema") + 1]]
        assert len(proofreading) == 1 and "Clip 3 of 3" in proofreading[0] and "Clip 1 of 3" not in proofreading[0]
        assert words(ids[0]) == ["merhaba", "her", "kes", "geldi"]  # still undone
        assert words(new[0]) == ["merhaba", "herkes", "geldi"]
        status = {(c["clip_id"], c["text"]): c["status"] for c in proofread.load_result("reel_t")["corrections"]}
        assert status[(ids[0], "her kes")] == "suggested" and status[(ids[1], "geldi")] == "rejected"
        en = subtitle_store.load("reel_t")["tracks"]["en"]["cues"]
        assert en[0]["text"] == "My own words." and en[0]["origin"] == "edited"
        assert all(c["text"] for c in en)

    def test_claude_failing_fails_the_proofreading_only(self, claude, monkeypatch):
        make_reel(claude.tmp, 2)
        monkeypatch.setenv("KITCUT_STUB_MODE", "exit1")
        run = run_pipeline("reel_t")
        failed = step(run, "proofread")
        assert failed["state"] == "error"
        assert failed["error"].startswith("nothing was proofread: Claude did not answer (")
        assert step(run, "autoclean")["state"] == step(run, "subtitles")["state"] == "done"
        # nothing counts as read: once Claude answers, the next run reads every clip
        monkeypatch.setenv("KITCUT_STUB_MODE", "ok")
        run = run_pipeline("reel_t")
        assert step(run, "proofread")["summary"] == "2 corrected, 2 to check"


class TestOptions:
    def test_initial_prompt_language_and_model_reach_the_recogniser(self, env):
        make_reel(env.tmp, 2)
        run_pipeline("reel_t", language="tr", model_size="medium", initial_prompt="Kitcut, Ayşe")
        assert env.asr.prompts == ["Kitcut, Ayşe"] * 2
        assert env.asr.languages == ["tr", "tr"]
        assert env.asr.models == ["medium", "medium"]
        assert storage.load_reel("reel_t").language == "tr"  # remembered
        make_reel(env.tmp, 1, start=9)
        run = run_pipeline("reel_t")  # no language given → the reel's last one
        assert env.asr.languages[-1] == "tr" and run.options.language == "tr"
        assert run.options.model_size == transcribe_mod.DEFAULT_MODEL
        run_pipeline("reel_t", language="auto")
        assert storage.load_reel("reel_t").language is None

    def test_the_glossary_is_the_recognisers_prompt(self, env):
        glossary.save(glossary.Glossary(terms=[glossary.GlossaryTerm(term="Zhiyun", aliases=["jiyun"]),
                                               glossary.GlossaryTerm(term="Sony")]))
        make_reel(env.tmp, 2)
        run = run_pipeline("reel_t")
        assert env.asr.prompts == ["Zhiyun, Sony."] * 2 and run.options.initial_prompt == "Zhiyun, Sony."
        make_reel(env.tmp, 1, start=5)
        run_pipeline("reel_t", initial_prompt="Kitcut")  # one given wins
        assert env.asr.prompts[-1] == "Kitcut"
        glossary.save(glossary.Glossary())  # nothing to say: no prompt
        make_reel(env.tmp, 1, start=6)
        run = run_pipeline("reel_t")
        assert env.asr.prompts[-1] is None and run.options.initial_prompt is None

    def test_default_model_by_backend(self, monkeypatch):
        monkeypatch.delenv("KITCUT_MODEL", raising=False)
        monkeypatch.setattr(transcribe_mod, "ASR_BACKEND", "mlx")
        monkeypatch.setattr(transcribe_mod.importlib.util, "find_spec", lambda name: None)
        assert transcribe_mod._default_model() == "small"
        monkeypatch.setattr(transcribe_mod.importlib.util, "find_spec", lambda name: object())
        assert transcribe_mod._default_model() == "large-v3-turbo"
        monkeypatch.setattr(transcribe_mod, "ASR_BACKEND", "faster-whisper")
        assert transcribe_mod._default_model() == "small"
        monkeypatch.setenv("KITCUT_MODEL", "medium")
        assert transcribe_mod._default_model() == "medium"

    def test_initial_prompt_is_passed_to_both_recognisers(self, monkeypatch, tmp_path):
        import app.align

        monkeypatch.setattr(app.align, "align_segments", lambda audio, segs, lang: (None, "skipped"))
        seen: dict[str, dict] = {}

        class FakeModel:
            def transcribe(self, path, **kw):
                seen["faster-whisper"] = kw
                return iter([]), SimpleNamespace(duration=1.0, language="tr")

        monkeypatch.setattr(transcribe_mod, "get_model", lambda size: FakeModel())
        monkeypatch.setattr(transcribe_mod, "ASR_BACKEND", "faster-whisper")
        transcribe_mod.transcribe(tmp_path / "a.wav", "small", "tr", initial_prompt="Ayşe")
        assert seen["faster-whisper"]["initial_prompt"] == "Ayşe"

        fake_mlx = SimpleNamespace(
            transcribe=lambda path, **kw: seen.setdefault("mlx", kw) and {"segments": [], "language": "tr"}
        )
        monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx)
        monkeypatch.setattr(transcribe_mod, "ASR_BACKEND", "mlx")
        transcribe_mod.transcribe(tmp_path / "a.wav", "large-v3-turbo", None, initial_prompt="Ayşe")
        assert seen["mlx"]["initial_prompt"] == "Ayşe"


class TestRecoveryAndStatus:
    def test_restart_resets_clips_left_mid_transcription(self, env):
        a, b, c = make_reel(env.tmp, 3)
        for cid, status, segs in ((a, ProjectStatus.extracting, []),
                                  (b, ProjectStatus.transcribing, segments()),
                                  (c, ProjectStatus.transcribed, segments())):
            p = storage.load_project(cid)
            p.status, p.segments, p.error = status, segs, None
            storage.save_project(p)
        junk = [storage.project_dir(a) / "audio.1a2b3c4d.part.wav",
                storage.project_dir(b) / "proxy.building.mp4",
                storage.project_dir(b) / ".project.json.1.2.tmp"]
        for j in junk:
            j.write_bytes(b"half")

        assert sorted(pipeline.recover_interrupted()) == sorted([a, b])
        assert storage.load_project(a).status == ProjectStatus.created
        assert storage.load_project(b).status == ProjectStatus.transcribed  # keeps its earlier transcript
        assert storage.load_project(c).status == ProjectStatus.transcribed
        assert not any(j.exists() for j in junk)
        # and the pipeline then treats them normally
        run = run_pipeline("reel_t")
        assert run.clips[a].stage == "done"

    def test_idle_status_reads_saved_state(self, env):
        ids = make_reel(env.tmp, 2)
        run_pipeline("reel_t")
        pipeline._runs.clear()  # as after a server restart
        st = pipeline.status("reel_t")
        assert st["state"] == "idle" and st["job_id"] is None
        assert [c["stage"] for c in st["clips"]] == ["done", "done"]
        assert [c["id"] for c in st["clips"]] == ids


class TestProxies:
    def test_proxies_build_several_at_once_but_bounded(self, tmp_path, monkeypatch):
        isolate_storage(monkeypatch, tmp_path)
        fake_media(monkeypatch)
        built = Tracker()

        def build(src, dst, height=720, bitrate="4M"):
            t0 = built.enter(dst.parent.name)
            time.sleep(0.15)
            dst.write_bytes(b"mp4")
            built.leave(dst.parent.name, t0)
            return dst

        monkeypatch.setattr(ffmpeg_utils, "build_proxy", build)
        ids = make_reel(tmp_path, 5)

        async def go():
            monkeypatch.setattr(main_mod, "_proxy_sem", asyncio.Semaphore(2))
            for cid in ids:
                main_mod._enqueue_proxy(cid)
                main_mod._enqueue_proxy(cid)  # de-duplicated
            while main_mod._proxy_inflight:
                await asyncio.sleep(0.02)

        asyncio.run(go())
        assert built.max_active == 2
        assert sorted(built.calls) == sorted(ids)
        assert all(storage.proxy_path(cid).exists() for cid in ids)

    def test_proxy_concurrency_and_encoder_choice(self, monkeypatch):
        monkeypatch.setenv("KITCUT_PROXY_JOBS", "4")
        assert ffmpeg_utils.proxy_concurrency() == 4
        monkeypatch.delenv("KITCUT_PROXY_JOBS")
        monkeypatch.setattr(ffmpeg_utils.sys, "platform", "linux")
        monkeypatch.setattr(ffmpeg_utils.os, "cpu_count", lambda: 4)
        assert ffmpeg_utils.proxy_concurrency() == 1  # x264 already uses every core
        assert ffmpeg_utils._proxy_video_args("4M")[-2:] == ["-threads", "4"]
        monkeypatch.setattr(ffmpeg_utils.os, "cpu_count", lambda: 16)
        assert ffmpeg_utils.proxy_concurrency() == 2
        assert ffmpeg_utils._proxy_video_args("4M")[-2:] == ["-threads", "8"]
        monkeypatch.setattr(ffmpeg_utils.os, "cpu_count", lambda: 64)
        assert ffmpeg_utils.proxy_concurrency() == 3
        args = ffmpeg_utils._proxy_video_args("4M")
        assert args[:2] == ["-c:v", "libx264"] and "-threads" in args
        monkeypatch.setattr(ffmpeg_utils.sys, "platform", "darwin")
        monkeypatch.setattr(ffmpeg_utils, "available_encoders", lambda: frozenset({"h264_videotoolbox"}))
        assert ffmpeg_utils.proxy_uses_hardware()
        assert ffmpeg_utils._proxy_video_args("4M") == ["-c:v", "h264_videotoolbox", "-b:v", "4M"]
        assert ffmpeg_utils.proxy_concurrency() == 2
        monkeypatch.setattr(ffmpeg_utils, "available_encoders", lambda: frozenset({"libx264"}))
        assert not ffmpeg_utils.proxy_uses_hardware()

    def test_encoder_list_parsing(self):
        ffmpeg_utils.available_encoders.cache_clear()
        names = ffmpeg_utils.available_encoders()
        assert "aac" in names and "pcm_s16le" in names  # any ffmpeg build has these


class TestHTTP:
    def test_start_status_websocket_and_reconnect(self, env):
        ids = make_reel(env.tmp, 3)
        env.asr.gates[ids[1]] = gate = threading.Event()
        env.asr.started[ids[1]] = threading.Event()
        with TestClient(main_mod.app) as client:
            r = client.post("/api/reels/reel_t/process", json={"autoclean": True})
            assert r.status_code == 200
            first = r.json()
            assert first["state"] == "running" and first["already_running"] is False
            # the answer already lists every clip, in reel order
            assert [c["id"] for c in first["clips"]] == ids
            job_id = first["job_id"]
            again = client.post("/api/reels/reel_t/process", json={}).json()
            assert again["already_running"] is True and again["job_id"] == job_id
            # subtitle languages chosen while it runs are the reel's all the same (its subtitles
            # step has not started yet), a list that is not accepted is still refused
            assert subtitle_store.load("reel_t")["settings"]["languages"] is None
            r = client.post("/api/reels/reel_t/process", json={"subtitle_languages": ["tr", "xx"]})
            assert r.status_code == 400
            again = client.post("/api/reels/reel_t/process", json={"subtitle_languages": ["tr", "en"]}).json()
            assert again["already_running"] is True and again["job_id"] == job_id
            assert subtitle_store.load("reel_t")["settings"]["languages"] == ["tr", "en"]

            assert env.asr.started[ids[1]].wait(10)
            # a tab subscribes, then goes away
            with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
                snap = ws.receive_json()
                assert snap["kind"] == "process" and snap["detail"]["clips"][1]["stage"] == "transcribing"
            # another tab (or the same one, reopened) picks the run up again
            st = client.get("/api/reels/reel_t/process").json()
            assert st["job_id"] == job_id and st["counts"]["done"] == 1
            with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
                assert ws.receive_json()["detail"]["state"] == "running"
                gate.set()
                events = []
                while True:
                    ev = ws.receive_json()
                    events.append(ev)
                    if ev["state"] in ("done", "error"):
                        break
            final = events[-1]["detail"]
            assert final["state"] == "done"
            assert [c["stage"] for c in final["clips"]] == ["done"] * 3
            assert [(s["name"], s["state"]) for s in final["reel_steps"]] == [
                ("proofread", "done"), ("autoclean", "done"), ("subtitles", "done")]
            assert client.get("/api/reels/reel_t/process").json()["progress"] == 1.0

    def test_cancel_endpoint_and_unknown_reel(self, env):
        ids = make_reel(env.tmp, 2)
        env.asr.gates[ids[0]] = gate = threading.Event()
        env.asr.started[ids[0]] = threading.Event()
        with TestClient(main_mod.app) as client:
            assert client.get("/api/reels/nope/process").status_code == 404
            assert client.post("/api/reels/nope/process").status_code == 404
            assert client.get("/api/reels/reel_t/process").json()["state"] == "idle"
            client.post("/api/reels/reel_t/process")
            assert env.asr.started[ids[0]].wait(10)
            r = client.post("/api/reels/reel_t/process/cancel").json()
            assert r["cancel_requested"] is True
            gate.set()
            for _ in range(200):
                st = client.get("/api/reels/reel_t/process").json()
                if st["state"] != "running":
                    break
                time.sleep(0.02)
            assert st["state"] == "cancelled"
            assert [c["stage"] for c in st["clips"]] == ["done", "queued"]

    def test_transcribe_all_and_the_clip_button_share_one_recogniser(self, env):
        ids = make_reel(env.tmp, 2)
        other = make_reel(env.tmp, 1, reel_id="reel_o")[0]
        env.asr.seconds = 0.2
        with TestClient(main_mod.app) as client:
            client.post("/api/reels/reel_t/process")
            job = client.post(f"/api/projects/{other}/transcribe", json={"model_size": "small"}).json()
            for _ in range(300):
                st = client.get("/api/reels/reel_t/process").json()
                j = client.get(f"/api/jobs/{job['job_id']}").json()
                if st["state"] != "running" and j["state"] in ("done", "error"):
                    break
                time.sleep(0.02)
        assert j["state"] == "done"
        assert env.asr.tracker.max_active == 1
        assert sorted(env.asr.tracker.calls) == sorted(ids + [other])
