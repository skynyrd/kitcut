"""The reel processing pipeline (app/pipeline.py): stage machine, ordering and
concurrency limits, cancel, failure isolation, clips added/removed mid-run,
restart recovery, the reel-wide steps, and the HTTP/WebSocket surface.

Speech recognition, ffmpeg and VAD are fakes (tests/fakes.py); Claude is
off (KITCUT_LLM=off), so the clean-up never reaches the `claude` CLI."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import autoclean, ffmpeg_utils, pipeline, storage
from app import main as main_mod
from app import transcribe as transcribe_mod
from app.models import Project, ProjectStatus, Reel
from tests.fakes import FakeASR, Tracker, fake_media, isolate_storage, segments, write_wav


@pytest.fixture
def base(tmp_path, monkeypatch):
    """Fake media and recogniser; the real clean-up (Claude off)."""
    isolate_storage(monkeypatch, tmp_path)
    audio = fake_media(monkeypatch)
    asr = FakeASR()
    monkeypatch.setattr(main_mod, "transcribe", asr)
    proxies: list[str] = []
    monkeypatch.setattr(main_mod, "_enqueue_proxy", lambda cid: proxies.append(cid))
    monkeypatch.setattr(pipeline, "_runs", {})
    return SimpleNamespace(tmp=tmp_path, audio=audio, asr=asr, proxies=proxies, cleanups=[])


@pytest.fixture
def env(base, monkeypatch):
    """`base` with the clean-up replaced by a recorder."""
    cleanups = base.cleanups

    def fake_make_work(reel_id, use_llm=True, auto_apply=False, min_confidence=0.7):
        def work(progress, is_cancelled):
            reel = storage.load_reel(reel_id)
            cleanups.append({
                "reel_id": reel_id,
                "use_llm": use_llm,
                "auto_apply": auto_apply,
                "statuses": [storage.load_project(c).status.value for c in reel.clip_ids],
                "cut": [storage.load_project(c).auto_history is not None for c in reel.clip_ids],
            })
            progress(0.5, "thinking")
            return {"suggestions": 0, "engine": "lexicon", "warnings": []}

        return work

    monkeypatch.setattr(pipeline.autoclean, "make_work", fake_make_work)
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
        assert env.cleanups == []  # no reel-wide steps after a cancel
        assert run.steps[0].state == "cancelled"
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
        step = run.status()["reel_steps"][0]
        assert step["name"] == "autoclean" and step["state"] == "done"
        # registered as the reel's clean-up job (GET /autoclean shows it)
        assert main_mod._autoclean_jobs["reel_t"]

    def test_cleanup_skipped_when_turned_off(self, env):
        make_reel(env.tmp, 2)
        run = run_pipeline("reel_t", autoclean=False)
        assert env.cleanups == []
        assert run.steps[0].state == "skipped" and run.steps[0].message == "turned off"
        assert run.progress() == 1.0

    def test_cleanup_not_rerun_when_nothing_new(self, env):
        make_reel(env.tmp, 2)
        run_pipeline("reel_t")
        autoclean.save_result("reel_t", {"suggestions": []})  # a clean-up exists
        run = run_pipeline("reel_t")
        assert len(env.cleanups) == 1
        assert run.steps[0].message == "no new clips since the last clean-up"

    def test_real_cleanup_without_claude_reports_it_plainly(self, base, monkeypatch):
        def with_filler(*a, **kw):
            out = base.asr(*a, **kw)
            out["segments"] = segments("bugün ııı yeni bir kamera")
            return out

        monkeypatch.setattr(main_mod, "transcribe", with_filler)
        make_reel(base.tmp, 2)
        run = run_pipeline("reel_t")  # Claude wanted, but KITCUT_LLM=off
        step = run.status()["reel_steps"][0]
        assert step["state"] == "done"
        assert step["summary"] == "2 removed, 0 to check"  # the "ııı" of each clip
        assert step["note"].startswith("Claude was not used, so only the built-in list")
        assert "Reason: Claude is turned off" in step["note"]
        assert "built-in list" in step["note"]
        result = autoclean.load_result("reel_t")
        assert result["counts"]["applied"] == 2 and result["engine"] == "lexicon"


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
            assert final["reel_steps"][0]["state"] == "done"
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
