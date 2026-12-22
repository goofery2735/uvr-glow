"""The warm worker's command queue and the model pool's bookkeeping."""

import queue
from types import SimpleNamespace

import engine
import worker


def _inbox(*items):
    box = queue.Queue()
    for item in items:
        box.put(item)
    return box


def test_idle_worker_reports_idle():
    assert worker._next_command(_inbox(), 0.01) == "idle"


def test_a_job_jumps_ahead_of_pending_warm_ups_and_later_ones_wait():
    box = _inbox({"cmd": "warm", "n": 1}, {"cmd": "job", "n": 2}, {"cmd": "warm", "n": 3})
    assert worker._next_command(box, 0.01) == {"cmd": "job", "n": 2}
    assert worker._next_command(box, 0.01) == {"cmd": "warm", "n": 3}


def test_only_the_newest_warm_up_runs():
    box = _inbox({"cmd": "warm", "n": 1}, {"cmd": "warm", "n": 2})
    assert worker._next_command(box, 0.01) == {"cmd": "warm", "n": 2}


def test_app_gone_still_runs_a_job_already_sent_then_stops():
    box = _inbox({"cmd": "job", "n": 1}, None)
    assert worker._next_command(box, 0.01) == {"cmd": "job", "n": 1}
    assert worker._next_command(_inbox({"cmd": "warm"}, None), 0.01) is None


def _separator(**overrides):
    base = dict(
        output_format="FLAC", output_bitrate=None, normalization_threshold=1.0,
        amplification_threshold=0.0, output_single_stem=None, invert_using_spec=False,
        sample_rate=44100, use_soundfile=True, use_autocast=True, use_native_fp16=False,
        use_torch_compile=True, _uvr_glow_gpu_first=True, torch_device="cuda",
        arch_specific_params={"MDXC": {"overlap": 10}},
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_pool_key_changes_with_anything_baked_into_the_model():
    plain = engine._pool_key(_separator(), "m.ckpt")
    assert plain == engine._pool_key(_separator(), "m.ckpt")
    assert plain != engine._pool_key(_separator(), "other.ckpt")
    assert plain != engine._pool_key(_separator(arch_specific_params={"MDXC": {"overlap": 8}}), "m.ckpt")
    assert plain != engine._pool_key(_separator(use_autocast=False), "m.ckpt")
    assert plain != engine._pool_key(_separator(output_single_stem="Vocals"), "m.ckpt")


def test_pool_off_never_restores(monkeypatch):
    monkeypatch.setattr(engine, "_POOL_ON", False)
    assert engine._restore_parked(_separator(), "m.ckpt") is False


def test_scratch_detection_only_covers_registered_folders(tmp_path, monkeypatch):
    work = (tmp_path / "work").resolve()
    work.mkdir()
    monkeypatch.setattr(engine, "_SCRATCH_DIRS", {work})
    assert engine._is_scratch(work / "tta_offset" / "x.flac")
    assert not engine._is_scratch(tmp_path / "out" / "x.flac")
