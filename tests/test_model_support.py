"""Checkpoints that this build cannot actually load.

The HyperACE checkpoints carry a stock BS-RoFormer trunk plus a third-party
segmentation head. Every trunk key loads, the head's keys do not, and
audio_separator then reports the file as corrupt and tells you to re-download
it, which cannot help. These tests pin the pre-flight check that names the
architecture, the model list that flags it, the refusal that stops before a
40,000 character traceback, and the fact that deep clean never invites such a
model into its group.
"""
import inspect
import zipfile
from pathlib import Path

import pytest

import engine
import worker

MODELS = Path(__file__).resolve().parents[1] / "models"
REAL_HYPERACE = MODELS / "bs_roformer_inst_hyperacev2.ckpt"
REAL_PLAIN = MODELS / "inst_gaboxFlowersV10.ckpt"


class FakeSeparator:
    def __init__(self):
        self.output_dir = "."
        self.sample_rate = 22050
        self.torch_device = "cpu"
        self.effective_precision = "fp32"
        self.output_single_stem = None
        self.model_instance = None
        self.calls = []

    def load_model(self, model_filename=None, force_reload=False):
        self.calls.append(("load", model_filename))

    def separate(self, audio_file_path, custom_output_names=None):
        self.calls.append(("separate", audio_file_path))
        return []


def _fake_ckpt(path, key_prefix, torch=False):
    """Write a minimal torch-style .ckpt: a zip with a data.pkl of key names."""
    payload = b"\x80\x04" + b"".join(
        key_prefix.encode() + b".weight" for _ in range(3)
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", payload)
        if torch:
            archive.writestr("archive/data/0", b"\x00" * 16)
    return path


# --- the probe ---------------------------------------------------------------

def test_probe_names_the_hyperace_head(tmp_path):
    ckpt = _fake_ckpt(tmp_path / "m.ckpt", "mask_estimators.0.segm.hyperace.fuse_conv")
    verdict = engine.probe_checkpoint(ckpt)
    assert verdict["architecture"] == "hyperace"
    # the architecture ships with uvr-glow, so this checkpoint is runnable
    assert verdict["loadable"] is True
    assert verdict["reason"] is None


def test_hyperace_is_unrunnable_when_the_architecture_is_missing(tmp_path, monkeypatch):
    import hyperace_support

    monkeypatch.setattr(hyperace_support, "available", lambda: False)
    ckpt = _fake_ckpt(tmp_path / "m.ckpt", "mask_estimators.0.segm.hyperace.fuse_conv")
    verdict = engine.probe_checkpoint(ckpt)
    assert verdict["architecture"] == "hyperace"
    assert verdict["loadable"] is False
    assert "mask-estimator head" in verdict["reason"]


def test_an_unimplemented_head_is_still_refused(tmp_path):
    ckpt = _fake_ckpt(tmp_path / "m.ckpt", "mask_estimators.0.fno_blocks.0.conv")
    verdict = engine.probe_checkpoint(ckpt)
    assert verdict["architecture"] == "fno"
    assert verdict["loadable"] is False


def test_probe_passes_a_plain_roformer(tmp_path):
    ckpt = _fake_ckpt(tmp_path / "m.ckpt", "band_split.to_features.0.1")
    verdict = engine.probe_checkpoint(ckpt)
    assert verdict["architecture"] == "standard"
    assert verdict["loadable"] is True
    assert verdict["reason"] is None


def test_probe_ignores_a_non_zip(tmp_path):
    """Legacy pickles are not zips: the probe must not condemn them."""
    legacy = tmp_path / "legacy.ckpt"
    legacy.write_bytes(b"\x80\x04not a zip at all")
    verdict = engine.probe_checkpoint(legacy)
    assert verdict["loadable"] is True


def test_probe_of_a_missing_file_stays_quiet(tmp_path):
    assert engine.probe_checkpoint(tmp_path / "nope.ckpt")["loadable"] is True


def test_probe_result_is_cached_by_mtime(tmp_path):
    ckpt = _fake_ckpt(tmp_path / "m.ckpt", "band_split.x")
    first = engine.probe_checkpoint(ckpt)
    assert engine.probe_checkpoint(ckpt) is first


# --- against the real model folder -------------------------------------------

@pytest.mark.skipif(not REAL_HYPERACE.exists(), reason="hyperace checkpoint not present")
def test_the_real_hyperace_checkpoints_are_recognised_and_runnable():
    import hyperace_support

    if not hyperace_support.available():
        pytest.skip("architecture file not present")
    for name in ("bs_roformer_inst_hyperacev2.ckpt", "bs_roformer_voc_hyperacev2.ckpt"):
        verdict = engine.probe_checkpoint(MODELS / name)
        assert verdict["architecture"] == "hyperace", name
        assert verdict["loadable"] is True, name


@pytest.mark.skipif(not REAL_PLAIN.exists(), reason="gabox checkpoint not present")
def test_a_real_plain_checkpoint_is_not_flagged():
    assert engine.probe_checkpoint(REAL_PLAIN)["loadable"] is True


def test_list_models_carries_the_verdict_for_every_entry():
    for model in engine.list_models():
        assert "loadable" in model
        assert "unsupported_reason" in model
        if model["loadable"] is False:
            assert model["unsupported_reason"]


# --- the group never invites an unrunnable model ------------------------------

def test_instrumental_group_skips_unloadable_models():
    models = [
        {"file": "ok.ckpt", "friendly": "ok", "target": "instrument",
         "stems": ["instrument", "vocals"], "loadable": True},
        {"file": "bad.ckpt", "friendly": "bad", "target": "instrument",
         "stems": ["instrument", "vocals"], "loadable": False,
         "unsupported_reason": "needs the hyperace head"},
    ]
    group = engine.instrumental_group(models[0], models=models)
    assert [m["file"] for m in group] == ["ok.ckpt"]


def test_vocal_model_lookup_skips_unloadable_models():
    models = [
        {"file": "bad.ckpt", "friendly": "bad", "target": "vocals",
         "stems": ["vocals", "instrument"], "loadable": False,
         "unsupported_reason": "needs the hyperace head"},
        {"file": "ok.ckpt", "friendly": "ok", "target": "vocals",
         "stems": ["vocals", "instrument"], "loadable": True},
    ]
    assert engine.vocal_group(models=models)[0]["file"] == "ok.ckpt"


def test_deep_clean_refuses_a_group_that_is_only_unloadable_models(monkeypatch):
    models = [
        {"file": "bad.ckpt", "friendly": "bad", "target": "instrument",
         "stems": ["instrument", "vocals"], "loadable": False,
         "unsupported_reason": "needs the hyperace head"},
    ]
    monkeypatch.setattr(engine, "list_models", lambda: models)
    assert engine.instrumental_group(models[0], models=models) == []


# --- the refusal, before any model is touched --------------------------------

def test_run_separation_refuses_an_unsupported_model(monkeypatch, tmp_path):
    built = []
    monkeypatch.setattr(engine, "_make_separator", lambda *a, **k: built.append(1))
    monkeypatch.setattr(engine, "get_model", lambda f: {
        "file": "bad.ckpt", "friendly": "Bad Model", "target": "vocals",
        "stems": ["vocals", "instrument"], "loadable": False,
        "unsupported_reason": "needs the hyperace mask-estimator head, which the installed audio-separator does not implement",
    })
    job = {
        "model": "bad.ckpt",
        "input": __file__,
        "output_dir": str(tmp_path),
        "settings": dict(engine.DEFAULT_SETTINGS),
    }
    with pytest.raises(RuntimeError) as caught:
        engine.run_separation(job)

    message = str(caught.value)
    assert "hyperace" in message
    assert "re-downloading" in message
    # nothing was ever constructed, so no GPU work could have started
    assert built == []


# --- the misleading advice is replaced ---------------------------------------

CUDA_FAULT = (
    "CUDA error: an illegal memory access was encountered Search for "
    "`cudaErrorIllegalAddress' in https://docs.nvidia.com/cuda/cuda-runtime-api/"
    "group__CUDART__TYPES.html for more information. CUDA kernel errors might be "
    "asynchronously reported at some other API call, so the stacktrace below "
    "might be incorrect. For debugging consider passing CUDA_LAUNCH_BLOCKING=1"
)


def test_a_gpu_fault_is_recognised_through_its_wrapper():
    """The package re-raises the cleanup error and deep clean wraps it again, so
    the CUDA sentence can sit two layers down."""
    inner = RuntimeError(CUDA_FAULT)
    wrapped = RuntimeError("Deep clean failed")
    wrapped.__cause__ = inner
    assert engine.is_accelerator_fault(wrapped) is True
    assert engine.is_out_of_memory(wrapped) is False


def test_a_gpu_fault_is_recognised_from_a_note():
    # set directly rather than via add_note: that landed in Python 3.11 and the
    # app's interpreter is 3.10, where the package skips the note entirely
    noted = RuntimeError("separation failed")
    noted.__notes__ = [f"Cleanup step clear_gpu_cache failed: {CUDA_FAULT}"]
    assert engine.is_accelerator_fault(noted) is True


def test_running_out_of_memory_is_not_treated_as_unrecoverable():
    """Falling back to one model is the right answer for OOM, so it has to stay
    on the recoverable side of the line."""
    oom = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    assert engine.is_accelerator_fault(oom) is False
    assert engine.is_out_of_memory(oom) is True


def test_an_ordinary_failure_is_neither():
    plain = RuntimeError("no instrumental stem came back from any group member")
    assert engine.is_accelerator_fault(plain) is False
    assert engine.is_out_of_memory(plain) is False


def test_worker_error_rewrites_the_package_advice():
    raw = RuntimeError(
        'Error(s) in loading state_dict for BSRoformer: Unexpected key(s) in state_dict: '
        '"mask_estimators.0.segm.hyperace.fuse_conv.weight", "mask_estimators.0.segm.decoder.h_to_d5.weight". '
        'Please try deleting the model file and run audio-separator again to re-download it.'
    )
    message = worker.friendly_error(raw)
    assert "re-downloading it will not change that" in message
    assert "segm" in message or "mask_estimators" in message
    # the giant key dump is gone
    assert len(message) < 400


def test_worker_error_leaves_ordinary_errors_alone():
    message = worker.friendly_error(FileNotFoundError("no such input: song.flac"))
    assert message == "FileNotFoundError: no such input: song.flac"


def test_a_gpu_fault_does_not_send_you_to_re_download_the_model():
    """The package blames the model file for everything. For a GPU fault that
    advice is wrong and costs a multi-gigabyte download."""
    message = worker.friendly_error(RuntimeError(CUDA_FAULT))
    assert "CUDA error: an illegal memory access" in message
    # the three boilerplate sentences the runtime repeats are gone
    assert "cudaErrorIllegalAddress" not in message
    assert "CUDA kernel errors" not in message
    assert "CUDA_LAUNCH_BLOCKING" not in message
    # and it says what is actually true
    assert "not the model file" in message
    assert "Restart the app" in message
    assert len(message) < 400


def test_a_gpu_fault_survives_the_deep_clean_wrapper():
    inner = RuntimeError(CUDA_FAULT)
    wrapped = engine.AcceleratorFault("the GPU faulted during deep clean")
    wrapped.__cause__ = inner
    assert "not the model file" in worker.friendly_error(wrapped)


def test_running_out_of_memory_says_so_without_a_restart_demand():
    message = worker.friendly_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert "out of memory" in message
    assert "does not need re-downloading" in message
    assert "Restart the app" not in message


# --- a dead context is not retried -------------------------------------------

def test_a_gpu_fault_during_deep_clean_does_not_attempt_the_fallback(monkeypatch, tmp_path):
    """Retrying cannot work: the context is poisoned, so every call fails the
    same way. What must not happen is spending another model pass to find out."""
    loads = []

    class FaultySeparator:
        output_dir = "."
        sample_rate = 44100
        torch_device = "cpu"
        effective_precision = "fp32"
        output_single_stem = None
        model_instance = None

        def load_model(self, model_filename=None, force_reload=False):
            loads.append(model_filename)

        def separate(self, audio_file_path, custom_output_names=None):
            raise RuntimeError(f"Cleanup step clear_gpu_cache failed: {CUDA_FAULT}")

    monkeypatch.setattr(engine, "_make_separator", lambda *a, **k: FaultySeparator())
    monkeypatch.setattr(engine, "get_model", lambda f: {
        "file": "m.ckpt", "friendly": "M", "target": "instrument",
        "stems": ["instrument", "vocals"], "loadable": True, "architecture": "standard",
    })
    monkeypatch.setattr(engine, "instrumental_group", lambda *a, **k: [{
        "file": "m.ckpt", "friendly": "M", "target": "instrument",
        "stems": ["instrument", "vocals"], "loadable": True,
    }])

    song = tmp_path / "song.wav"
    song.write_bytes(b"\x00\x00")
    job = {
        "model": "m.ckpt",
        "input": str(song),
        "output_dir": str(tmp_path / "out"),
        "settings": dict(engine.DEFAULT_SETTINGS, deep_clean=True),
    }
    with pytest.raises(engine.AcceleratorFault):
        engine.run_separation(job)
    # one load attempt, not a second pass after the "fallback"
    assert loads == ["m.ckpt"]


def test_running_out_of_memory_during_deep_clean_still_falls_back(monkeypatch, tmp_path):
    """OOM is recoverable and a single model is the lighter plan, so the
    fallback is exactly the right response here."""
    attempts = []

    class ThirstySeparator:
        output_dir = "."
        sample_rate = 44100
        torch_device = "cpu"
        effective_precision = "fp32"
        output_single_stem = None
        model_instance = None

        def load_model(self, model_filename=None, force_reload=False):
            attempts.append(model_filename)

        def separate(self, audio_file_path, custom_output_names=None):
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")

    monkeypatch.setattr(engine, "_make_separator", lambda *a, **k: ThirstySeparator())
    monkeypatch.setattr(engine, "get_model", lambda f: {
        "file": "m.ckpt", "friendly": "M", "target": "instrument",
        "stems": ["instrument", "vocals"], "loadable": True, "architecture": "standard",
    })
    monkeypatch.setattr(engine, "instrumental_group", lambda *a, **k: [{
        "file": "m.ckpt", "friendly": "M", "target": "instrument",
        "stems": ["instrument", "vocals"], "loadable": True,
    }])

    song = tmp_path / "song.wav"
    song.write_bytes(b"\x00\x00")
    job = {
        "model": "m.ckpt",
        "input": str(song),
        "output_dir": str(tmp_path / "out"),
        "settings": dict(engine.DEFAULT_SETTINGS, deep_clean=True),
    }
    lines = []
    with pytest.raises(Exception):
        # the single pass also fails here, because the fake cannot write a stem
        engine.run_separation(job, log=lambda m, l="info": lines.append((l, m)))
    assert any("out of memory" in m.lower() for _, m in lines)
    assert not any("AcceleratorFault" in str(x) for x in lines)
    # deep clean's load, then the fallback's load
    assert len(attempts) >= 2


# --- the UI shows the state instead of letting you pick a landmine -----------

def test_installing_points_audio_separator_at_the_hyperace_class():
    # this is the one test that needs the real stack, so it belongs in the venv
    pytest.importorskip("torch")
    pytest.importorskip("audio_separator")

    import hyperace_support

    if not hyperace_support.available():
        pytest.skip("architecture file not present")
    assert hyperace_support.install() is True
    assert hyperace_support.install() is True  # idempotent

    import audio_separator.separator.uvr_lib_v5.roformer.bs_roformer as arch

    # _create_bs_roformer imports this name at call time, so the swap is what
    # the loader sees. It is a dispatcher rather than a class so that stock
    # checkpoints keep building the stock model.
    assert inspect.isfunction(arch.BSRoformer)


def test_the_choice_is_made_per_checkpoint(tmp_path):
    import hyperace_support

    hyper = _fake_ckpt(tmp_path / "hyper.ckpt", "mask_estimators.0.segm.hyperace.fuse_conv")
    plain = _fake_ckpt(tmp_path / "plain.ckpt", "band_split.to_features.0.1")
    assert hyperace_support.is_hyperace_checkpoint(hyper) is True
    assert hyperace_support.is_hyperace_checkpoint(plain) is False


def _run_with_arch(monkeypatch, tmp_path, architecture, install_result=True):
    """Drive run_separation with a fake separator and record install() calls."""
    import hyperace_support

    installed = []
    monkeypatch.setattr(
        hyperace_support, "install", lambda: installed.append(1) or install_result
    )
    monkeypatch.setattr(engine, "get_model", lambda f: {
        "file": "m.ckpt", "friendly": "M", "target": "instrument",
        "stems": ["instrument", "vocals"], "loadable": True,
        "architecture": architecture,
    })
    monkeypatch.setattr(engine, "_make_separator", lambda *a, **k: FakeSeparator())

    song = tmp_path / "song.wav"
    song.write_bytes(b"\x00\x00")
    job = {
        "model": "m.ckpt",
        "input": str(song),
        "output_dir": str(tmp_path / "out"),
        "settings": dict(engine.DEFAULT_SETTINGS),
    }
    return engine.run_separation(job), installed


def test_hyperace_is_installed_for_every_run(monkeypatch, tmp_path):
    """Not only when the chosen model needs it.

    A deep-clean group can hold a HyperACE checkpoint whichever model was
    picked. Gating the install on the primary model made those members load
    with the stock class and took the whole run down.
    """
    result, installed = _run_with_arch(monkeypatch, tmp_path, "standard")
    assert installed == [1]
    assert result["files"] == []


def test_a_stock_run_survives_a_missing_architecture(monkeypatch, tmp_path):
    """A stock model must not depend on HyperACE being available at all."""
    result, _ = _run_with_arch(monkeypatch, tmp_path, "standard", install_result=False)
    assert result["files"] == []


def test_a_hyperace_model_refuses_without_the_architecture(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError):
        _run_with_arch(monkeypatch, tmp_path, "hyperace", install_result=False)


def test_a_hyperace_checkpoint_installs_it_before_loading(monkeypatch, tmp_path):
    _, installed = _run_with_arch(monkeypatch, tmp_path, "hyperace")
    assert installed == [1]


def test_the_ui_marks_unsupported_models_and_only_mocks_on_request():
    ui = Path(__file__).resolve().parents[1] / "ui"
    js = (ui / "app.js").read_text(encoding="utf-8")
    css = (ui / "styles.css").read_text(encoding="utf-8")
    mock = (ui / "mock.js").read_text(encoding="utf-8")

    # the unsupported state still exists, for heads this build cannot construct
    assert 'm.loadable === false' in js
    assert "(unsupported)" in js
    assert "state.model.loadable === false" in js
    assert ".dd-item.unsupported" in css

    # but a browser preview must never invent a model, and the mock must never
    # load by itself: doing so showed a model list of files that do not exist
    # while the real bridge quietly served the requests underneath
    assert "example_fno" not in mock
    assert "wantsMock" in js
    assert "[?&#]mock" in js
