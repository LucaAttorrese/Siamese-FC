"""SiamMask tracker backend of the ids_siamfc source (proposal P7, step 1).

Configuration and settings tests always run. Network tests use a randomly initialised
SiamMask on the CPU (no weights needed); the tests with the published weights are skipped
when ``pretrained/siammask/SiamMask_VOT.pth`` is not available (it is not version-controlled).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from suncubes import camera as cam
from suncubes import settings
from suncubes.siamfc_source import IdsSiamFCCorrectionSourceAdapter, SiamFCSourceConfig


@pytest.fixture
def cuasp(cuasp_module):
    return cuasp_module

REPO = Path(__file__).resolve().parents[2]
SIAMMASK_WEIGHTS = REPO / "pretrained" / "siammask" / "SiamMask_VOT.pth"
DETECTOR = {"weights_path": "det.pt"}


# ============================================================================ configuration


def test_backend_defaults_to_siamfc():
    cfg = SiamFCSourceConfig.from_dicts({"weights_path": "w.pth", "target_range_m": 21.0}, DETECTOR)
    cfg.validate()
    assert cfg.backend == "siamfc"
    assert cfg.siammask_fp16 is True and cfg.siammask_params == {}


def test_siammask_backend_settings_are_read_and_validated():
    cfg = SiamFCSourceConfig.from_dicts(
        {"backend": "SiamMask", "siammask_weights_path": "m.pth", "siammask_weights_sha256": "a" * 64,
         "siammask_fp16": 0, "siammask_params": {"window_influence": 0.3}, "target_range_m": 21.0},
        DETECTOR)
    cfg.validate()  # the SiamFC weights are not needed with the SiamMask backend
    assert (cfg.backend, cfg.siammask_weights_path, cfg.siammask_fp16) == ("siammask", "m.pth", False)
    assert cfg.siammask_params == {"window_influence": 0.3}
    assert SiamFCSourceConfig.from_dicts({"siammask_params": "paper", "weights_path": "w", "target_range_m": 21.0},
                                         DETECTOR).siammask_params == {}


@pytest.mark.parametrize("siamfc, message", [
    ({"backend": "siamrpn", "weights_path": "w.pth"}, "backend"),
    ({"backend": "siammask"}, "siammask_weights_path"),
    ({"backend": "siammask", "siammask_weights_path": "m.pth", "siammask_weights_sha256": "abc"}, "siammask_weights_sha256"),
    ({"backend": "siamfc", "siammask_weights_path": "m.pth"}, "weights_path"),
])
def test_inconsistent_backend_configurations_are_refused(siamfc, message):
    cfg = SiamFCSourceConfig.from_dicts({"target_range_m": 21.0, **siamfc}, DETECTOR)
    with pytest.raises(ValueError, match=message):
        cfg.validate()


def test_siammask_params_must_be_paper_or_a_dict():
    with pytest.raises(ValueError, match="siammask_params"):
        SiamFCSourceConfig.from_dicts({"weights_path": "w", "target_range_m": 21.0, "siammask_params": "tuned"}, DETECTOR)


def test_runtime_settings_keep_siamfc_and_route_the_siammask_block(cuasp):
    assert settings.CV_SIAMFC_TRACKER_BACKEND == "siamfc"  # SiamMask only on explicit request (P7 step 2 pending)
    s, d = cuasp._siamfc_source_dicts()
    assert s["backend"] == "siamfc"
    assert Path(s["siammask_weights_path"]) == SIAMMASK_WEIGHTS.resolve()
    assert s["siammask_weights_sha256"] == settings.CV_SIAMMASK_WEIGHTS_SHA256
    assert s["siammask_fp16"] is True
    SiamFCSourceConfig.from_dicts(s, d).validate()


def test_runtime_settings_can_select_siammask(cuasp, monkeypatch):
    monkeypatch.setattr(settings, "CV_SIAMFC_TRACKER_BACKEND", "siammask")
    cfg = SiamFCSourceConfig.from_dicts(*cuasp._siamfc_source_dicts())
    cfg.validate()
    assert cfg.backend == "siammask"


@pytest.mark.parametrize("name, value", [
    ("CV_SIAMFC_TRACKER_BACKEND", "siamrpn"),
    ("CV_SIAMMASK_WEIGHTS_PATH", ""),
    ("CV_SIAMMASK_WEIGHTS_SHA256", "xyz"),
    ("CV_SIAMMASK_FP16", 2),
    ("CV_SIAMMASK_PARAMS", "tuned"),
])
def test_invalid_siammask_settings_are_rejected(monkeypatch, name, value):
    monkeypatch.setattr(settings, name, value)
    with pytest.raises(ValueError, match=name):
        settings.validate()


# ============================================================================ network (random weights)

torch = pytest.importorskip("torch")


def _random_net():
    from suncubes.siammask.net import SiamMaskNet  # noqa: PLC0415

    torch.manual_seed(0)
    net = SiamMaskNet()
    for m in net.modules():  # non-trivial batch-norm statistics, so that folding is really tested
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.2, 0.2)
            m.running_var.uniform_(0.5, 1.5)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.2, 0.2)
    return net.eval()


def test_folding_the_batch_norms_does_not_change_the_network_output():
    from suncubes.siammask.net import fold_bn  # noqa: PLC0415

    net = _random_net()
    z, x = torch.rand(1, 3, 127, 127) * 255, torch.rand(1, 3, 255, 255) * 255
    net.template(z)
    cls_a, loc_a = net.track(x)
    fold_bn(net)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in net.modules())
    net.template(z)
    cls_b, loc_b = net.track(x)
    assert torch.allclose(cls_a, cls_b, rtol=1e-3, atol=1e-3 * float(cls_a.abs().max()))
    assert torch.allclose(loc_a, loc_b, rtol=1e-3, atol=1e-3 * float(loc_a.abs().max()))


def test_tracker_runs_on_mono8_frames_with_the_session_interface():
    from suncubes.siammask.tracker import SiamMaskTracker  # noqa: PLC0415

    tracker = SiamMaskTracker(_random_net(), device="cpu", crop="torch", mask=None, fp16=False)
    frame = np.random.default_rng(0).integers(0, 255, (300, 400), dtype=np.uint8)
    tracker.init(frame, (200.0, 150.0), (60.0, 30.0))
    res = tracker.update(frame)
    assert all(np.isfinite(v) for v in (*res.center_xy, *res.size_wh, res.peak, res.apce))
    # peak is a foreground probability; a random network may saturate the softmax (APCE 0)
    assert 0.0 <= res.peak <= 1.0 and res.apce >= 0.0
    assert 0.0 <= res.center_xy[0] <= 400 and 0.0 <= res.center_xy[1] <= 300  # clamped to the frame, as the original


# ============================================================================ published weights

needs_weights = pytest.mark.skipif(not SIAMMASK_WEIGHTS.exists(), reason=f"SiamMask weights not found: {SIAMMASK_WEIGHTS}")


def _make_sequence(n_frames=30, size=(480, 640), seed=0):
    rng = np.random.default_rng(seed)
    background = rng.normal(110, 12, size).clip(0, 255)
    target = rng.integers(0, 255, (40, 56)).astype(np.float64)
    target[::8, :] = 30
    centres, frames = [], []
    for i in range(n_frames):
        cx, cy = 220.0 + 3.0 * i, 200.0 + 1.5 * i + 10.0 * np.sin(i / 6.0)
        img = background.copy()
        x0, y0 = int(round(cx - 28)), int(round(cy - 20))
        img[y0:y0 + 40, x0:x0 + 56] = target
        frames.append(img.astype(np.uint8))
        centres.append((x0 + 27.5, y0 + 19.5))
    return frames, centres


class _NoDetector:
    def detect(self, gray, roi_xywh=None):
        return []


class _NoProducer:
    def start(self):
        pass

    def stop(self):
        pass

    def latest(self):
        return None

    def stats(self):
        return {}


@needs_weights
def test_adapter_loads_the_siammask_backend_with_the_hash_check(cuasp, monkeypatch):
    monkeypatch.setattr(settings, "CV_SIAMFC_TRACKER_BACKEND", "siammask")
    monkeypatch.setattr(settings, "CV_SIAMFC_DEVICE", "cpu")  # FP16 is CUDA only: CPU must fall back to FP32
    s, d = cuasp._siamfc_source_dicts()
    a = IdsSiamFCCorrectionSourceAdapter({"siamfc": s, "detector": d}, cam.GatingConfig(), producer=_NoProducer(),
                                         detector=_NoDetector(), calibration={"camera_matrix": np.eye(3)})
    tracker = a._load_siammask_tracker()
    info = a.weights_info["siammask"]
    assert info["sha256"] == settings.CV_SIAMMASK_WEIGHTS_SHA256 and info["device"] == "cpu"
    assert info["parameters_loaded"] == 356
    assert type(tracker).__name__ == "SiamMaskTracker" and tracker.mask_mode is None and not tracker.fp16


@needs_weights
def test_adapter_refuses_siammask_weights_with_a_wrong_hash(cuasp, monkeypatch):
    monkeypatch.setattr(settings, "CV_SIAMFC_TRACKER_BACKEND", "siammask")
    monkeypatch.setattr(settings, "CV_SIAMMASK_WEIGHTS_SHA256", "0" * 64)
    s, d = cuasp._siamfc_source_dicts()
    a = IdsSiamFCCorrectionSourceAdapter({"siamfc": s, "detector": d}, cam.GatingConfig(), producer=_NoProducer(),
                                         detector=_NoDetector(), calibration={"camera_matrix": np.eye(3)})
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        a._load_siammask_tracker()


@needs_weights
def test_published_weights_track_a_translating_patch():
    from suncubes.siammask.net import fold_bn, load_siammask  # noqa: PLC0415
    from suncubes.siammask.tracker import SiamMaskParams, SiamMaskTracker  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, report = load_siammask(str(SIAMMASK_WEIGHTS), device)
    assert report["loaded"] == 356 and not [k for k in report["missing"] if not k.endswith("num_batches_tracked")]
    fold_bn(net)
    tracker = SiamMaskTracker(net, SiamMaskParams(), device=device, crop="torch", mask=None, fp16=device == "cuda")
    frames, centres = _make_sequence()
    tracker.init(frames[0], centres[0], (56.0, 40.0))
    errors, sizes = [], []
    for frame, (cx, cy) in zip(frames[1:], centres[1:]):
        res = tracker.update(frame)
        errors.append(np.hypot(res.center_xy[0] - cx, res.center_xy[1] - cy))
        sizes.append(res.size_wh)
    assert max(errors) < 4.0, errors  # stride-8 network: a few px, measured ~1-2
    assert all(40 < w < 75 and 25 < h < 55 for w, h in sizes), sizes


def test_unknown_siammask_params_are_refused_before_loading(cuasp, monkeypatch):
    """CV_SIAMMASK_PARAMS overrides must be SiamMaskParams field names: a misspelt one is an error."""
    monkeypatch.setattr(settings, "CV_SIAMFC_TRACKER_BACKEND", "siammask")
    monkeypatch.setattr(settings, "CV_SIAMMASK_PARAMS", {"window_influnce": 0.3})
    s, d = cuasp._siamfc_source_dicts()
    a = IdsSiamFCCorrectionSourceAdapter({"siamfc": s, "detector": d}, cam.GatingConfig(), producer=_NoProducer(),
                                         detector=_NoDetector(), calibration={"camera_matrix": np.eye(3)})
    with pytest.raises(ValueError, match="window_influnce"):
        a._load_siammask_tracker()
