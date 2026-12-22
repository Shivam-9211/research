"""CPU-only unit tests for src/kalman_filter.py."""

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from src.kalman_filter import (
    KalmanConfig,
    KalmanPrediction,
    PersonKalmanFilter,
    box_to_cxcywh,
    cxcywh_to_box,
)


def test_kalman_module_has_no_legacy_or_detector_imports() -> None:
    source = Path("src/kalman_filter.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = {"src.features", "src.detector", "sam2", "ultralytics", "torch"}
    for mod in imported:
        assert not any(mod == f or mod.startswith(f + ".") for f in forbidden), f"Forbidden import: {mod}"


def test_kalman_config_from_dict_and_validation() -> None:
    default_cfg = KalmanConfig.from_dict(None)
    assert default_cfg.mahalanobis_gate == pytest.approx(13.28)
    assert default_cfg.dt_default == pytest.approx(1.0)

    custom = KalmanConfig.from_dict(
        {
            "pos_process_std": 3.5,
            "mahalanobis_gate": 9.49,
            "vel_process_std": None,
            "time_unit": None,
            "unknown_extra_key": 999,
        }
    )
    assert custom.pos_process_std == pytest.approx(3.5)
    assert custom.mahalanobis_gate == pytest.approx(9.49)
    assert custom.vel_process_std == pytest.approx(default_cfg.vel_process_std)
    assert custom.time_unit == default_cfg.time_unit

    with pytest.raises(ValueError):
        KalmanConfig(pos_meas_std=0.0)
    with pytest.raises(ValueError):
        KalmanConfig(cov_min_eig=10.0, cov_max_diag=5.0)
    with pytest.raises(ValueError):
        KalmanConfig(time_unit="minutes")


def test_box_cxcywh_roundtrip_and_clipping() -> None:
    box = (10, 20, 50, 100)
    z = box_to_cxcywh(box)
    assert z.dtype == np.float64
    np.testing.assert_allclose(z, [30.0, 60.0, 40.0, 80.0])
    assert cxcywh_to_box(z) == box

    clipped = cxcywh_to_box(np.array([-5.0, 98.0, 20.0, 20.0]), frame_shape=(100, 80))
    assert clipped == (0, 88, 5, 100)

    with pytest.raises(ValueError):
        box_to_cxcywh((10, 10, 10, 20))
    with pytest.raises(ValueError):
        box_to_cxcywh((0, 0, float("nan"), 10))


def test_matrices_spd_and_scaling() -> None:
    kf = PersonKalmanFilter((100, 100, 140, 220))
    F1 = kf.F(1.0)
    F2 = kf.F(2.0)
    assert F1.shape == (8, 8)
    assert F2[0, 4] == pytest.approx(2.0)
    assert F2[3, 7] == pytest.approx(2.0)
    assert kf.H.shape == (4, 8)
    np.testing.assert_allclose(kf.H[:, :4], np.eye(4))
    np.testing.assert_allclose(kf.H[:, 4:], np.zeros((4, 4)))

    Q = kf.Q(1.5)
    assert Q.shape == (8, 8)
    np.testing.assert_allclose(Q, Q.T)
    assert np.all(np.linalg.eigvalsh(Q) > 0.0)

    R1 = kf.R(1.0)
    R4 = kf.R(4.0)
    assert R1.shape == (4, 4)
    np.testing.assert_allclose(R4, 4.0 * R1)
    assert np.all(np.linalg.eigvalsh(R1) > 0.0)

    with pytest.raises(ValueError):
        kf.F(0.0)
    with pytest.raises(ValueError):
        kf.Q(-1.0)
    with pytest.raises(ValueError):
        kf.R(0.0)


def test_constant_velocity_tracking_converges() -> None:
    vx_true, vy_true = 6.0, -3.0
    vw_true, vh_true = 0.5, 1.0
    cx0, cy0, w0, h0 = 100.0, 200.0, 40.0, 100.0

    def gt_box(t: int) -> tuple[float, float, float, float]:
        cx = cx0 + vx_true * t
        cy = cy0 + vy_true * t
        w = w0 + vw_true * t
        h = h0 + vh_true * t
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    kf = PersonKalmanFilter(gt_box(0), initial_frame=0)
    for t in range(1, 20):
        pred = kf.predict(t, dt=1.0)
        assert isinstance(pred, KalmanPrediction)
        post = kf.update(t, gt_box(t))

    assert post[4] == pytest.approx(vx_true, abs=0.3)
    assert post[5] == pytest.approx(vy_true, abs=0.3)
    assert post[6] == pytest.approx(vw_true, abs=0.2)
    assert post[7] == pytest.approx(vh_true, abs=0.2)
    next_pred = kf.predict(20, dt=1.0)
    expected_cx = cx0 + vx_true * 20
    expected_cy = cy0 + vy_true * 20
    assert next_pred.center[0] == pytest.approx(expected_cx, abs=0.5)
    assert next_pred.center[1] == pytest.approx(expected_cy, abs=0.5)


def test_predict_update_timestep_discipline() -> None:
    kf = PersonKalmanFilter((10, 10, 30, 50), initial_frame=5)

    # Cannot update before predict
    with pytest.raises(ValueError):
        kf.update(5, (10, 10, 30, 50))
    with pytest.raises(ValueError):
        kf.update(6, (10, 10, 30, 50))

    # Cannot predict backward or duplicate
    with pytest.raises(ValueError):
        kf.predict(5)
    with pytest.raises(ValueError):
        kf.predict(4)

    kf.predict(6)
    with pytest.raises(ValueError):
        kf.predict(6)

    kf.update(6, (12, 10, 32, 50))
    with pytest.raises(ValueError):
        kf.update(6, (12, 10, 32, 50))
    with pytest.raises(ValueError):
        kf.predict_only(6)


def test_predict_only_grows_covariance_monotonically() -> None:
    kf = PersonKalmanFilter((50, 50, 90, 150), initial_frame=0)
    kf.predict(1)
    kf.update(1, (54, 50, 94, 150))

    prev_diag = np.diag(kf.covariance).copy()
    prev_ux, prev_uy = kf.current_prediction().uncertainty_xy

    # Test both predict()+predict_only() at same frame and direct predict_only()
    for t in range(2, 12):
        if t % 2 == 0:
            kf.predict(t, dt=1.0)
            pred = kf.predict_only(t, dt=1.0)
        else:
            pred = kf.predict_only(t, dt=1.0)
        curr_diag = np.diag(pred.covariance)
        assert np.all(curr_diag[:4] > prev_diag[:4])
        assert pred.uncertainty_xy[0] > prev_ux
        assert pred.uncertainty_xy[1] > prev_uy
        prev_diag = curr_diag
        prev_ux, prev_uy = pred.uncertainty_xy


def test_covariance_remains_symmetric_psd_and_bounded() -> None:
    cfg = KalmanConfig(cov_min_eig=1e-5, cov_max_diag=1e5, min_box_size=4.0)
    kf = PersonKalmanFilter((10, 10, 20, 30), config=cfg, initial_frame=0)

    for t in range(1, 120):
        pred = kf.predict(t, dt=1.0)
        assert pred.state[2] >= cfg.min_box_size
        assert pred.state[3] >= cfg.min_box_size
        if t % 3 == 0:
            # Tiny/noisy observations
            kf.update(t, (10 + t * 0.5, 10, 11 + t * 0.5, 11), noise_scale=0.01)
        else:
            kf.predict_only(t, dt=1.0)

        P = kf.covariance
        assert np.all(np.isfinite(P))
        np.testing.assert_allclose(P, P.T, atol=1e-10)
        eigs = np.linalg.eigvalsh(P)
        assert eigs[0] >= cfg.cov_min_eig - 1e-12
        assert eigs[-1] <= cfg.cov_max_diag + 1e-9


def test_mahalanobis_gating_and_partial_noise_scaling() -> None:
    kf = PersonKalmanFilter((100, 100, 140, 180), initial_frame=0)
    kf.predict(1, dt=1.0)

    score_exact, d2_exact, feasible_exact = kf.motion_score((100, 100, 140, 180))
    assert d2_exact == pytest.approx(0.0)
    assert score_exact == pytest.approx(1.0)
    assert feasible_exact is True

    far_box = (300, 300, 340, 380)
    score_far, d2_far, feasible_far = kf.motion_score(far_box)
    assert d2_far > kf.config.mahalanobis_gate
    assert score_far < 1e-6
    assert feasible_far is False

    # Higher gate_scale relaxes feasibility
    _, _, feasible_relaxed = kf.motion_score((130, 100, 170, 180), gate_scale=10.0)
    assert feasible_relaxed is True

    # Inflated noise_scale reduces d2 and pulls state less toward noisy measurement
    noisy_box = (120, 100, 160, 180)
    d2_normal = kf.mahalanobis_distance_sq(noisy_box, noise_scale=1.0)
    d2_partial = kf.mahalanobis_distance_sq(noisy_box, noise_scale=4.0)
    assert d2_partial < d2_normal

    kf_clean = PersonKalmanFilter((100, 100, 140, 180), initial_frame=0)
    kf_clean.predict(1)
    post_clean = kf_clean.update(1, noisy_box, noise_scale=1.0)

    kf_partial = PersonKalmanFilter((100, 100, 140, 180), initial_frame=0)
    kf_partial.predict(1)
    post_partial = kf_partial.update(1, noisy_box, noise_scale=4.0)

    assert abs(post_partial[0] - 120.0) < abs(post_clean[0] - 120.0)


def test_reset_state_for_stage2_recovery() -> None:
    kf = PersonKalmanFilter((10, 10, 50, 90), initial_frame=0)
    for t in range(1, 5):
        kf.predict(t)
        kf.update(t, (10 + 5 * t, 10, 50 + 5 * t, 90))
    assert kf.state[4] > 1.0

    kf.reset_state(25, (300, 200, 350, 300))
    assert kf.last_predict_frame == 25
    assert kf.last_update_frame == 25
    np.testing.assert_allclose(kf.state[:4], [325.0, 250.0, 50.0, 100.0])
    np.testing.assert_allclose(kf.state[4:], [0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        np.diag(kf.covariance)[:4],
        [
            kf.config.init_pos_std ** 2,
            kf.config.init_pos_std ** 2,
            kf.config.init_size_std ** 2,
            kf.config.init_size_std ** 2,
        ],
    )

    pred = kf.predict(26)
    assert pred.center == pytest.approx((325.0, 250.0))
    kf.update(26, (328, 252, 378, 352))
    assert math.isfinite(float(kf.state[4]))
