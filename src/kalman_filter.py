"""Independent per-person 8-state linear Kalman filter in pixel coordinates."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any, Mapping

import numpy as np

Box = tuple[int, int, int, int]
BoxLike = tuple[float, float, float, float]


@dataclass
class KalmanConfig:
    """Configuration for the 8-state constant-velocity bounding-box Kalman filter."""

    dt_default: float = 1.0
    time_unit: str = "frames"
    pos_process_std: float = 2.0
    size_process_std: float = 1.0
    vel_process_std: float = 1.5
    size_vel_process_std: float = 0.5
    pos_meas_std: float = 4.0
    size_meas_std: float = 4.0
    init_pos_std: float = 10.0
    init_size_std: float = 10.0
    init_vel_std: float = 25.0
    init_size_vel_std: float = 10.0
    partial_meas_noise_scale: float = 4.0
    mahalanobis_gate: float = 13.28
    min_box_size: float = 2.0
    cov_min_eig: float = 1e-6
    cov_max_diag: float = 1e8

    def __post_init__(self) -> None:
        positive_fields = (
            "dt_default",
            "pos_process_std",
            "size_process_std",
            "vel_process_std",
            "size_vel_process_std",
            "pos_meas_std",
            "size_meas_std",
            "init_pos_std",
            "init_size_std",
            "init_vel_std",
            "init_size_vel_std",
            "partial_meas_noise_scale",
            "mahalanobis_gate",
            "min_box_size",
            "cov_min_eig",
            "cov_max_diag",
        )
        for name in positive_fields:
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"KalmanConfig.{name} must be finite and > 0, got {val!r}")
            setattr(self, name, val)
        if self.cov_max_diag <= self.cov_min_eig:
            raise ValueError("KalmanConfig.cov_max_diag must exceed cov_min_eig")
        if self.time_unit not in ("frames", "seconds"):
            raise ValueError(
                f"KalmanConfig.time_unit must be 'frames' or 'seconds', got {self.time_unit!r}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> KalmanConfig:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise TypeError(f"KalmanConfig.from_dict expects a mapping or None, got {type(data)}")
        valid_names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in valid_names and value is not None:
                kwargs[key] = str(value) if key == "time_unit" else float(value)
        return cls(**kwargs)


@dataclass(frozen=True)
class KalmanPrediction:
    """Snapshot of predicted or current Kalman state and derived geometry."""

    state: np.ndarray
    covariance: np.ndarray
    box: Box
    center: tuple[float, float]
    uncertainty_xy: tuple[float, float]


def box_to_cxcywh(box: BoxLike) -> np.ndarray:
    """Convert pixel `(x1, y1, x2, y2)` box to `float64` `[cx, cy, w, h]`."""
    if len(box) != 4:
        raise ValueError(f"Expected 4-element box (x1, y1, x2, y2), got length {len(box)}")
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
        raise ValueError(f"Box coordinates must be finite, got {box!r}")
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"Box must have positive width and height, got {box!r}")
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_box(
    cxcywh: np.ndarray,
    frame_shape: tuple[int, int] | None = None,
) -> Box:
    """Convert `[cx, cy, w, h]` to integer `(x1, y1, x2, y2)` pixel box."""
    arr = np.asarray(cxcywh, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 4:
        raise ValueError(f"Expected 1D array with at least 4 elements, got shape {arr.shape}")
    cx, cy, w, h = (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(w) and math.isfinite(h)):
        raise ValueError(f"State geometry must be finite, got {(cx, cy, w, h)!r}")

    w = max(w, 1.0)
    h = max(h, 1.0)
    x1 = int(round(cx - 0.5 * w))
    y1 = int(round(cy - 0.5 * h))
    x2 = int(round(cx + 0.5 * w))
    y2 = int(round(cy + 0.5 * h))
    if x2 <= x1:
        x2 = x1 + 1
    if y2 <= y1:
        y2 = y1 + 1

    if frame_shape is not None:
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"frame_shape must be positive (H, W), got {frame_shape!r}")
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))

    return (x1, y1, x2, y2)


class PersonKalmanFilter:
    """Independent 8-state Kalman filter `[cx, cy, w, h, vx, vy, vw, vh]`."""

    def __init__(
        self,
        initial_box: BoxLike,
        config: KalmanConfig | None = None,
        initial_frame: int = 0,
    ) -> None:
        self.config = config if config is not None else KalmanConfig()
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 2] = 1.0
        self._H[3, 3] = 1.0

        self.state = np.zeros(8, dtype=np.float64)
        self.covariance = np.eye(8, dtype=np.float64)
        self.last_predict_frame: int = int(initial_frame)
        self.last_update_frame: int = int(initial_frame)
        self.reset_state(int(initial_frame), initial_box)

    @property
    def H(self) -> np.ndarray:
        """4x8 observation matrix `[I_4, 0_4]`."""
        return self._H.copy()

    def _initial_covariance(self) -> np.ndarray:
        c = self.config
        diag = np.array(
            [
                c.init_pos_std ** 2,
                c.init_pos_std ** 2,
                c.init_size_std ** 2,
                c.init_size_std ** 2,
                c.init_vel_std ** 2,
                c.init_vel_std ** 2,
                c.init_size_vel_std ** 2,
                c.init_size_vel_std ** 2,
            ],
            dtype=np.float64,
        )
        return np.diag(diag)

    def F(self, dt: float) -> np.ndarray:
        """8x8 constant-velocity state transition matrix."""
        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt!r}")
        mat = np.eye(8, dtype=np.float64)
        mat[0, 4] = dt_val
        mat[1, 5] = dt_val
        mat[2, 6] = dt_val
        mat[3, 7] = dt_val
        return mat

    def Q(self, dt: float) -> np.ndarray:
        """Explicit symmetric positive-definite 8x8 process noise covariance matrix."""
        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt must be finite and > 0, got {dt!r}")
        c = self.config
        diag = np.array(
            [
                (c.pos_process_std ** 2) * dt_val,
                (c.pos_process_std ** 2) * dt_val,
                (c.size_process_std ** 2) * dt_val,
                (c.size_process_std ** 2) * dt_val,
                (c.vel_process_std ** 2) * dt_val,
                (c.vel_process_std ** 2) * dt_val,
                (c.size_vel_process_std ** 2) * dt_val,
                (c.size_vel_process_std ** 2) * dt_val,
            ],
            dtype=np.float64,
        )
        return np.diag(diag)

    def R(self, noise_scale: float = 1.0) -> np.ndarray:
        """Explicit symmetric positive-definite 4x4 measurement noise covariance matrix."""
        scale = float(noise_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"noise_scale must be finite and > 0, got {noise_scale!r}")
        c = self.config
        diag = np.array(
            [
                (c.pos_meas_std ** 2) * scale,
                (c.pos_meas_std ** 2) * scale,
                (c.size_meas_std ** 2) * scale,
                (c.size_meas_std ** 2) * scale,
            ],
            dtype=np.float64,
        )
        return np.diag(diag)

    def _stabilize_covariance(self, P: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(P)):
            raise FloatingPointError("Kalman covariance became non-finite")
        sym = 0.5 * (P + P.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        min_eig = self.config.cov_min_eig
        max_eig = self.config.cov_max_diag
        if eigvals[0] < min_eig or eigvals[-1] > max_eig:
            clamped = np.clip(eigvals, min_eig, max_eig)
            sym = (eigvecs * clamped) @ eigvecs.T
            sym = 0.5 * (sym + sym.T)
        return sym

    def current_prediction(self, frame_shape: tuple[int, int] | None = None) -> KalmanPrediction:
        """Return immutable snapshot of the current filter state and covariance."""
        state_copy = self.state.copy()
        cov_copy = self.covariance.copy()
        box = cxcywh_to_box(state_copy[:4], frame_shape=frame_shape)
        center = (float(state_copy[0]), float(state_copy[1]))
        ux = float(math.sqrt(max(float(cov_copy[0, 0]), 0.0)))
        uy = float(math.sqrt(max(float(cov_copy[1, 1]), 0.0)))
        return KalmanPrediction(
            state=state_copy,
            covariance=cov_copy,
            box=box,
            center=center,
            uncertainty_xy=(ux, uy),
        )

    def predict(self, frame_idx: int, dt: float = 1.0) -> KalmanPrediction:
        """Advance state and covariance by `dt` to `frame_idx` (strictly monotonic)."""
        step_frame = int(frame_idx)
        if step_frame <= self.last_predict_frame:
            raise ValueError(
                f"predict requires strictly advancing frame_idx > {self.last_predict_frame}, "
                f"got {step_frame}"
            )
        F_mat = self.F(dt)
        Q_mat = self.Q(dt)
        x_prior = F_mat @ self.state
        x_prior[2] = max(float(x_prior[2]), self.config.min_box_size)
        x_prior[3] = max(float(x_prior[3]), self.config.min_box_size)
        P_prior = self._stabilize_covariance(F_mat @ self.covariance @ F_mat.T + Q_mat)

        self.state = x_prior
        self.covariance = P_prior
        self.last_predict_frame = step_frame
        return self.current_prediction()

    def _solve_innovation_system(self, S: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """Solve `S @ x = rhs` via `np.linalg.solve` with jitter guard if ill-conditioned."""
        eye4 = np.eye(4, dtype=np.float64)
        for jitter in (0.0, 1e-6, 1e-4, 1e-2):
            S_reg = S if jitter == 0.0 else S + jitter * eye4
            try:
                if jitter == 0.0 and np.linalg.cond(S_reg) > 1e12:
                    continue
                sol = np.linalg.solve(S_reg, rhs)
                if np.all(np.isfinite(sol)):
                    return sol
            except np.linalg.LinAlgError:
                continue
        raise np.linalg.LinAlgError("Innovation covariance matrix S could not be solved stably")

    def innovation(
        self,
        measurement_box: BoxLike,
        noise_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute innovation `y`, covariance `S`, and squared Mahalanobis distance `d2`."""
        z = box_to_cxcywh(measurement_box)
        y = z - (self._H @ self.state)
        R_eff = self.R(noise_scale)
        S = self._H @ self.covariance @ self._H.T + R_eff
        S = 0.5 * (S + S.T)
        u = self._solve_innovation_system(S, y)
        d2 = max(0.0, float(y @ u))
        return y, S, d2

    def mahalanobis_distance_sq(
        self,
        measurement_box: BoxLike,
        noise_scale: float = 1.0,
    ) -> float:
        """Return squared Mahalanobis innovation distance `d^2 = y^T S^-1 y`."""
        _, _, d2 = self.innovation(measurement_box, noise_scale=noise_scale)
        return d2

    def motion_score(
        self,
        measurement_box: BoxLike,
        noise_scale: float = 1.0,
        gate_scale: float = 1.0,
    ) -> tuple[float, float, bool]:
        """Return `(exp(-0.5 * d2), d2, feasible)` against the chi-square gate."""
        g_scale = float(gate_scale)
        if not math.isfinite(g_scale) or g_scale <= 0.0:
            raise ValueError(f"gate_scale must be finite and > 0, got {gate_scale!r}")
        d2 = self.mahalanobis_distance_sq(measurement_box, noise_scale=noise_scale)
        score = float(math.exp(-0.5 * min(d2, 700.0)))
        feasible = bool(d2 <= (self.config.mahalanobis_gate * g_scale))
        return score, d2, feasible

    def update(
        self,
        frame_idx: int,
        measurement_box: BoxLike,
        noise_scale: float = 1.0,
    ) -> np.ndarray:
        """Correct predicted state using Joseph-form covariance update for `frame_idx`."""
        step_frame = int(frame_idx)
        if self.last_predict_frame != step_frame:
            raise ValueError(
                f"update({step_frame}) requires predict({step_frame}) first "
                f"(last_predict_frame={self.last_predict_frame})"
            )
        if step_frame <= self.last_update_frame:
            raise ValueError(
                f"Duplicate or backward update at frame {step_frame} "
                f"(last_update_frame={self.last_update_frame})"
            )

        y, S, _ = self.innovation(measurement_box, noise_scale=noise_scale)
        R_eff = self.R(noise_scale)
        # Solve S * K^T = H * P_prior  =>  K = (S^-1 H P_prior)^T = P_prior H^T S^-1
        Kt = self._solve_innovation_system(S, self._H @ self.covariance)
        K = Kt.T

        x_post = self.state + K @ y
        x_post[2] = max(float(x_post[2]), self.config.min_box_size)
        x_post[3] = max(float(x_post[3]), self.config.min_box_size)

        A = np.eye(8, dtype=np.float64) - K @ self._H
        P_post = A @ self.covariance @ A.T + K @ R_eff @ K.T
        P_post = self._stabilize_covariance(P_post)

        self.state = x_post
        self.covariance = P_post
        self.last_update_frame = step_frame
        return self.state.copy()

    def predict_only(self, frame_idx: int, dt: float = 1.0) -> KalmanPrediction:
        """Explicit prediction-only path during occlusion (no measurement update)."""
        step_frame = int(frame_idx)
        if step_frame < self.last_predict_frame:
            raise ValueError(
                f"predict_only cannot move backward: frame_idx={step_frame} < "
                f"last_predict_frame={self.last_predict_frame}"
            )
        if step_frame == self.last_predict_frame:
            if self.last_update_frame >= step_frame:
                raise ValueError(
                    f"predict_only({step_frame}) called after update({step_frame}) already ran"
                )
            return self.current_prediction()
        return self.predict(step_frame, dt=dt)

    def reset_state(self, frame_idx: int, box: BoxLike) -> None:
        """Reset box state, zero velocity, reset covariance, and align frame counters."""
        z = box_to_cxcywh(box)
        z[2] = max(float(z[2]), self.config.min_box_size)
        z[3] = max(float(z[3]), self.config.min_box_size)
        self.state = np.zeros(8, dtype=np.float64)
        self.state[:4] = z
        self.covariance = self._initial_covariance()
        step_frame = int(frame_idx)
        self.last_predict_frame = step_frame
        self.last_update_frame = step_frame
