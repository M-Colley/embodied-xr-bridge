"""Deterministic YawVR3 classical washout motion-cueing filter and telemetry parity validator."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

GRAVITY_MPS2 = 9.80665


@dataclass(frozen=True)
class YawVr3Limits:
    """Mechanical travel and rate bounds for a 3-DoF YawVR3 simulator platform."""

    max_pitch_deg: float = 25.0
    max_roll_deg: float = 25.0
    max_yaw_deg: float = 180.0
    max_rate_deg_s: float = 120.0

    def __post_init__(self) -> None:
        for name in ("max_pitch_deg", "max_roll_deg", "max_yaw_deg", "max_rate_deg_s"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {val}")


@dataclass(frozen=True)
class WashoutConfig:
    """Second-order classical washout and tilt-coordination frequencies."""

    rot_hp_omega_rad_s: float = 0.8
    rot_hp_zeta: float = 1.0
    tilt_lp_omega_rad_s: float = 2.5
    tilt_lp_zeta: float = 1.0
    max_tilt_coord_deg: float = 15.0
    tilt_rate_limit_deg_s: float = 18.0


@dataclass(frozen=True)
class YawVr3Setpoint:
    """Timestamped 3-DoF platform attitude command in degrees."""

    timestamp_s: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float

    def to_udp_ascii(self) -> str:
        """Format standard YawVR ASCII UDP command packet."""
        return f"S[Y{self.yaw_deg:07.2f},P{self.pitch_deg:07.2f},R{self.roll_deg:07.2f}]"


@dataclass(frozen=True)
class PlatformParityReport:
    """Closed-loop kinematic parity summary between commanded setpoints and measured IMU telemetry."""

    pitch_rmse_deg: float
    roll_rmse_deg: float
    yaw_rmse_deg: float
    estimated_lag_ms: float
    within_tolerance: bool


class _SecondOrderLowPass:
    def __init__(self, omega: float, zeta: float) -> None:
        self.omega = float(omega)
        self.zeta = float(zeta)
        self.y = np.zeros(3, dtype=np.float64)
        self.ydot = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.y[:] = 0.0
        self.ydot[:] = 0.0

    def step(self, u: NDArray[np.float64], dt: float) -> NDArray[np.float64]:
        # Sub-step semi-implicit Euler for unconditional stability at simulation dt
        n_sub = max(1, int(math.ceil(dt * self.omega * 10.0)))
        h = dt / float(n_sub)
        w2 = self.omega * self.omega
        two_zw = 2.0 * self.zeta * self.omega
        for _ in range(n_sub):
            yddot = w2 * (u - self.y) - two_zw * self.ydot
            self.ydot = self.ydot + h * yddot
            self.y = self.y + h * self.ydot
        return self.y.copy()


class ClassicalWashoutFilter:
    """Deterministic classical motion-cueing algorithm for 3-DoF rotational platforms.

    Combines high-pass onset angular velocity integration with low-pass translational
    specific-force gravity tilt coordination in right-handed FLU coordinates
    (``+X`` forward surge, ``+Y`` left sway, ``+Z`` upward heave).
    """

    def __init__(
        self,
        config: WashoutConfig | None = None,
        limits: YawVr3Limits | None = None,
    ) -> None:
        self.config = config or WashoutConfig()
        self.limits = limits or YawVr3Limits()
        self._tilt_lp = _SecondOrderLowPass(
            self.config.tilt_lp_omega_rad_s, self.config.tilt_lp_zeta
        )
        self._rot_lp = _SecondOrderLowPass(self.config.rot_hp_omega_rad_s, self.config.rot_hp_zeta)
        self._rot_angle_rad = np.zeros(3, dtype=np.float64)  # [roll, pitch, yaw]
        self._tilt_deg = np.zeros(2, dtype=np.float64)  # [roll_deg, pitch_deg]
        self._prev_cmd_deg = np.zeros(3, dtype=np.float64)  # [roll, pitch, yaw]

    def reset(self) -> None:
        self._tilt_lp.reset()
        self._rot_lp.reset()
        self._rot_angle_rad[:] = 0.0
        self._tilt_deg[:] = 0.0
        self._prev_cmd_deg[:] = 0.0

    def step(
        self,
        timestamp_s: float,
        lin_acc_flu: Sequence[float],
        ang_vel_flu: Sequence[float],
        dt: float,
    ) -> YawVr3Setpoint:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive and finite, got {dt}")
        acc = np.asarray(lin_acc_flu, dtype=np.float64)
        omega = np.asarray(ang_vel_flu, dtype=np.float64)
        if acc.shape != (3,) or omega.shape != (3,):
            raise ValueError("lin_acc_flu and ang_vel_flu must be 3-vectors")

        # 1. High-pass onset angular velocity: omega_hp = omega - LP(omega), integrated with washout leak
        omega_lp = self._rot_lp.step(omega, dt)
        omega_hp = omega - omega_lp
        decay = math.exp(-self.config.rot_hp_omega_rad_s * dt)
        self._rot_angle_rad = decay * self._rot_angle_rad + omega_hp * dt
        rot_deg = np.degrees(self._rot_angle_rad)

        # 2. Low-pass gravity tilt coordination: forward surge (+ax) -> pitch up; left sway (+ay) -> roll right (-roll)
        acc_lp = self._tilt_lp.step(acc, dt)
        pitch_tilt_target = math.degrees(
            math.asin(float(np.clip(acc_lp[0] / GRAVITY_MPS2, -0.95, 0.95)))
        )
        roll_tilt_target = -math.degrees(
            math.asin(float(np.clip(acc_lp[1] / GRAVITY_MPS2, -0.95, 0.95)))
        )
        max_tilt = self.config.max_tilt_coord_deg
        tilt_target = np.clip([roll_tilt_target, pitch_tilt_target], -max_tilt, max_tilt)
        max_tilt_step = self.config.tilt_rate_limit_deg_s * dt
        self._tilt_deg = self._tilt_deg + np.clip(
            tilt_target - self._tilt_deg, -max_tilt_step, max_tilt_step
        )

        # Combine onset rotation and sustained tilt coordination
        raw_rpy = np.array(
            [
                rot_deg[0] + self._tilt_deg[0],
                rot_deg[1] + self._tilt_deg[1],
                rot_deg[2],
            ],
            dtype=np.float64,
        )
        max_step = self.limits.max_rate_deg_s * dt
        rate_limited = self._prev_cmd_deg + np.clip(
            raw_rpy - self._prev_cmd_deg, -max_step, max_step
        )
        clamped = np.array(
            [
                float(
                    np.clip(rate_limited[0], -self.limits.max_roll_deg, self.limits.max_roll_deg)
                ),
                float(
                    np.clip(rate_limited[1], -self.limits.max_pitch_deg, self.limits.max_pitch_deg)
                ),
                float(np.clip(rate_limited[2], -self.limits.max_yaw_deg, self.limits.max_yaw_deg)),
            ],
            dtype=np.float64,
        )
        self._prev_cmd_deg = clamped
        return YawVr3Setpoint(
            timestamp_s=float(timestamp_s),
            yaw_deg=float(clamped[2]),
            pitch_deg=float(clamped[1]),
            roll_deg=float(clamped[0]),
        )


def trajectory_to_yawvr3_setpoints(
    times: Sequence[float] | NDArray[np.float64],
    lin_acc_flu: NDArray[np.float64],
    ang_vel_flu: NDArray[np.float64],
    *,
    config: WashoutConfig | None = None,
    limits: YawVr3Limits | None = None,
) -> list[YawVr3Setpoint]:
    """Convert a 6-DoF FLU trajectory into deterministic YawVR3 command setpoints."""
    t = np.asarray(times, dtype=np.float64)
    acc = np.asarray(lin_acc_flu, dtype=np.float64)
    omg = np.asarray(ang_vel_flu, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("times must be a 1D array with at least 2 samples")
    if acc.shape != (len(t), 3) or omg.shape != (len(t), 3):
        raise ValueError("lin_acc_flu and ang_vel_flu must have shape (len(times), 3)")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be strictly increasing")

    filt = ClassicalWashoutFilter(config=config, limits=limits)
    out: list[YawVr3Setpoint] = [YawVr3Setpoint(float(t[0]), 0.0, 0.0, 0.0)]
    for k in range(1, len(t)):
        dt = float(t[k] - t[k - 1])
        out.append(filt.step(float(t[k]), acc[k], omg[k], dt))
    return out


def evaluate_platform_telemetry_parity(
    setpoints: Sequence[YawVr3Setpoint],
    measured_times: Sequence[float] | NDArray[np.float64],
    measured_rpy_deg: NDArray[np.float64],
    *,
    max_rmse_deg: float = 2.5,
    max_lag_ms: float = 60.0,
) -> PlatformParityReport:
    """Compare commanded YawVR3 setpoints against 100+ Hz logged platform IMU angles."""
    if len(setpoints) < 4:
        raise ValueError("At least 4 setpoints are required for parity analysis")
    t_cmd = np.array([s.timestamp_s for s in setpoints], dtype=np.float64)
    cmd_rpy = np.array([[s.roll_deg, s.pitch_deg, s.yaw_deg] for s in setpoints], dtype=np.float64)

    t_meas = np.asarray(measured_times, dtype=np.float64)
    meas_rpy = np.asarray(measured_rpy_deg, dtype=np.float64)
    if t_meas.ndim != 1 or meas_rpy.shape != (len(t_meas), 3):
        raise ValueError("measured_rpy_deg must have shape (len(measured_times), 3)")

    # Resample measured telemetry onto command timestamps
    interp = np.column_stack([np.interp(t_cmd, t_meas, meas_rpy[:, axis]) for axis in range(3)])
    err = interp - cmd_rpy
    roll_rmse = float(np.sqrt(np.mean(err[:, 0] ** 2)))
    pitch_rmse = float(np.sqrt(np.mean(err[:, 1] ** 2)))
    yaw_rmse = float(np.sqrt(np.mean(err[:, 2] ** 2)))

    # Estimate transport lag via cross-correlation on the axis with largest variance
    dt_med = float(np.median(np.diff(t_cmd)))
    variances = np.var(cmd_rpy, axis=0)
    dom_axis = int(np.argmax(variances))
    if variances[dom_axis] <= 1e-8:
        lag_ms = 0.0
    else:
        c_sig = cmd_rpy[:, dom_axis] - np.mean(cmd_rpy[:, dom_axis])
        m_sig = interp[:, dom_axis] - np.mean(interp[:, dom_axis])
        max_shift = min(len(t_cmd) // 3, max(1, int(round(0.25 / max(dt_med, 1e-4)))))
        best_corr = -1e18
        best_shift = 0
        for shift in range(-max_shift, max_shift + 1):
            if shift >= 0:
                a = c_sig[: len(c_sig) - shift]
                b = m_sig[shift:]
            else:
                a = c_sig[-shift:]
                b = m_sig[: len(m_sig) + shift]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            corr = 0.0 if denom <= 1e-12 else float(np.dot(a, b) / denom)
            if corr > best_corr:
                best_corr = corr
                best_shift = shift
        lag_ms = abs(best_shift * dt_med * 1000.0)

    ok = max(roll_rmse, pitch_rmse, yaw_rmse) <= max_rmse_deg and lag_ms <= max_lag_ms
    return PlatformParityReport(
        pitch_rmse_deg=pitch_rmse,
        roll_rmse_deg=roll_rmse,
        yaw_rmse_deg=yaw_rmse,
        estimated_lag_ms=lag_ms,
        within_tolerance=ok,
    )
