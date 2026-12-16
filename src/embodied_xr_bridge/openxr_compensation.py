"""OpenXR reference-space motion compensation with tracker-to-photon look-ahead."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Vec3Tuple = tuple[float, float, float]
QuatWxyz = tuple[float, float, float, float]


def _normalize_quat(q: QuatWxyz) -> QuatWxyz:
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Quaternion must be 4 finite floats, got {q!r}")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Quaternion must be non-zero")
    arr = arr / norm
    if arr[0] < 0.0:
        arr = -arr
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def quat_multiply(a: QuatWxyz, b: QuatWxyz) -> QuatWxyz:
    """Hamilton product ``a * b`` for ``(w, x, y, z)`` unit quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return _normalize_quat(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )
    )


def quat_conjugate(q: QuatWxyz) -> QuatWxyz:
    w, x, y, z = _normalize_quat(q)
    return _normalize_quat((w, -x, -y, -z))


def quat_to_matrix(q: QuatWxyz) -> NDArray[np.float64]:
    w, x, y, z = _normalize_quat(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat(rot: NDArray[np.float64]) -> QuatWxyz:
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (rot[2, 1] - rot[1, 2]) * s
        y = (rot[0, 2] - rot[2, 0]) * s
        z = (rot[1, 0] - rot[0, 1]) * s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    return _normalize_quat((float(w), float(x), float(y), float(z)))


@dataclass(frozen=True)
class SE3Pose:
    """Rigid 3D pose with position ``(x, y, z)`` and unit quaternion ``(w, x, y, z)``."""

    pos: Vec3Tuple = (0.0, 0.0, 0.0)
    quat: QuatWxyz = (1.0, 0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        p = np.asarray(self.pos, dtype=np.float64)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"pos must be 3 finite floats, got {self.pos!r}")
        object.__setattr__(self, "pos", (float(p[0]), float(p[1]), float(p[2])))
        object.__setattr__(self, "quat", _normalize_quat(self.quat))

    def rotation_matrix(self) -> NDArray[np.float64]:
        return quat_to_matrix(self.quat)

    def compose(self, other: SE3Pose) -> SE3Pose:
        """Group multiplication ``self * other``."""
        r_self = self.rotation_matrix()
        p_out = np.asarray(self.pos, dtype=np.float64) + r_self @ np.asarray(
            other.pos, dtype=np.float64
        )
        q_out = quat_multiply(self.quat, other.quat)
        return SE3Pose((float(p_out[0]), float(p_out[1]), float(p_out[2])), q_out)

    def inverse(self) -> SE3Pose:
        """Rigid-body inverse ``self^{-1}``."""
        r_inv = self.rotation_matrix().T
        p_inv = -(r_inv @ np.asarray(self.pos, dtype=np.float64))
        return SE3Pose(
            (float(p_inv[0]), float(p_inv[1]), float(p_inv[2])), quat_conjugate(self.quat)
        )

    def predict(
        self,
        lin_vel_world: Vec3Tuple = (0.0, 0.0, 0.0),
        ang_vel_body: Vec3Tuple = (0.0, 0.0, 0.0),
        latency_s: float = 0.0,
    ) -> SE3Pose:
        """Extrapolate pose forward by ``latency_s`` under constant linear and body angular velocity."""
        if not math.isfinite(latency_s) or latency_s < 0.0:
            raise ValueError(f"latency_s must be finite and non-negative, got {latency_s}")
        if latency_s == 0.0:
            return self
        v = np.asarray(lin_vel_world, dtype=np.float64)
        w = np.asarray(ang_vel_body, dtype=np.float64)
        p_pred = np.asarray(self.pos, dtype=np.float64) + v * latency_s
        omega_norm = float(np.linalg.norm(w))
        if omega_norm <= 1e-12:
            dq: QuatWxyz = (1.0, 0.0, 0.0, 0.0)
        else:
            half_angle = 0.5 * omega_norm * latency_s
            axis = w / omega_norm
            s = math.sin(half_angle)
            dq = (math.cos(half_angle), float(axis[0] * s), float(axis[1] * s), float(axis[2] * s))
        return SE3Pose(
            (float(p_pred[0]), float(p_pred[1]), float(p_pred[2])),
            quat_multiply(self.quat, dq),
        )


class ReferenceSpaceCompensator:
    """Cancel live platform motion from inside-out OpenXR HMD and controller poses.

    Maps world-tracked device pose ``T_{W<-H}(t)`` into the moving cabin's calibrated
    reference space ``T_{comp}(t) = T_{W<-P0} * T_{W<-P}(t + dt)^{-1} * T_{W<-H}(t)``.
    """

    def __init__(
        self,
        reference_platform_pose: SE3Pose | None = None,
        *,
        prediction_latency_s: float = 0.0,
    ) -> None:
        if not math.isfinite(prediction_latency_s) or prediction_latency_s < 0.0:
            raise ValueError("prediction_latency_s must be finite and non-negative")
        self.reference_pose = reference_platform_pose or SE3Pose()
        self.prediction_latency_s = float(prediction_latency_s)

    def calibrate(self, neutral_platform_pose: SE3Pose) -> None:
        """Set the neutral reference pose ``T_{W<-P0}`` of the simulator platform."""
        self.reference_pose = neutral_platform_pose

    def compensate(
        self,
        device_world_pose: SE3Pose,
        platform_world_pose: SE3Pose,
        *,
        platform_lin_vel_world: Vec3Tuple = (0.0, 0.0, 0.0),
        platform_ang_vel_body: Vec3Tuple = (0.0, 0.0, 0.0),
    ) -> SE3Pose:
        """Return platform-motion-cancelled device pose in the neutral cabin frame."""
        predicted_platform = platform_world_pose.predict(
            platform_lin_vel_world,
            platform_ang_vel_body,
            self.prediction_latency_s,
        )
        delta_inv = self.reference_pose.compose(predicted_platform.inverse())
        return delta_inv.compose(device_world_pose)
