"""Unity XRI to MuJoCo scene bridge, YawVR3 motion cueing, and OpenXR motion compensation."""

from .openxr_compensation import (
    QuatWxyz,
    ReferenceSpaceCompensator,
    SE3Pose,
    Vec3Tuple,
    matrix_to_quat,
    quat_conjugate,
    quat_multiply,
    quat_to_matrix,
)
from .scene_sync import (
    AnchorKind,
    ElementKind,
    ParetoLayoutPatch,
    XriElementSpec,
    XriPanelSpec,
    XriSceneSpec,
    apply_pareto_layout_to_scene,
    flu_to_unity_pose,
    unity_scene_to_mujoco_spec,
    unity_size_to_flu_half_size,
    unity_to_flu_pose,
)
from .yawvr3 import (
    GRAVITY_MPS2,
    ClassicalWashoutFilter,
    PlatformParityReport,
    WashoutConfig,
    YawVr3Limits,
    YawVr3Setpoint,
    evaluate_platform_telemetry_parity,
    trajectory_to_yawvr3_setpoints,
)

__version__ = "0.1.0"

__all__ = [
    "GRAVITY_MPS2",
    "AnchorKind",
    "ClassicalWashoutFilter",
    "ElementKind",
    "ParetoLayoutPatch",
    "PlatformParityReport",
    "QuatWxyz",
    "ReferenceSpaceCompensator",
    "SE3Pose",
    "Vec3Tuple",
    "WashoutConfig",
    "XriElementSpec",
    "XriPanelSpec",
    "XriSceneSpec",
    "YawVr3Limits",
    "YawVr3Setpoint",
    "apply_pareto_layout_to_scene",
    "evaluate_platform_telemetry_parity",
    "flu_to_unity_pose",
    "matrix_to_quat",
    "quat_conjugate",
    "quat_multiply",
    "quat_to_matrix",
    "trajectory_to_yawvr3_setpoints",
    "unity_scene_to_mujoco_spec",
    "unity_size_to_flu_half_size",
    "unity_to_flu_pose",
]
