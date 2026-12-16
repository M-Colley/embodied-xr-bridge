"""Unit and MuJoCo/C# integration tests for embodied_xr_bridge."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import pytest

from embodied_xr_bridge import (
    ReferenceSpaceCompensator,
    SE3Pose,
    WashoutConfig,
    XriElementSpec,
    XriPanelSpec,
    XriSceneSpec,
    YawVr3Limits,
    apply_pareto_layout_to_scene,
    evaluate_platform_telemetry_parity,
    flu_to_unity_pose,
    trajectory_to_yawvr3_setpoints,
    unity_scene_to_mujoco_spec,
    unity_to_flu_pose,
)


def test_unity_flu_pose_involution_preserves_position_and_orientation() -> None:
    half = 0.35
    u_pose = SE3Pose(
        (0.22, 1.18, 0.64),
        (math.cos(half), math.sin(half) * 0.6, math.sin(half) * 0.8, 0.0),
    )
    f_pose = unity_to_flu_pose(u_pose)
    assert f_pose.pos == pytest.approx((0.64, -0.22, 1.18), abs=1e-9)
    roundtrip = flu_to_unity_pose(f_pose)
    assert roundtrip.pos == pytest.approx(u_pose.pos, abs=1e-9)
    assert roundtrip.quat == pytest.approx(u_pose.quat, abs=1e-9)


def test_unity_scene_compiles_in_mujoco_and_accepts_pareto_patch() -> None:
    scene = XriSceneSpec(
        scene_id="workspace_alpha",
        cabin_unity_size_xyz=(1.40, 1.30, 1.80),
        panels=(
            XriPanelSpec(
                panel_id="primary",
                anchor_mode="mount_locked",
                unity_pose=SE3Pose((0.0, 1.15, 0.55)),
                panel_size_xy=(0.42, 0.28),
                elements=(
                    XriElementSpec(
                        element_id="confirm_btn",
                        kind="button",
                        local_unity_pose=SE3Pose((0.08, 0.04, -0.01)),
                        unity_size_xyz=(0.06, 0.05, 0.02),
                        label="Confirm",
                    ),
                    XriElementSpec(
                        element_id="canvas_touch",
                        kind="touch_surface",
                        local_unity_pose=SE3Pose((-0.06, -0.02, -0.005)),
                        unity_size_xyz=(0.18, 0.14, 0.01),
                        label="Touchpad",
                    ),
                ),
            ),
        ),
    )
    manifest = scene.to_manifest_dict()
    reloaded = XriSceneSpec.from_manifest_dict(manifest)
    assert reloaded == scene

    spec = unity_scene_to_mujoco_spec(reloaded)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_primary_confirm_btn")
    assert site_id >= 0
    assert np.all(np.isfinite(data.site_xpos[site_id]))

    updated_scene, patch = apply_pareto_layout_to_scene(
        reloaded,
        "primary",
        {
            "distance": 0.48,
            "azimuth_deg": 12.0,
            "elevation_deg": -8.0,
            "tilt_pitch_deg": 18.0,
            "panel_scale": 1.15,
            "element_scale": 1.25,
            "anchor_mode": "lazy_follow",
        },
    )
    patch_json = json.loads(patch.to_json())
    assert patch_json["schema"] == "embodied-xr-layout-patch/1"
    assert patch_json["anchor_mode"] == "lazy_follow"
    assert updated_scene.panels[0].panel_size_xy[0] == pytest.approx(0.42 * 1.15)
    updated_model = unity_scene_to_mujoco_spec(updated_scene).compile()
    assert updated_model.ngeom == model.ngeom


def test_yawvr3_washout_tilt_coordination_and_telemetry_parity() -> None:
    times = np.linspace(0.0, 4.0, 401, dtype=np.float64)
    # Sustained +2.0 m/s^2 forward surge should produce positive tilt-coordination pitch
    lin_acc = np.zeros((401, 3), dtype=np.float64)
    lin_acc[:, 0] = 2.0
    ang_vel = np.zeros((401, 3), dtype=np.float64)
    ang_vel[20:60, 2] = 0.35  # transient yaw burst washes back toward zero

    setpoints = trajectory_to_yawvr3_setpoints(
        times,
        lin_acc,
        ang_vel,
        config=WashoutConfig(),
        limits=YawVr3Limits(max_pitch_deg=22.0, max_roll_deg=22.0),
    )
    assert len(setpoints) == 401
    assert setpoints[-1].pitch_deg > 8.0
    assert abs(setpoints[-1].yaw_deg) < abs(max(s.yaw_deg for s in setpoints[20:70]))
    assert setpoints[100].to_udp_ascii().startswith("S[Y")

    # Simulate 20 ms delayed platform IMU telemetry with 0.15 deg noise
    rng = np.random.default_rng(9)
    cmd_rpy = np.array([[s.roll_deg, s.pitch_deg, s.yaw_deg] for s in setpoints], dtype=np.float64)
    delayed = np.vstack([cmd_rpy[:2], cmd_rpy[:-2]]) + rng.normal(0.0, 0.12, size=cmd_rpy.shape)
    report = evaluate_platform_telemetry_parity(setpoints, times, delayed)
    assert report.within_tolerance
    assert report.pitch_rmse_deg < 1.0
    assert 10.0 <= report.estimated_lag_ms <= 30.0


def test_openxr_reference_space_compensator_cancels_platform_motion_and_latency() -> None:
    neutral = SE3Pose((0.0, 0.5, 0.0), (1.0, 0.0, 0.0, 0.0))
    user_in_cabin = SE3Pose((0.05, 0.65, 0.12), (math.cos(0.1), 0.0, math.sin(0.1), 0.0))

    # Platform rotating at 0.5 rad/s about X with 20 ms tracker-to-photon latency
    omega = (0.5, 0.0, 0.0)
    plat_t = SE3Pose((0.02, 0.50, -0.01), (math.cos(0.12), math.sin(0.12), 0.0, 0.0))
    plat_photon = plat_t.predict((0.0, 0.0, 0.0), omega, 0.020)
    hmd_at_photon = plat_photon.compose(user_in_cabin)

    comp = ReferenceSpaceCompensator(neutral, prediction_latency_s=0.020)
    stabilized = comp.compensate(hmd_at_photon, plat_t, platform_ang_vel_body=omega)
    expected = neutral.compose(user_in_cabin)
    assert stabilized.pos == pytest.approx(expected.pos, abs=1e-9)
    assert stabilized.quat == pytest.approx(expected.quat, abs=1e-9)


def test_dotnet_csharp_harness_when_sdk_installed() -> None:
    dotnet = shutil.which("dotnet")
    if dotnet is None:
        pytest.skip("dotnet SDK not installed on local machine")
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [dotnet, "run", "--project", str(repo_root / "dotnet" / "EmbodiedXrBridge.Harness")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "self-test passed" in proc.stdout
