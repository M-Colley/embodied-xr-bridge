"""Bidirectional Unity XRI to MuJoCo FLU scene exporter and Pareto layout patcher."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import mujoco
import numpy as np

from .openxr_compensation import QuatWxyz, SE3Pose, Vec3Tuple, matrix_to_quat, quat_to_matrix

AnchorKind = Literal["world_locked", "mount_locked", "head_referenced", "lazy_follow"]
ElementKind = Literal["button", "touch_surface", "slider", "handle"]

# Basis change M mapping Unity left-handed (X right, Y up, Z forward)
# to MuJoCo right-handed FLU (X forward = +Z_u, Y left = -X_u, Z up = +Y_u); det(M) = -1.
_BASIS_FLU_FROM_UNITY = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
_BASIS_UNITY_FROM_FLU = _BASIS_FLU_FROM_UNITY.T


def unity_to_flu_pose(unity_pose: SE3Pose) -> SE3Pose:
    """Convert a Unity left-handed pose ``(X right, Y up, Z fwd)`` to right-handed FLU."""
    p_u = np.asarray(unity_pose.pos, dtype=np.float64)
    p_flu = _BASIS_FLU_FROM_UNITY @ p_u
    r_u = quat_to_matrix(unity_pose.quat)
    # Conjugating by an improper orthogonal matrix (det = -1) converts left-handed rotation to SO(3)
    r_flu = _BASIS_FLU_FROM_UNITY @ r_u @ _BASIS_UNITY_FROM_FLU
    q_flu = matrix_to_quat(r_flu)
    return SE3Pose((float(p_flu[0]), float(p_flu[1]), float(p_flu[2])), q_flu)


def flu_to_unity_pose(flu_pose: SE3Pose) -> SE3Pose:
    """Convert a right-handed FLU pose back into Unity left-handed coordinates."""
    p_f = np.asarray(flu_pose.pos, dtype=np.float64)
    p_u = _BASIS_UNITY_FROM_FLU @ p_f
    r_f = quat_to_matrix(flu_pose.quat)
    r_u = _BASIS_UNITY_FROM_FLU @ r_f @ _BASIS_FLU_FROM_UNITY
    q_u = matrix_to_quat(r_u)
    return SE3Pose((float(p_u[0]), float(p_u[1]), float(p_u[2])), q_u)


def unity_size_to_flu_half_size(unity_size_xyz: Vec3Tuple) -> Vec3Tuple:
    """Convert Unity full ``(width_x, height_y, depth_z)`` into FLU half-extents ``(hx, hy, hz)``."""
    sx, sy, sz = (float(unity_size_xyz[0]), float(unity_size_xyz[1]), float(unity_size_xyz[2]))
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        raise ValueError(f"Element dimensions must be positive, got {unity_size_xyz!r}")
    return (0.5 * sz, 0.5 * sx, 0.5 * sy)


@dataclass(frozen=True)
class XriElementSpec:
    """One interactive Unity XRI widget relative to its parent spatial canvas/panel."""

    element_id: str
    kind: ElementKind
    local_unity_pose: SE3Pose = field(default_factory=SE3Pose)
    unity_size_xyz: Vec3Tuple = (0.06, 0.06, 0.02)
    label: str = ""


@dataclass(frozen=True)
class XriPanelSpec:
    """One Unity XRI spatial canvas with anchor mode and child interactive widgets."""

    panel_id: str
    anchor_mode: AnchorKind = "mount_locked"
    unity_pose: SE3Pose = field(default_factory=lambda: SE3Pose((0.0, 1.15, 0.55)))
    panel_size_xy: tuple[float, float] = (0.40, 0.28)
    panel_thickness: float = 0.015
    elements: tuple[XriElementSpec, ...] = ()


@dataclass(frozen=True)
class XriSceneSpec:
    """Exported Unity XRI workspace scene with panels and optional cabin interior bounds."""

    scene_id: str
    panels: tuple[XriPanelSpec, ...]
    cabin_unity_size_xyz: Vec3Tuple | None = None

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize to an ``embodied-xr-scene/1`` dictionary."""
        return {
            "schema": "embodied-xr-scene/1",
            "scene_id": self.scene_id,
            "cabin_unity_size_xyz": list(self.cabin_unity_size_xyz)
            if self.cabin_unity_size_xyz is not None
            else None,
            "panels": [
                {
                    "panel_id": p.panel_id,
                    "anchor_mode": p.anchor_mode,
                    "unity_pose": {"pos": list(p.unity_pose.pos), "quat": list(p.unity_pose.quat)},
                    "panel_size_xy": list(p.panel_size_xy),
                    "panel_thickness": p.panel_thickness,
                    "elements": [
                        {
                            "element_id": e.element_id,
                            "kind": e.kind,
                            "local_unity_pose": {
                                "pos": list(e.local_unity_pose.pos),
                                "quat": list(e.local_unity_pose.quat),
                            },
                            "unity_size_xyz": list(e.unity_size_xyz),
                            "label": e.label,
                        }
                        for e in p.elements
                    ],
                }
                for p in self.panels
            ],
        }

    @classmethod
    def from_manifest_dict(cls, payload: Mapping[str, Any]) -> XriSceneSpec:
        if payload.get("schema") != "embodied-xr-scene/1":
            raise ValueError(f"Unsupported scene schema: {payload.get('schema')!r}")
        cabin_raw = payload.get("cabin_unity_size_xyz")
        cabin = (
            (float(cabin_raw[0]), float(cabin_raw[1]), float(cabin_raw[2]))
            if cabin_raw is not None
            else None
        )
        panels: list[XriPanelSpec] = []
        for p_raw in payload.get("panels", []):
            up = p_raw["unity_pose"]
            elems = tuple(
                XriElementSpec(
                    element_id=str(e["element_id"]),
                    kind=e["kind"],
                    local_unity_pose=SE3Pose(
                        tuple(float(v) for v in e["local_unity_pose"]["pos"]),  # type: ignore[arg-type]
                        tuple(float(v) for v in e["local_unity_pose"]["quat"]),  # type: ignore[arg-type]
                    ),
                    unity_size_xyz=tuple(float(v) for v in e["unity_size_xyz"]),  # type: ignore[arg-type]
                    label=str(e.get("label", "")),
                )
                for e in p_raw.get("elements", [])
            )
            panels.append(
                XriPanelSpec(
                    panel_id=str(p_raw["panel_id"]),
                    anchor_mode=p_raw["anchor_mode"],
                    unity_pose=SE3Pose(
                        tuple(float(v) for v in up["pos"]),  # type: ignore[arg-type]
                        tuple(float(v) for v in up["quat"]),  # type: ignore[arg-type]
                    ),
                    panel_size_xy=(
                        float(p_raw["panel_size_xy"][0]),
                        float(p_raw["panel_size_xy"][1]),
                    ),
                    panel_thickness=float(p_raw.get("panel_thickness", 0.015)),
                    elements=elems,
                )
            )
        return cls(
            scene_id=str(payload["scene_id"]), panels=tuple(panels), cabin_unity_size_xyz=cabin
        )


def unity_scene_to_mujoco_spec(scene: XriSceneSpec) -> mujoco.MjSpec:
    """Compile an ``XriSceneSpec`` into an editable MuJoCo ``MjSpec`` in FLU coordinates."""
    spec = mujoco.MjSpec()
    spec.modelname = scene.scene_id
    spec.option.timestep = 0.002

    if scene.cabin_unity_size_xyz is not None:
        hx, hy, hz = unity_size_to_flu_half_size(scene.cabin_unity_size_xyz)
        wall_t = 0.02
        walls = (
            ("cabin_front", (hx + wall_t, 0.0, hz), (wall_t, hy, hz)),
            ("cabin_left", (0.0, hy + wall_t, hz), (hx, wall_t, hz)),
            ("cabin_right", (0.0, -(hy + wall_t), hz), (hx, wall_t, hz)),
        )
        for wname, wpos, wsize in walls:
            g = spec.worldbody.add_geom(name=wname)
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = list(wpos)
            g.size = list(wsize)
            g.rgba = [0.25, 0.30, 0.38, 0.25]

    for panel in scene.panels:
        flu_panel = unity_to_flu_pose(panel.unity_pose)
        p_body = spec.worldbody.add_body(name=f"panel_{panel.panel_id}")
        p_body.mocap = True
        p_body.pos = list(flu_panel.pos)
        p_body.quat = list(flu_panel.quat)

        phx, phy, phz = unity_size_to_flu_half_size(
            (panel.panel_size_xy[0], panel.panel_size_xy[1], panel.panel_thickness)
        )
        p_geom = p_body.add_geom(name=f"geom_{panel.panel_id}")
        p_geom.type = mujoco.mjtGeom.mjGEOM_BOX
        p_geom.size = [phx, phy, phz]
        p_geom.rgba = [0.15, 0.18, 0.24, 0.90]

        for elem in panel.elements:
            flu_elem = unity_to_flu_pose(elem.local_unity_pose)
            ehx, ehy, ehz = unity_size_to_flu_half_size(elem.unity_size_xyz)
            eg = p_body.add_geom(name=f"elem_{panel.panel_id}_{elem.element_id}")
            eg.type = mujoco.mjtGeom.mjGEOM_BOX
            eg.pos = list(flu_elem.pos)
            eg.quat = list(flu_elem.quat)
            eg.size = [ehx, ehy, ehz]
            eg.rgba = [0.20, 0.65, 0.95, 1.0]

            site = p_body.add_site(name=f"target_{panel.panel_id}_{elem.element_id}")
            site.pos = list(flu_elem.pos)
            site.quat = list(flu_elem.quat)
            site.size = [max(ehx, 0.005), max(ehy, 0.005), max(ehz, 0.005)]

    return spec


@dataclass(frozen=True)
class ParetoLayoutPatch:
    """Engine-ready ``embodied-xr-layout-patch/1`` payload importing optimized layouts into Unity."""

    scene_id: str
    panel_id: str
    anchor_mode: AnchorKind
    unity_pos: Vec3Tuple
    unity_quat: QuatWxyz
    panel_scale: float
    element_scale: float

    def to_json(self) -> str:
        return json.dumps(
            {
                "schema": "embodied-xr-layout-patch/1",
                "scene_id": self.scene_id,
                "panel_id": self.panel_id,
                "anchor_mode": self.anchor_mode,
                "unity_pos": list(self.unity_pos),
                "unity_quat": list(self.unity_quat),
                "panel_scale": self.panel_scale,
                "element_scale": self.element_scale,
            },
            indent=2,
        )


def apply_pareto_layout_to_scene(
    scene: XriSceneSpec,
    panel_id: str,
    pareto_parameters: Mapping[str, float | str],
    *,
    eye_height_unity_m: float = 1.20,
) -> tuple[XriSceneSpec, ParetoLayoutPatch]:
    """Apply Pareto-optimal layout parameters back onto ``scene`` and emit a Unity layout patch."""
    target_idx = -1
    for i, p in enumerate(scene.panels):
        if p.panel_id == panel_id:
            target_idx = i
            break
    if target_idx < 0:
        raise KeyError(f"Panel {panel_id!r} not found in scene {scene.scene_id!r}")

    panel = scene.panels[target_idx]
    dist = float(pareto_parameters.get("distance", 0.55))
    az_deg = float(pareto_parameters.get("azimuth_deg", 0.0))
    el_deg = float(pareto_parameters.get("elevation_deg", -10.0))
    tilt_deg = float(pareto_parameters.get("tilt_pitch_deg", 15.0))
    p_scale = float(pareto_parameters.get("panel_scale", 1.0))
    e_scale = float(pareto_parameters.get("element_scale", p_scale))
    anchor = str(pareto_parameters.get("anchor_mode", panel.anchor_mode))
    if anchor not in ("world_locked", "mount_locked", "head_referenced", "lazy_follow"):
        raise ValueError(f"Invalid anchor_mode {anchor!r}")
    if dist <= 0.05 or p_scale <= 0.1 or e_scale <= 0.1:
        raise ValueError("distance, panel_scale, and element_scale must be positive")

    # Spherical placement around user eye origin in FLU (+X fwd, +Y left, +Z up)
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    x_flu = dist * math.cos(el) * math.cos(az)
    y_flu = dist * math.cos(el) * math.sin(az)
    z_flu = eye_height_unity_m + dist * math.sin(el)

    # Panel faces the user along -azimuth and pitches by tilt_deg
    cy, sy = math.cos(az), math.sin(az)
    cp, sp = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    flu_pose = SE3Pose((x_flu, y_flu, z_flu), matrix_to_quat(rz @ ry))
    unity_pose = flu_to_unity_pose(flu_pose)

    scaled_elements = tuple(
        replace(
            e,
            unity_size_xyz=(
                e.unity_size_xyz[0] * e_scale,
                e.unity_size_xyz[1] * e_scale,
                e.unity_size_xyz[2],
            ),
            local_unity_pose=SE3Pose(
                (
                    e.local_unity_pose.pos[0] * p_scale,
                    e.local_unity_pose.pos[1] * p_scale,
                    e.local_unity_pose.pos[2],
                ),
                e.local_unity_pose.quat,
            ),
        )
        for e in panel.elements
    )
    updated_panel = replace(
        panel,
        anchor_mode=anchor,  # type: ignore[arg-type]
        unity_pose=unity_pose,
        panel_size_xy=(panel.panel_size_xy[0] * p_scale, panel.panel_size_xy[1] * p_scale),
        elements=scaled_elements,
    )
    new_panels = list(scene.panels)
    new_panels[target_idx] = updated_panel
    updated_scene = replace(scene, panels=tuple(new_panels))
    patch = ParetoLayoutPatch(
        scene_id=scene.scene_id,
        panel_id=panel_id,
        anchor_mode=anchor,  # type: ignore[arg-type]
        unity_pos=unity_pose.pos,
        unity_quat=unity_pose.quat,
        panel_scale=p_scale,
        element_scale=e_scale,
    )
    return updated_scene, patch
