# embodied-xr-bridge

`embodied-xr-bridge` connects Unity XRI spatial interfaces, 3-DoF YawVR3 motion platforms, OpenXR inside-out headset tracking, and MuJoCo forward simulations.

## Modules

1. **`embodied_xr_bridge.scene_sync`**: Converts Unity left-handed XRI panel hierarchies, interactable colliders, spatial anchor modes, and enclosure bounds bidirectionally to right-handed MuJoCo FLU `MjSpec` models and emits `embodied-xr-layout-patch/1` JSON patches from Pareto-optimal layouts.
2. **`embodied_xr_bridge.yawvr3`**: Implements a deterministic second-order classical washout filter with low-pass gravity tilt coordination, mechanical angle and rate saturation, YawVR3 UDP command framing, and 100+ Hz closed-loop IMU parity metrics.
3. **`embodied_xr_bridge.openxr_compensation`**: Cancels live 3-DoF and 6-DoF platform motion from inside-out OpenXR headset and controller poses with latency look-ahead prediction, paired with a matching C# 9.0 Unity UPM runtime (`unity/io.github.m-colley.embodied-xr-bridge`).

## Verification

```bash
python -m pytest tests -q
dotnet run --project dotnet/EmbodiedXrBridge.Harness
```
