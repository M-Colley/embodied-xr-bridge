using System;
using EmbodiedXrBridge;

internal static class Program
{
    private static void AssertNear(double actual, double expected, double tol, string label)
    {
        if (Math.Abs(actual - expected) > tol)
        {
            throw new InvalidOperationException(
                string.Format("{0}: expected {1}, got {2}", label, expected, actual));
        }
    }

    private static int Main()
    {
        // 1. Unity <-> FLU round-trip
        UnityFluConverter.UnityPositionToFlu(0.25, 1.20, 0.55, out double fx, out double fy, out double fz);
        AssertNear(fx, 0.55, 1e-12, "fx");
        AssertNear(fy, -0.25, 1e-12, "fy");
        AssertNear(fz, 1.20, 1e-12, "fz");
        UnityFluConverter.FluPositionToUnity(fx, fy, fz, out double ux, out double uy, out double uz);
        AssertNear(ux, 0.25, 1e-12, "ux");
        AssertNear(uy, 1.20, 1e-12, "uy");
        AssertNear(uz, 0.55, 1e-12, "uz");

        // 2. OpenXR ReferenceSpaceCompensator invariance under 20-deg platform pitch + translation
        RigidPose neutral = new RigidPose(0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0);
        RigidPose cabinLocalDevice = new RigidPose(0.1, 0.7, 0.4, Math.Cos(0.15), 0.0, Math.Sin(0.15), 0.0);
        double halfPitch = 0.5 * (20.0 * Math.PI / 180.0);
        RigidPose tiltedPlatform = new RigidPose(0.05, 0.52, -0.03, Math.Cos(halfPitch), Math.Sin(halfPitch), 0.0, 0.0);
        RigidPose worldDevice = tiltedPlatform.Compose(cabinLocalDevice);

        OpenXrMotionCompensator comp = new OpenXrMotionCompensator(neutral);
        RigidPose recovered = comp.Compensate(worldDevice, tiltedPlatform);
        RigidPose expectedWorld = neutral.Compose(cabinLocalDevice);
        AssertNear(recovered.X, expectedWorld.X, 1e-9, "comp.X");
        AssertNear(recovered.Y, expectedWorld.Y, 1e-9, "comp.Y");
        AssertNear(recovered.Z, expectedWorld.Z, 1e-9, "comp.Z");
        AssertNear(recovered.Qw, expectedWorld.Qw, 1e-9, "comp.Qw");
        AssertNear(recovered.Qx, expectedWorld.Qx, 1e-9, "comp.Qx");

        // 3. YawVR3 UDP packet formatting
        string pkt = YawVr3PacketFormatter.FormatAscii(12.5, -8.25, 3.0);
        if (pkt != "S[Y0012.50,P-008.25,R0003.00]")
        {
            throw new InvalidOperationException("Unexpected packet: " + pkt);
        }

        Console.WriteLine("EmbodiedXrBridge .NET 10 self-test passed.");
        return 0;
    }
}
