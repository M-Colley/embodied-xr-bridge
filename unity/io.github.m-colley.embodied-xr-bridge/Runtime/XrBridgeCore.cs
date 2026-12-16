using System;
using System.Globalization;

namespace EmbodiedXrBridge
{
    public readonly struct RigidPose
    {
        public readonly double X, Y, Z;
        public readonly double Qw, Qx, Qy, Qz;

        public RigidPose(double x, double y, double z, double qw, double qx, double qy, double qz)
        {
            double norm = Math.Sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
            if (norm <= 1e-12)
            {
                throw new ArgumentException("Quaternion norm must be positive.");
            }
            double sign = qw < 0.0 ? -1.0 / norm : 1.0 / norm;
            X = x;
            Y = y;
            Z = z;
            Qw = qw * sign;
            Qx = qx * sign;
            Qy = qy * sign;
            Qz = qz * sign;
        }

        public static RigidPose Identity => new RigidPose(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0);

        public static void QuatMultiply(
            double aw, double ax, double ay, double az,
            double bw, double bx, double by, double bz,
            out double ow, out double ox, out double oy, out double oz)
        {
            ow = aw * bw - ax * bx - ay * by - az * bz;
            ox = aw * bx + ax * bw + ay * bz - az * by;
            oy = aw * by - ax * bz + ay * bw + az * bx;
            oz = aw * bz + ax * by - ay * bx + az * bw;
        }

        public void RotateVector(double vx, double vy, double vz, out double rx, out double ry, out double rz)
        {
            double r00 = 1.0 - 2.0 * (Qy * Qy + Qz * Qz);
            double r01 = 2.0 * (Qx * Qy - Qw * Qz);
            double r02 = 2.0 * (Qx * Qz + Qw * Qy);
            double r10 = 2.0 * (Qx * Qy + Qw * Qz);
            double r11 = 1.0 - 2.0 * (Qx * Qx + Qz * Qz);
            double r12 = 2.0 * (Qy * Qz - Qw * Qx);
            double r20 = 2.0 * (Qx * Qz - Qw * Qy);
            double r21 = 2.0 * (Qy * Qz + Qw * Qx);
            double r22 = 1.0 - 2.0 * (Qx * Qx + Qy * Qy);

            rx = r00 * vx + r01 * vy + r02 * vz;
            ry = r10 * vx + r11 * vy + r12 * vz;
            rz = r20 * vx + r21 * vy + r22 * vz;
        }

        public RigidPose Compose(RigidPose other)
        {
            RotateVector(other.X, other.Y, other.Z, out double rx, out double ry, out double rz);
            QuatMultiply(Qw, Qx, Qy, Qz, other.Qw, other.Qx, other.Qy, other.Qz,
                out double ow, out double ox, out double oy, out double oz);
            return new RigidPose(X + rx, Y + ry, Z + rz, ow, ox, oy, oz);
        }

        public RigidPose Inverse()
        {
            RigidPose conj = new RigidPose(0.0, 0.0, 0.0, Qw, -Qx, -Qy, -Qz);
            conj.RotateVector(-X, -Y, -Z, out double ix, out double iy, out double iz);
            return new RigidPose(ix, iy, iz, conj.Qw, conj.Qx, conj.Qy, conj.Qz);
        }
    }

    public sealed class OpenXrMotionCompensator
    {
        public RigidPose ReferencePlatformPose { get; private set; }

        public OpenXrMotionCompensator(RigidPose? referencePose = null)
        {
            ReferencePlatformPose = referencePose ?? RigidPose.Identity;
        }

        public void Calibrate(RigidPose neutralPlatformPose)
        {
            ReferencePlatformPose = neutralPlatformPose;
        }

        public RigidPose Compensate(RigidPose deviceWorldPose, RigidPose platformWorldPose)
        {
            RigidPose deltaInv = ReferencePlatformPose.Compose(platformWorldPose.Inverse());
            return deltaInv.Compose(deviceWorldPose);
        }
    }

    public static class YawVr3PacketFormatter
    {
        public static string FormatAscii(double yawDeg, double pitchDeg, double rollDeg)
        {
            return string.Format(
                CultureInfo.InvariantCulture,
                "S[Y{0:0000.00;-000.00},P{1:0000.00;-000.00},R{2:0000.00;-000.00}]",
                yawDeg, pitchDeg, rollDeg);
        }
    }

    public static class UnityFluConverter
    {
        public static void UnityPositionToFlu(double ux, double uy, double uz, out double fx, out double fy, out double fz)
        {
            fx = uz;
            fy = -ux;
            fz = uy;
        }

        public static void FluPositionToUnity(double fx, double fy, double fz, out double ux, out double uy, out double uz)
        {
            ux = -fy;
            uy = fz;
            uz = fx;
        }
    }
}
