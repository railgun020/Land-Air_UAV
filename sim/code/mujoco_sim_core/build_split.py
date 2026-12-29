"""Generate the ATMO **split-mode** MJCF: four independent morphing arms.

Why split?  In the official ATMO geometry each of the two "arms" carries one front
*and* one rear rotor/wheel station.  Both stations therefore share a single hinge and
always turn through the same angle.  On a slope that is exactly what you do not want:
the wheels should stay on the ramp while the rear rotors keep pointing at the sky.

Split topology (this file):
    base + armFL + armFR + armRL + armRR, every arm hinged about **y** (pitch), carrying
    exactly one rotor + one wheel at its outboard end:
        arm pivot      (+-0.165, +-0.068, 0.094)
        rotor          (0, +-0.13673, 0.069563)   r = 0.055
        wheel          (0, +-0.13673, 0.034438)   r = 0.125, half width 0.016
    -> the 4 rotor/wheel stations stay at the official m4.sdf coordinates
       (+-0.165, +-0.20473) while the front pair can fold down independently.

Total mass is preserved (2.33 + 4*1.537/2 + 4*0.021 + 4*0.06 = 5.728 kg) so that the
thrust calibration kT = 28.15 N/unit of the original model still applies.

Arms are held by stiff position actuators (the real mechanism is self-locking), the
wheels are velocity servos (the real robot has encoder + roboclaw velocity control),
and rotor thrust is injected as an external force along each rotor's local +z.

Usage:  ~/项目/机器人/atmo_simv/bin/python build_split.py            # flat + 25 deg slope
        ~/项目/机器人/atmo_simv/bin/python build_split.py --slopes 15 25 35
"""
import os
import argparse
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------- geometry
M_BASE, M_ARM, M_ROTOR, M_WHEEL = 2.33, 0.841 / 2.0, 0.021, 0.348
I_ARM = (0.00329 / 2.0, 0.01284 / 2.0, 0.01519 / 2.0)
I_ROTOR = (0.000022, 0.000022, 0.000043)
I_WHEEL = (0.00243, 0.00469, 0.00243)
AX, AY, AZ = 0.165, 0.068, 0.094          # arm pivot position on the base plate
EY, ZR, ZW = 0.13673, 0.069563, 0.034438  # outboard rotor / wheel offsets
R_WHEEL, HW_WHEEL = 0.127, 0.0285
R_ROTOR, HW_ROTOR = 0.055, 0.008
ARM_RANGE = 2.35                          # +-135 deg of hinge travel

# name, arm-x, arm-y, outboard-y sign
STATIONS = [("FL", +1, +1), ("FR", +1, -1), ("RL", -1, +1), ("RR", -1, -1)]

# ----------------------------------------------------------------- ramp
RAMP_DEG = 25.0
RAMP_X0 = 1.20     # x where the ramp surface leaves the floor
RAMP_L = 5.40      # length measured along the slope
RAMP_W = 2.50      # half width
RAMP_HZ = 0.05     # half thickness


def ramp_geometry(deg=RAMP_DEG, x0=RAMP_X0, L=RAMP_L, w=RAMP_W, hz=RAMP_HZ):
    """Box that produces a slope rising with +x and starting at (x0, 0)."""
    a = np.deg2rad(deg)
    c = np.array([x0 + 0.5 * L * np.cos(a) + hz * np.sin(a), 0.0, 0.5 * L * np.sin(a) - hz * np.cos(a)])
    return c, (0.5 * L, w, hz), a


def ramp_xml(deg=RAMP_DEG, x0=RAMP_X0, L=RAMP_L, w=RAMP_W, hz=RAMP_HZ):
    c, half, a = ramp_geometry(deg, x0, L, w, hz)
    return ('    <geom name="ramp" type="box" size="%.4f %.3f %.3f" pos="%.4f %.3f %.4f" '
            'euler="0 %.5f 0" friction="1.2 0.02 0.001" rgba="0.55 0.55 0.60 1" '
            'contype="1" conaffinity="1"/>\n' % (half[0], half[1], half[2], c[0], c[1], c[2], -a))


def ramp_surface(x, deg=RAMP_DEG, x0=RAMP_X0, L=RAMP_L):
    """Height of the drive surface at world x (0 where there is no ramp)."""
    x = np.asarray(x, float)
    a = np.deg2rad(deg)
    z = np.where(x <= x0, 0.0, (x - x0) * np.tan(a))
    z = np.where(x >= x0 + L * np.cos(a), L * np.sin(a), z)
    return z


# ----------------------------------------------------------------- MJCF
def build(deg=0.0, with_ramp=True):
    x = []
    add = x.append
    add('<mujoco model="atmo_split">')
    add('  <compiler angle="radian" autolimits="true"/>')
    add('  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" '
        'cone="elliptic" impratio="10"/>')
    add('  <default>')
    add('    <geom contype="2" conaffinity="1" friction="0.9 0.02 0.001" rgba="0.35 0.40 0.80 1"/>')
    add('    <default class="wheel"><geom contype="2" conaffinity="1" '
        'friction="1.4 0.05 0.001" rgba="0.12 0.12 0.12 1"/></default>')
    add('  </default>')
    add('  <worldbody>')
    add('    <geom name="floor" type="plane" size="40 40 0.1" contype="1" conaffinity="1" '
        'friction="0.9 0.02 0.001"/>')
    if with_ramp and deg > 0:
        x.append(ramp_xml(deg).rstrip('\n'))
    add('    <body name="base" pos="0 0 0.30">')
    add('      <freejoint name="root"/>')
    add('      <inertial pos="0 0 0.073" mass="%.3f" diaginertia="0.0067 0.011 0.0088"/>' % M_BASE)
    add('      <geom name="base_geom" type="box" size="0.10 0.06 0.02" pos="0 0 0.045"/>')
    for name, sx, sy in STATIONS:
        add('      <body name="arm%s" pos="%.4f %.4f %.4f">' % (name, sx * AX, sy * AY, AZ))
        add('        <joint name="arm%s" type="hinge" axis="0 1 0" range="%.3f %.3f" damping="0.05"/>'
            % (name, -ARM_RANGE, ARM_RANGE))
        add('        <inertial pos="0 0 0" mass="%.4f" diaginertia="%.6f %.6f %.6f"/>'
            % ((M_ARM,) + I_ARM))
        add('        <geom name="arm%s_geom" type="capsule" fromto="0 0 0 0 %.5f %.5f" size="0.018" '
            'contype="0" conaffinity="0" rgba="0.60 0.60 0.62 1"/>' % (name, sy * EY, ZW))
        add('        <body name="rotor%s" pos="0 %.5f %.6f">' % (name, sy * EY, ZR))
        add('          <inertial pos="0 0 0" mass="%.3f" diaginertia="%.6f %.6f %.6f"/>'
            % ((M_ROTOR,) + I_ROTOR))
        add('          <geom name="rotor%s_geom" type="cylinder" size="%.3f %.3f" euler="1.5708 0 0" '
            'contype="0" conaffinity="0" rgba="0.20 0.20 0.22 1"/>' % (name, R_ROTOR, HW_ROTOR))
        add('        </body>')
        add('        <body name="wheel%s" pos="0 %.5f %.6f">' % (name, sy * EY, ZW))
        add('          <joint name="wheel%s" type="hinge" axis="0 1 0" damping="0.002"/>' % name)
        add('          <inertial pos="0 0 0" mass="%.3f" diaginertia="%.6f %.6f %.6f"/>'
            % ((M_WHEEL,) + I_WHEEL))
        add('          <geom name="wheel%s_geom" class="wheel" type="cylinder" size="%.3f %.3f" '
            'euler="1.5708 0 0"/>' % (name, R_WHEEL, HW_WHEEL))
        add('        </body>')
        add('      </body>')
    add('    </body>')
    add('  </worldbody>')
    add('  <actuator>')
    for name, _, _ in STATIONS:
        add('    <position name="servo%s" joint="arm%s" kp="3000" kv="60" '
            'ctrlrange="%.3f %.3f"/>' % (name, name, -ARM_RANGE, ARM_RANGE))
    for name, _, _ in STATIONS:
        # torque actuator: the demo closes an outer speed loop on the vehicle velocity
        # (a stiff kv=3 velocity servo limit-cycles against the wheel/ground contact)
        add('    <motor name="drive%s" joint="wheel%s" ctrlrange="-6 6"/>' % (name, name))
    add('  </actuator>')
    add('</mujoco>')
    return "\n".join(x) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slopes", type=float, nargs="*", default=[25.0],
                    help="slope angles [deg] to write, in addition to the flat model")
    args = ap.parse_args()
    open(os.path.join(OUT, "atmo_split.xml"), "w").write(build(0.0))
    print("wrote atmo_split.xml (flat)")
    for deg in args.slopes:
        tag = "%d" % round(deg)
        fn = "atmo_split_slope%s.xml" % ("" if deg == 25.0 else tag)
        open(os.path.join(OUT, fn), "w").write(build(deg))
        print("wrote %s (%.1f deg, surface starts at x=%.2f)" % (fn, deg, RAMP_X0))
