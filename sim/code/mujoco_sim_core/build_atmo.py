"""Generate the ATMO MJCF from the official m4.sdf geometry (parameters.py numbers).

Bodies: base + 2 morphing arms (hinge about x, locked by a position servo) + 4 rotors
(thrust applied externally) + 4 wheels (hinge about y, velocity servo -> real rolling).
Emits atmo.xml (flat floor) and atmo_slope.xml (25 deg ramp).
"""
import os
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))

M_BASE, M_ARM, M_ROTOR, M_WHEEL = 2.33, 0.841, 0.021, 0.348
RX, RY = 0.165, 0.13673          # rotor/wheel offset from the arm joint (y in the SDF)
ZR, ZW = 0.069563, 0.034438      # rotor / wheel height above the arm joint
R_WHEEL, HW_WHEEL = 0.127, 0.0285
Y_ARM, Z_ARM = 0.068, 0.094

ARMS = {"L": +1, "R": -1}
STATIONS = {("L", 0): 2, ("L", 1): 1, ("R", 0): 0, ("R", 1): 3}   # ATMO rotor numbering
SX = {("L", 0): +1, ("L", 1): -1, ("R", 0): +1, ("R", 1): -1}


def build(slope_deg=0.0):
    x = []
    add = x.append
    add('<mujoco model="atmo">')
    add('  <compiler angle="radian" autolimits="true"/>')
    add('  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>')
    add('  <default>')
    add('    <geom friction="0.9 0.02 0.001" rgba="0.35 0.4 0.8 1"/>')
    add('    <default class="wheel"><geom friction="1.4 0.05 0.001" rgba="0.12 0.12 0.12 1"/></default>')
    add('  </default>')
    add('  <worldbody>')
    add('    <geom name="floor" type="plane" size="40 40 0.1" contype="1" conaffinity="1"/>')
    if slope_deg > 0:
        a = np.deg2rad(slope_deg)
        cx, half = 3.6, 2.1
        cz = half * np.sin(a) + 0.02
        add('    <geom name="ramp" type="box" size="%.3f 2.5 0.05" pos="%.3f 0 %.3f" euler="0 %.4f 0" '
            'friction="1.2 0.02 0.001" rgba="0.55 0.55 0.6 1" contype="1" conaffinity="1"/>'
            % (half, cx, cz, -a))
    add('    <body name="base" pos="0 0 0.60">')
    add('      <freejoint name="root"/>')
    add('      <inertial pos="0 0 0.073" mass="%.3f" diaginertia="0.0067 0.011 0.0088"/>' % M_BASE)
    add('      <geom name="base_geom" type="box" size="0.10 0.06 0.02" pos="0 0 0.045"/>')
    for side in ("L", "R"):
        sy = ARMS[side]
        add('      <body name="arm%s" pos="0 %.5f %.5f">' % (side, sy * Y_ARM, Z_ARM))
        add('        <joint name="arm%s" type="hinge" axis="1 0 0" range="-1.65 1.65" damping="0.05"/>' % side)
        add('        <inertial pos="0 0 0" mass="%.3f" diaginertia="0.00329 0.01284 0.01519"/>' % M_ARM)
        add('        <geom type="capsule" fromto="0 0 0 %.4f %.4f %.4f" size="0.018" contype="0" conaffinity="0" '
            'rgba="0.6 0.6 0.6 1"/>' % (sy * 0.55 * RX, sy * 0.55 * RY, 0.0))
        for k in (0, 1):
            n = STATIONS[(side, k)]
            px = SX[(side, k)] * RX
            py = sy * RY
            add('        <body name="rotor%d" pos="%.5f %.5f %.6f">' % (n, px, py, ZR))
            add('          <inertial pos="0 0 0" mass="%.3f" diaginertia="0.000022 0.000022 0.000043"/>' % M_ROTOR)
            add('          <geom name="rotor%d_geom" type="cylinder" size="0.055 0.008" euler="1.5708 0 0" '
                'mass="%.3f" contype="0" conaffinity="0" rgba="0.2 0.2 0.2 1"/>' % (n, M_ROTOR))
            add('        </body>')
            add('        <body name="wheel%d" pos="%.5f %.5f %.6f">' % (n, px, py, ZW))
            add('          <joint name="wheel%d" type="hinge" axis="0 1 0" damping="0.002"/>' % n)
            add('          <inertial pos="0 0 0" mass="%.3f" diaginertia="0.00243 0.00469 0.00243"/>' % M_WHEEL)
            add('          <geom name="wheel%d_geom" class="wheel" type="cylinder" size="%.3f %.3f" '
                'euler="1.5708 0 0" mass="%.3f"/>' % (n, R_WHEEL, HW_WHEEL, M_WHEEL))
            add('        </body>')
        add('      </body>')
    add('    </body>')
    add('  </worldbody>')
    add('  <actuator>')
    add('    <position name="servoL" joint="armL" kp="3000" kv="60" ctrlrange="-1.65 1.65"/>')
    add('    <position name="servoR" joint="armR" kp="3000" kv="60" ctrlrange="-1.65 1.65"/>')
    for n in range(4):
        add('    <velocity name="drive%d" joint="wheel%d" kv="3" ctrlrange="-25 25"/>' % (n, n))
    add('  </actuator>')
    add('</mujoco>')
    return "\n".join(x) + "\n"


if __name__ == "__main__":
    open(os.path.join(OUT, "atmo.xml"), "w").write(build(0.0))
    open(os.path.join(OUT, "atmo_slope.xml"), "w").write(build(25.0))
    print("wrote atmo.xml (flat) and atmo_slope.xml (25 deg)")
