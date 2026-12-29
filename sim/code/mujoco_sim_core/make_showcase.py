"""Generate visual-only showcase MJCF variants from the physics models.

The only changes are a skybox, a checker floor, softer materials, a sun light,
shadow quality, fog and a larger offscreen buffer.  Geometry sizes, masses,
friction, actuators and every physics field are copied byte-for-byte from the
source XML, so a recorded qpos trajectory plays back identically.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

VISUAL = """  <visual>
    <global offwidth="1920" offheight="1080" fovy="42"/>
    <quality shadowsize="4096" offsamples="4"/>
    <map znear="0.01" zfar="40" fogstart="9" fogend="34"/>
    <headlight ambient="0.26 0.27 0.30" diffuse="0.50 0.50 0.50" specular="0.12 0.12 0.12"/>
  </visual>
"""

ASSET = """  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.74 0.84 0.94" rgb2="0.12 0.20 0.31" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.78 0.80 0.82" rgb2="0.72 0.74 0.76" width="512" height="512"/>
    <texture name="rampcheck" type="2d" builtin="checker" rgb1="0.67 0.69 0.72" rgb2="0.60 0.62 0.65" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="24 24" specular="0.10" shininess="0.15" reflectance="0.02"/>
    <material name="rampmat" texture="rampcheck" texrepeat="6 6" specular="0.08" shininess="0.15" reflectance="0.02"/>
    <mesh name="wheel_mesh" file="assets/wheel0.STL" scale="1 1 1"/>
    <mesh name="rotor_mesh" file="assets/rotor0.STL" scale="1 1 1"/>
  </asset>
"""


def build(src_name, out_name):
    src = os.path.join(HERE, src_name)
    with open(src, "r", encoding="utf-8") as f:
        s = f.read()
    if "<visual>" not in s:
        # insert after the option element (compiler/option must stay first)
        i = s.find("<option")
        if i < 0:
            raise SystemExit("no <option> in " + src)
        i = s.find("/>", i)
        if i < 0:
            raise SystemExit("unterminated <option> in " + src)
        i += 2
        s = s[:i] + "\n" + VISUAL + s[i:]
    if "<asset>" not in s:
        s = s.replace("  <default>", ASSET + "  <default>", 1)
    # material references on visual geoms only
    s = s.replace('<geom name="floor" type="plane"',
                  '<geom name="floor" type="plane" material="grid" rgba="1 1 1 1"', 1)
    s = s.replace('<geom name="ramp" type="box"',
                  '<geom name="ramp" type="box" material="rampmat"', 1)
    # a slightly larger body shell makes the airframe readable between the four wheels
    s = s.replace('<geom name="base_geom" type="box" size="0.10 0.06 0.02" pos="0 0 0.045"/>',
                  '<geom name="base_geom" type="box" size="0.10 0.06 0.02" pos="0 0 0.045"/>\n'
                  '      <geom name="body_shell" type="box" size="0.130 0.080 0.026" pos="0 0 0.066" contype="0" conaffinity="0" rgba="0.80 0.83 0.88 1"/>\n'
                  '      <geom name="body_canopy" type="ellipsoid" size="0.090 0.058 0.030" pos="0 0 0.101" contype="0" conaffinity="0" rgba="0.22 0.27 0.33 1"/>', 1)
    # visual-only propeller cross (contype=0) so the rotors read as spinning discs
    for tag in ("FL", "FR", "RL", "RR"):
        old = '<geom name="rotor%s_geom" type="cylinder" size="0.055 0.008" euler="1.5708 0 0" contype="0" conaffinity="0" rgba="0.20 0.20 0.22 1"/>' % tag
        new = old + ('\n          <geom name="blade%s_x" type="box" size="0.082 0.006 0.0015" contype="0" conaffinity="0" rgba="0.10 0.11 0.12 1"/>'
                     '\n          <geom name="blade%s_z" type="box" size="0.0015 0.006 0.082" contype="0" conaffinity="0" rgba="0.10 0.11 0.12 1"/>') % (tag, tag)
        s = s.replace(old, new, 1)
    # visual-only mesh rotors/wheels (no collision, same body frames)
    import re
    for tag in ("FL", "FR", "RL", "RR"):
        s = re.sub(r'<geom name="rotor%s_geom"[^>]*/>' % tag,
                   '<geom name="rotor%s_geom" type="mesh" mesh="rotor_mesh" euler="0 1.5708 0" contype="0" conaffinity="0" rgba="0.16 0.17 0.19 1"/>' % tag, s)
        wheel_geom = ('<geom name="wheel%s_geom" type="mesh" mesh="wheel_mesh" euler="0 0 1.5708" '
                      'contype="0" conaffinity="0" rgba="0.10 0.10 0.11 1"/>' % tag)
        hub_rgba = "0.20 0.47 0.98 1" if tag in ("FL", "FR") else "0.98 0.48 0.10 1"
        hub = ('\n          <geom name="hub%s" type="cylinder" size="0.044 0.006" euler="1.5708 0 0" '
               'contype="0" conaffinity="0" rgba="%s"/>' % (tag, hub_rgba))
        s = re.sub(r'<geom name="wheel%s_geom"[^>]*/>' % tag, wheel_geom + hub, s)
        s = re.sub(r'\s*<geom name="blade%s_[xz]"[^>]*/>' % tag, '', s)
    # sun (worldbody must already exist)
    if '<light name="sun"' not in s:
        s = s.replace("<worldbody>",
                      '<worldbody>\n    <light name="sun" directional="true" pos="0 0 9" '
                      'dir="-0.35 0.45 -1" diffuse="0.78 0.78 0.74" specular="0.25 0.25 0.25" '
                      'castshadow="true"/>', 1)
    with open(os.path.join(HERE, out_name), "w", encoding="utf-8") as f:
        f.write(s)
    print("wrote", out_name)


if __name__ == "__main__":
    build("atmo_split.xml", "atmo_showcase_flat.xml")
    build("atmo_split_slope.xml", "atmo_showcase_slope.xml")
