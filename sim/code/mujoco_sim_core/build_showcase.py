"""Build presentation-only MJCF variants (physics untouched).

The original split MJCFs have no sky, no textured floor and no cast shadows, so
EGL frames look like a grey void.  This script injects only visual assets into
a copy: skybox gradient, checker floor material, a sun light, and a larger
offscreen framebuffer.  Geometry, inertials, joints, actuators and contact
parameters are copied byte-for-byte.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))

VISUAL = '''  <visual>
    <global offwidth="1920" offheight="1080" fovy="42"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.26 0.27 0.30" diffuse="0.52 0.53 0.55" specular="0.10 0.10 0.10"/>
    <map znear="0.01" zfar="60" fogstart="7" fogend="38" fogcolor="0.72 0.79 0.88"/>
  </visual>
'''

ASSET = '''  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.62 0.76 0.90" rgb2="0.13 0.24 0.40" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.78 0.79 0.80" rgb2="0.66 0.68 0.70" width="512" height="512" texrepeat="24 24" texuniform="true"/>
    <material name="grid" texture="grid" texrepeat="24 24" reflectance="0.06"/>
    <material name="rampmat" rgba="0.56 0.58 0.62 1" specular="0.28" shininess="0.45" reflectance="0.05"/>
    <material name="rubber" rgba="0.075 0.08 0.09 1" specular="0.12" shininess="0.25"/>
  </asset>
'''

LIGHT = '''    <light name="sun" pos="2 -3 8" dir="-0.25 0.35 -1" directional="true"
           diffuse="0.78 0.78 0.76" specular="0.25 0.25 0.24" castshadow="true"/>
'''


def build(src, dst):
    s = open(os.path.join(HERE, src), encoding="utf-8").read()
    # insert visual after <option .../> (schema order: option, visual, asset, default)
    i = s.index("  <option")
    j = s.index("/>", i) + 2
    s = s[:j] + "\n" + VISUAL + s[j:]
    s = s.replace("  <default>", ASSET + "  <default>", 1)
    s = s.replace("  <worldbody>", "  <worldbody>\n" + LIGHT, 1)
    # materials on floor and ramp (visual only)
    s = s.replace('<geom name="floor" type="plane" size="40 40 0.1"',
                  '<geom name="floor" type="plane" size="40 40 0.1" material="grid"', 1)
    if '<geom name="ramp"' in s:
        s = s.replace('<geom name="ramp"', '<geom name="ramp" material="rampmat"', 1)
    # wheel geoms use a cleaner rubber material (same contact class, same shape)
    s = s.replace('class="wheel" type="cylinder"', 'class="wheel" material="rubber" type="cylinder"')
    open(os.path.join(HERE, dst), "w", encoding="utf-8").write(s)
    print("wrote", dst, len(s), "bytes")


if __name__ == "__main__":
    build("atmo_split.xml", "atmo_showcase.xml")
    build("atmo_split_slope.xml", "atmo_showcase25.xml")
