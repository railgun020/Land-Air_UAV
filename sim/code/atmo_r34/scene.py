"""R34 MuJoCo scene builder with process-level MjModel cache and gravity-rotation proxy.

Read-only reuse of R9/R11 assets with 24 m wall_0.
SHA-256 verification of R9 ZIP and HW2.json runs once per process.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import threading
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "deliverables/r11/hw2/physics/HW2.json"
_SNAP_BYTES = SNAP.read_bytes()
HW = json.loads(_SNAP_BYTES)
CONFIG_SHA = sha256(_SNAP_BYTES).hexdigest()
SOURCE = ROOT / "deliverables/r9/props/1215_R9_1170-3.zip"
DIGEST = "bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537"
STATIONS = ("14", "136", "245", "354")  # FL, FR, RR, RL

WALL_ORIGIN = np.array([4.0, 0.0, 0.0], dtype=float)
PROXY_WALL_ORIGIN = np.array([4.0, 0.0, 2.0], dtype=float)
WALL_HALF_LEN = 12.0  # 24 m total length along slope
WALL_HALF_WIDTH = 3.0
WALL_HALF_THICK = 0.05

DEFAULTS = dict(
    mass_scale=1.0,
    inertia_scale=1.0,
    thrust_scale=1.0,
    friction_scale=1.0,
    delay_s=0.0,
    fault_at_s=None,
    fault_rotor=0,
    fault_efficiency=1.0,
    wheels_off=False,
    props_off=False,
    profile=HW["id"],
    camera_fovy=65.0,
    battery_allowance=1.0,
    **HW["variables"],
)

_CACHE_LOCK = threading.Lock()
_VERIFIED_ARCHIVE: tuple[bytes, dict[str, bytes]] | None = None
_MODEL_CACHE: dict[tuple, tuple[mj.MjModel, str]] = {}
_MAX_CACHE_SIZE = 24


def _load_verified_assets() -> tuple[bytes, dict[str, bytes]]:
    global _VERIFIED_ARCHIVE
    if _VERIFIED_ARCHIVE is not None:
        return _VERIFIED_ARCHIVE
    with _CACHE_LOCK:
        if _VERIFIED_ARCHIVE is None:
            raw_zip = SOURCE.read_bytes()
            if sha256(raw_zip).hexdigest() != DIGEST:
                raise ValueError("wrong archive digest")
            if sha256(SNAP.read_bytes()).hexdigest() != CONFIG_SHA:
                raise ValueError("HW2.json digest mismatch")
            with ZipFile(SOURCE) as z:
                xml_bytes = z.read("model.xml")
                xml = ET.fromstring(xml_bytes)
                assets = {g.get("file"): z.read(g.get("file")) for g in xml.findall("asset/mesh")}
            _VERIFIED_ARCHIVE = (xml_bytes, assets)
    return _VERIFIED_ARCHIVE


def wall_frame(theta_deg: float, gravity_proxy: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (T, N, center, ry) for wall_0.

    When gravity_proxy=True, wall_0 is a fixed horizontal plate at z=2.0 m
    (T=[1,0,0], N=[0,0,1], ry=0) and gravity is rotated to [-g*sin(theta), 0, -g*cos(theta)].
    """
    th_deg = float(theta_deg)
    if not (0.0 < th_deg < 90.0):
        raise ValueError(f"theta_deg must be in (0, 90), got {theta_deg}")
    if gravity_proxy:
        T = np.array([1.0, 0.0, 0.0], dtype=float)
        N = np.array([0.0, 0.0, 1.0], dtype=float)
        center = PROXY_WALL_ORIGIN + WALL_HALF_LEN * T - WALL_HALF_THICK * N
        return T, N, center, 0.0
    th = math.radians(th_deg)
    T = np.array([math.cos(th), 0.0, math.sin(th)], dtype=float)
    N = np.array([-math.sin(th), 0.0, math.cos(th)], dtype=float)
    center = WALL_ORIGIN + WALL_HALF_LEN * T - WALL_HALF_THICK * N
    ry = -th
    return T, N, center, ry


def rotated_gravity(theta_deg: float, g: float = 9.81) -> np.ndarray:
    """Gravity vector in horizontal proxy frame equivalent to inclined wall at theta_deg."""
    th = math.radians(float(theta_deg))
    return np.array([-g * math.sin(th), 0.0, -g * math.cos(th)], dtype=float)


def _reweight(xml: ET.Element, name: str, points: list[tuple[float, list[float]]]) -> None:
    node = xml.find(f".//body[@name='{name}']/inertial")
    if node is None:
        raise ValueError(f"missing inertial node for {name}")
    m = float(node.get("mass"))
    c = np.array(list(map(float, node.get("pos").split())))
    a, b, e, xy, xz, yz = map(float, node.get("fullinertia").split())
    I = np.array([[a, xy, xz], [xy, b, yz], [xz, yz, e]])

    def shift(v: np.ndarray) -> np.ndarray:
        return (v @ v) * np.eye(3) - v[:, None] * v[None, :]

    I += m * shift(c)
    mc = m * c
    for dm, pos in points:
        p_arr = np.array(pos, dtype=float)
        if p_arr.shape != (3,) or not np.isfinite(p_arr).all():
            raise ValueError("mass position")
        I += dm * shift(p_arr)
        mc += dm * p_arr
        m += dm
    c = mc / m
    I -= m * shift(c)
    node.attrib.update(
        mass=str(m),
        pos=" ".join(map(str, c)),
        fullinertia=" ".join(map(str, [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])),
    )


def _configure_scene(root: ET.Element, theta_deg: float, params: dict, gravity_proxy: bool) -> None:
    world = root.find("worldbody")
    base = world.find("body[@name='base']")
    ground = world.find("geom[@name='floor']")
    assets = root.find("asset")
    if base is None or ground is None or assets is None or root.find(".//camera") is not None:
        raise ValueError("missing R9 nodes or duplicate camera")
    if root.find("visual") is not None:
        raise ValueError("unexpected existing visual configuration")
    fovy = float(params.get("camera_fovy", 65.0))
    if not 30.0 <= fovy <= 110.0:
        raise ValueError("camera_fovy outside [30,110] deg")

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="320", offheight="240")
    ET.SubElement(visual, "quality", offsamples="2", shadowsize="1024")
    ET.SubElement(visual, "map", znear=".0002", zfar="10")
    ET.SubElement(visual, "headlight", ambient=".46 .46 .46", diffuse=".38 .38 .38", specular=".05 .05 .05")
    ET.SubElement(assets, "texture", type="skybox", builtin="gradient", rgb1=".28 .51 .73", rgb2=".81 .88 .94", width="128", height="768")
    ET.SubElement(world, "light", pos="0 0 10", dir=".25 .3 -1", directional="true", castshadow="false", diffuse=".42 .42 .39")
    ET.SubElement(base, "camera", name="onboard", mode="fixed", pos=".18 0 .12", xyaxes="0 -1 0 .207912 0 .978148", fovy=str(fovy))
    ET.SubElement(base, "camera", name="external", mode="track", pos="-1.8 -1.9 .85", xyaxes=".725953 -.687745 0 .212435 .224237 .951099", fovy="47")

    ground.set("rgba", ".29 .31 .34 1")
    for i, y in enumerate((-1.2, 1.2)):
        ET.SubElement(world, "geom", name=f"paint_edge_{i}", type="box", pos=f"30 {y} .001", size="50 .045 .001", rgba=".88 .88 .83 1", contype="0", conaffinity="0")
    for n in range(-5, 31):
        ET.SubElement(world, "geom", name=f"paint_mid_{n}", type="box", pos=f"{2*n} 0 .001", size=".4 .025 .001", rgba=".93 .72 .22 1", contype="0", conaffinity="0")

    _, _, center, ry = wall_frame(theta_deg, gravity_proxy=gravity_proxy)
    ET.SubElement(
        world,
        "geom",
        name="wall_0",
        type="box",
        pos=f"{center[0]:.9f} {center[1]:.9f} {center[2]:.9f}",
        size=f"{WALL_HALF_LEN:g} {WALL_HALF_WIDTH:g} {WALL_HALF_THICK:g}",
        euler=f"0 {ry:.9f} 0",
        rgba=".51 .61 .69 1",
        contype="1",
        conaffinity="2",
        friction="1 .005 .0001",
        solref=".008 1",
        solimp=".9 .95 .001",
        priority="0",
    )


def _params_cache_key(theta_deg: float, params: dict, gravity_proxy: bool) -> tuple:
    norm = tuple(
        sorted(
            (k, tuple(v) if isinstance(v, list) else v)
            for k, v in params.items()
        )
    )
    return (bool(gravity_proxy), 0.0 if gravity_proxy else round(float(theta_deg), 6), norm)


def build_model(
    theta_deg: float,
    params: dict | None = None,
    gravity_proxy: bool = False,
    use_cache: bool = True,
) -> tuple[mj.MjModel, str]:
    """Verify R9/HW2 assets (cached once/process) and compile/fetch an MjModel.

    NOTE: When gravity_proxy=True, the returned MjModel has a horizontal wall_0
    and rotated opt.gravity is set on a shallow-safe copy or directly updated
    by the caller (ClimbPlant always updates data.model.opt.gravity).
    """
    p = {**DEFAULTS, **(params or {})}
    if p.keys() - DEFAULTS.keys():
        raise ValueError(f"unknown params: {p.keys() - DEFAULTS.keys()}")
    if p["profile"] != HW["id"]:
        raise ValueError("unsupported HW2 profile")

    key = _params_cache_key(theta_deg, p, gravity_proxy)
    if use_cache:
        with _CACHE_LOCK:
            hit = _MODEL_CACHE.get(key)
        if hit is not None:
            model, sha = hit
            if gravity_proxy:
                model.opt.gravity[:] = rotated_gravity(theta_deg)
            return model, sha

    xml_bytes, assets = _load_verified_assets()
    xml = ET.fromstring(xml_bytes)

    for g in xml.findall("worldbody/body//geom"):
        if g.get("type") == "mesh" and not g.get("name", "").startswith("wheel_"):
            g.attrib.update(contype="2", conaffinity="1")

    frac = p["battery_allowance"]
    if not 0.0 <= frac <= 1.0:
        raise ValueError("battery_allowance")
    _reweight(
        xml,
        "base",
        [
            (-0.60 * frac, [0.04, 0.0, -0.01]),
            (-0.20 * frac, [-0.09, 0.0, -0.01]),
            (0.75, p["flight_pos_m"]),
            (p["ground_mass_kg"], p["ground_pos_m"]),
            (p["payload_kg"], [0.0, 0.0, 0.04]),
        ],
    )
    for s in STATIONS:
        at = xml.find(f".//body[@name='prop_{s}']").get("pos")
        _reweight(xml, "swing_" + s, [(0.200 - 0.180, list(map(float, at.split())))])
    for ac in xml.find("actuator"):
        kind = ac.get("name").split("_")[0]
        if kind == "prop":
            ac.attrib.update(kv=".009", ctrlrange="-1600 1600", forcerange="-.868 .868")
        elif kind == "tilt":
            ac.attrib.update(kp="180", kv="7.5", forcerange="-6 6")
        elif kind == "swing":
            ac.attrib.update(kp="65", kv="4", forcerange="-1.56 1.56")
        elif kind == "wheel":
            ac.attrib.update(ctrlrange="-6.042 6.042", forcerange="-.278 .278")

    _configure_scene(xml, theta_deg, p, gravity_proxy=gravity_proxy)
    text = ET.tostring(xml, encoding="unicode")
    model = mj.MjModel.from_xml_string(text, assets)
    assert model.nu == 16 and model.nq == 27
    assert abs(model.opt.timestep * 24.0 - 0.02) < 1e-10
    expected_mass = 6.7308 - 0.8 * frac + p["ground_mass_kg"] + p["payload_kg"]
    assert abs(model.body_mass.sum() - expected_mass) < 1e-6
    model.body_mass[:] *= p.get("mass_scale", 1.0)
    model.body_inertia[:] *= p.get("inertia_scale", 1.0)
    model.geom_friction[:, 0] *= p.get("friction_scale", 1.0)
    if gravity_proxy:
        model.opt.gravity[:] = rotated_gravity(theta_deg)
    mj.mj_setConst(model, mj.MjData(model))
    sha = sha256(text.encode()).hexdigest()

    if use_cache:
        with _CACHE_LOCK:
            if len(_MODEL_CACHE) >= _MAX_CACHE_SIZE:
                _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
            _MODEL_CACHE[key] = (model, sha)
    return model, sha


def clear_model_cache() -> None:
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
