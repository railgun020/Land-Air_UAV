"""Render the final ATMO behaviour film: full flight + split slope climb.

The physics trajectories in out/demo_flight.npz and out/demo_split.npz are never
re-run here.  This script only loads their qpos arrays into a visual-only MJCF
(atmo_showcase_slope.xml, same joint layout and qpos order), renders with EGL,
draws a PIL HUD and encodes H.264 with ffmpeg.

Usage
    MUJOCO_GL=egl ~/项目/机器人/atmo_simv/bin/python record_showcase.py
    ... --preview 900            # one 1080p frame, no video
    ... --only flight --max-frames 60
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from record import resample, encode, probe  # noqa: E402
from view_split import fit_framebuffer, close_renderer  # noqa: E402

OUT = os.path.join(HERE, "out")
VID = os.path.join(OUT, "videos")
FRAMES = os.environ.get("ATMO_SHOWCASE_TMP", "/home/zy/data/zy-data/atmo_showcase_frames")

# ------------------------------------------------------------------ palette
BG = (8, 13, 24)
INK = (238, 244, 255)
DIM = (154, 170, 194)
CYAN = (99, 224, 255)
BLUE = (61, 139, 255)
ORANGE = (255, 154, 60)
GREEN = (115, 230, 166)
RED = (255, 104, 112)

FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_M = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def font(path, size):
    return ImageFont.truetype(path, size)


def rounded(draw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text(draw, xy, s, f=None, fill=INK, anchor=None, font=None):
    if font is not None:
        f = font
    draw.text(xy, s, font=f, fill=fill, anchor=anchor)


def ease(a):
    a = min(max(float(a), 0.0), 1.0)
    return a * a * (3.0 - 2.0 * a)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], float)


def rotz_quat(a):
    return np.array([math.cos(a / 2.0), 0.0, 0.0, math.sin(a / 2.0)])


# ------------------------------------------------------------------ data
def time_grid(t, fps):
    t = np.asarray(t, float)
    dur = float(t[-1] - t[0])
    n = int(np.ceil(dur * fps - 1e-9)) + 1
    return t[0] + np.arange(n, dtype=float) / float(fps), dur


def interp_signal(t, y, grid, is_int=False):
    y = np.asarray(y)
    if y.ndim == 1:
        out = np.interp(grid, t, y.astype(float))
    else:
        out = np.stack([np.interp(grid, t, y[:, k].astype(float)) for k in range(y.shape[1])], axis=1)
    return out.astype(int) if is_int else out


def nearest_phase(t, phase, grid):
    idx = np.searchsorted(t, grid, side="right") - 1
    idx = np.clip(idx, 0, len(t) - 1)
    return np.asarray(phase)[idx]


def load_clip(npz, model, fps):
    z = np.load(os.path.expanduser(npz))
    qpos, _ = resample(z["qpos"], z["t"], model, fps, "time")
    grid, dur = time_grid(z["t"], fps)
    n = min(len(qpos), len(grid))
    p_raw = z["p"] if "p" in z.files else z["qpos"][:, :3]
    v_raw = z["v"] if "v" in z.files else z["qvel"][:, :3]
    T_raw = z["T"] if "T" in z.files else np.zeros(len(z["t"]))
    out = {
        "qpos": qpos[:n], "t": grid[:n], "duration": float(n / fps),
        "phase": nearest_phase(z["t"], z["phase"], grid[:n]),
        "p": interp_signal(z["t"], p_raw, grid[:n]),
        "v": interp_signal(z["t"], v_raw, grid[:n]),
        "pitch": interp_signal(z["t"], z["pitch"], grid[:n]),
        "T": interp_signal(z["t"], T_raw, grid[:n]),
        "npz": z,
    }
    if "load" in z.files:
        out["load"] = interp_signal(z["t"], z["load"], grid[:n])
        out["u"] = interp_signal(z["t"], z["u"], grid[:n])
        out["n_r"] = interp_signal(z["t"], z["n_r"], grid[:n])
        out["n_f"] = interp_signal(z["t"], z["n_f"], grid[:n])
        out["ang_fr"] = interp_signal(z["t"], z["ang_fr"], grid[:n])
        out["vx"] = interp_signal(z["t"], z["vx"], grid[:n])
    return out


# ------------------------------------------------------------------ camera / model
def setup_model(name):
    path = name if os.path.isabs(name) else os.path.join(HERE, name)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    # subdued wheels, readable front/rear language: blue = front, orange = rear
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith("wheel"):
            m.geom_rgba[g] = (0.075, 0.080, 0.090, 1.0)
        elif nm == "base_geom":
            m.geom_rgba[g] = (0.88, 0.90, 0.94, 1.0)
        elif nm.startswith("rotor"):
            m.geom_rgba[g] = ((0.20, 0.47, 0.98, 1.0) if nm[5:7] in ("FL", "FR")
                              else (0.98, 0.48, 0.10, 1.0))
        elif nm.startswith("arm"):
            m.geom_rgba[g] = ((0.26, 0.52, 0.90, 1.0) if nm[3:5] in ("FL", "FR")
                              else (0.92, 0.48, 0.12, 1.0))
    rotor_ids = []
    base_quats = []
    for tag in ("FL", "FR", "RL", "RR"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "rotor%s_geom" % tag)
        rotor_ids.append(g)
        base_quats.append(m.geom_quat[g].copy())
    return m, d, rotor_ids, base_quats


def camera_for(kind, p, phase, t):
    if kind == "flight":
        if phase in ("drive", "brake", "drive2"):
            dist, elev, az = 1.72, -12.0, 24.0
        elif phase == "takeoff":
            dist, elev, az = 1.85, -17.0, 30.0
        elif phase == "land":
            dist, elev, az = 1.85, -10.0, 62.0
        elif phase == "settle":
            dist, elev, az = 1.65, -12.0, 55.0
        else:
            dist, elev, az = 2.05, -16.0, 28.0
        look = np.array([p[0], 0.62 * p[1], max(p[2], 0.24)])
    else:
        dist, elev, az = 2.20, -15.0, 45.0
        look = np.array([p[0], 0.0, max(p[2], 0.26)])
    return dist, elev, az, look


def smooth_cam(prev, target, dt, tau=0.35):
    if prev is None:
        return {k: np.array(v, float) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
                for k, v in target.items()}
    a = 1.0 - math.exp(-dt / tau)
    out = {}
    for k, v in target.items():
        out[k] = (np.asarray(prev[k], float) + a * (np.asarray(v, float) - np.asarray(prev[k], float))).tolist() \
            if isinstance(v, (list, tuple, np.ndarray)) else float(prev[k] + a * (v - prev[k]))
    return out


# ------------------------------------------------------------------ HUD
PHASE_ZH = {
    "drive": ("地面行驶", "DRIVE"),
    "brake": ("制动", "BRAKE"),
    "takeoff": ("垂直起飞", "TAKE-OFF"),
    "hover1": ("空中悬停", "HOVER"),
    "outbound": ("前飞巡航", "CRUISE"),
    "hover2": ("远端悬停", "HOVER"),
    "return": ("返航", "RETURN"),
    "hover3": ("进场悬停", "APPROACH"),
    "land": ("精准着陆", "LANDING"),
    "settle": ("触地稳定", "TOUCHDOWN"),
    "drive2": ("着陆后行驶", "DRIVE"),
    "approach": ("坡脚接近", "APPROACH"),
    "morph": ("四臂变形", "MORPH"),
    "trim": ("姿态配平", "TRIM"),
    "climb": ("协调爬升", "CLIMB"),
    "hold": ("坡面驻停", "HOLD"),
}

CHAPTERS = {
    "flight": ("01", "完整飞行", "FULL FLIGHT ENVELOPE"),
    "split": ("02", "四臂分裂", "SPLIT-MODE SLOPE CLIMB"),
}


def make_gradient(w, h, top=230, bot=300):
    a = np.zeros(h, float)
    ys = np.arange(top)
    a[:top] = (1.0 - ys / max(top - 1, 1)) ** 1.4 * 215
    ys = np.arange(bot)
    a[h - bot:] = np.maximum(a[h - bot:], (ys / max(bot - 1, 1)) ** 1.35 * 220)
    arr = np.zeros((h, w, 4), np.uint8)
    arr[:, :, 0] = 4
    arr[:, :, 1] = 8
    arr[:, :, 2] = 16
    arr[:, :, 3] = a[:, None].astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def overlay_common(img, chapter, phase, t, clip_t, duration, f_top, f_title, f_phase,
                   f_label, f_value, f_small, grad):
    base = Image.fromarray(img).convert("RGBA")
    base = Image.alpha_composite(base, grad)
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    W, H = base.size

    # top left brand
    d.rectangle([54, 44, 60, 118], fill=CYAN)
    text(d, (82, 40), "ATMO", font=f_title, fill=INK)
    text(d, (82, 88), "陆空两模态无人机 · 行为演示", font=f_label, fill=DIM)
    # chapter pill
    cnum, czh, cen = CHAPTERS[chapter]
    pill = (W - 420, 42, W - 48, 112)
    rounded(d, pill, 16, (7, 14, 26, 205), (80, 112, 150, 120), 1)
    text(d, (W - 394, 52), "%s / %s" % (cnum, cen), font=f_small, fill=CYAN)
    text(d, (W - 394, 75), czh, font=f_phase, fill=INK)

    # phase label bottom of top-left block
    zh, en = PHASE_ZH.get(str(phase), (str(phase), str(phase).upper()))
    rounded(d, (68, 142, 430, 190), 12, (6, 12, 23, 195), (80, 112, 150, 95), 1)
    text(d, (86, 151), "●  %s   %s" % (zh, en), font=f_phase, fill=INK)

    # bottom telemetry panel
    py0, py1 = H - 230, H - 80
    rounded(d, (48, py0, 748, py1), 18, (6, 12, 23, 205), (66, 92, 124, 130), 1)
    text(d, (74, py0 + 14), "实时遥测  /  TELEMETRY", font=f_small, fill=CYAN)

    # timeline
    x0, x1, yy = 78, W - 78, H - 36
    d.line([x0, yy, x1, yy], fill=(65, 83, 107, 200), width=2)
    frac = 0.0 if duration <= 0 else min(max(t / duration, 0.0), 1.0)
    d.line([x0, yy, x0 + (x1 - x0) * frac, yy], fill=CYAN, width=3)
    cx = x0 + (x1 - x0) * frac
    d.ellipse([cx - 6, yy - 6, cx + 6, yy + 6], fill=INK)
    text(d, (x0, H - 64), "00:00", font=f_small, fill=DIM)
    text(d, (x1, H - 64), "%05.1fs" % duration, font=f_small, fill=DIM, anchor="ra")

    # legend right
    lx = W - 442
    rounded(d, (lx, py0, W - 48, py1), 18, (6, 12, 23, 190), (66, 92, 124, 110), 1)
    d.rectangle([lx + 24, py0 + 22, lx + 36, py0 + 34], fill=BLUE)
    text(d, (lx + 48, py0 + 14), "前臂 / 前旋翼", font=f_small, fill=INK)
    d.rectangle([lx + 24, py0 + 60, lx + 36, py0 + 72], fill=ORANGE)
    text(d, (lx + 48, py0 + 52), "后臂 / 后旋翼", font=f_small, fill=INK)
    text(d, (lx + 24, py0 + 105), "MuJoCo 3.16 · 1 kHz 物理 · 50 Hz 控制", font=f_small, fill=DIM)

    base = Image.alpha_composite(base, ov)
    return base


def draw_flight_hud(base, c, i, t, f_top, f_label, f_value, f_small):
    d = ImageDraw.Draw(base)
    p, v = c["p"][i], c["v"][i]
    alt = p[2]
    spd = float(np.linalg.norm(v))
    pitch = c["pitch"][i]
    T = c["T"][i]
    # 2x2 metrics inside left panel
    x, y = 74, 850 + 44
    vals = [
        ("高度 / ALT", "%5.2f m" % alt),
        ("速度 / SPD", "%5.2f m/s" % spd),
        ("俯仰 / PITCH", "%+5.1f°" % pitch),
        ("总推力 / THRUST", "%5.1f N" % T),
    ]
    for k, (lab, val) in enumerate(vals):
        xx = x + (k % 2) * 330
        yy = y + (k // 2) * 54
        text(d, (xx, yy), lab, font=f_small, fill=DIM)
        text(d, (xx, yy + 18), val, font=f_value, fill=INK)


def draw_split_hud(base, c, i, t, f_top, f_label, f_value, f_small):
    d = ImageDraw.Draw(base)
    p = c["p"][i]
    speed = c["vx"][i]
    pitch = c["pitch"][i]
    nr = c["n_r"][i]
    nf = c["n_f"][i]
    ang = c["ang_fr"][i]
    load = c["load"][i]
    vals = [
        ("坡面速度 / VX", "%5.2f m/s" % speed),
        ("俯仰 / PITCH", "%+5.1f°" % pitch),
        ("前轮载荷 / FRONT", "%5.1f N" % nf),
        ("后轮载荷 / REAR", "%5.1f N" % nr),
    ]
    x, y = 74, 1080 - 230 + 48
    for k, (lab, val) in enumerate(vals):
        xx = x + (k % 2) * 330
        yy = y + (k // 2) * 54
        text(d, (xx, yy), lab, font=f_small, fill=DIM)
        text(d, (xx, yy + 18), val, font=f_value, fill=INK)
    # axis + contact status pill, below the chapter card (out of the legend)
    bx, by = 1920 - 560, 126
    rounded(d, (bx, by, 1920 - 48, by + 78), 14, (6, 12, 23, 205), (66, 92, 124, 120), 1)
    text(d, (bx + 20, by + 10), "前后推力轴  %.1f°" % ang, font=f_value, fill=CYAN)
    text(d, (bx + 20, by + 48), "四轮接地", font=f_small, fill=DIM)
    for k in range(4):
        col = GREEN if load[k] > 1.0 else (90, 100, 116)
        d.ellipse([bx + 112 + k * 24, by + 49, bx + 124 + k * 24, by + 61], fill=col)


def phase_banner(base, phase, t_phase, f_big, f_small):
    if t_phase > 2.2:
        return base
    a = ease(t_phase / 0.35) * (1.0 - ease((t_phase - 1.55) / 0.65))
    if a <= 0.01:
        return base
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    zh, en = PHASE_ZH.get(str(phase), (str(phase), ""))
    x, y = 78, 292
    d.rectangle([x - 14, y - 8, x - 6, y + 70], fill=(*CYAN, int(255 * a)))
    text(d, (x, y - 10), zh, font=f_big, fill=(*INK, int(255 * a)))
    text(d, (x + 4, y + 58), en, font=f_small, fill=(*DIM, int(235 * a)))
    return Image.alpha_composite(base, ov)


# ------------------------------------------------------------------ rendering
def render_clip(c, model, kind, outdir, fps, size, quality, max_frames=0, preview=-1):
    W, H = size
    m, d, rotor_ids, base_quats = setup_model(model)
    fit_framebuffer(m, W, H)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 28.0, -14.0, 2.0
    from PIL import Image as _I
    grad = make_gradient(W, H)
    fb = font(FONT_B, 40)
    ft = font(FONT_B, 34)
    fph = font(FONT_M, 26)
    flab = font(FONT_M, 18)
    fval = font(FONT_B, 28)
    fsmall = font(FONT_M, 15)
    fbig = font(FONT_B, 54)
    n = len(c["qpos"])
    if max_frames:
        n = min(n, max_frames)
    os.makedirs(outdir, exist_ok=True)
    cam_state = None
    spin = 0.0
    dt = 1.0 / fps
    t_prev = -1
    phase_prev = None
    phase_start_t = 0.0
    for i in range(n):
        d.qpos[:] = c["qpos"][i]
        mujoco.mj_forward(m, d)
        # spin the rotor meshes (visual-only geoms; physics untouched)
        T = float(c["T"][i]) if kind == "flight" else float(np.mean(c["u"][i]) * 4 * 28.15)
        omega = 0.0 if T < 2.0 else (28.0 + 0.45 * T)
        spin += omega * dt
        for g, qb in zip(rotor_ids, base_quats):
            m.geom_quat[g] = quat_mul(rotz_quat(spin), qb)
        # camera target
        p = c["p"][i]
        ph = str(c["phase"][i])
        dist, elev, az, look = camera_for(kind, p, ph, c["t"][i])
        target = {"distance": dist, "elevation": elev, "azimuth": az, "look": look}
        cam_state = smooth_cam(cam_state, target, dt, tau=0.30)
        cam.distance = float(cam_state["distance"])
        cam.elevation = float(cam_state["elevation"])
        cam.azimuth = float(cam_state["azimuth"])
        cam.lookat[:] = cam_state["look"]
        r.update_scene(d, cam)
        img = r.render()
        base = overlay_common(img, kind, ph, c["t"][i], c["t"][i], c["duration"],
                              fb, ft, fph, flab, fval, fsmall, grad)
        if kind == "flight":
            draw_flight_hud(base, c, i, c["t"][i], fb, flab, fval, fsmall)
        else:
            draw_split_hud(base, c, i, c["t"][i], fb, flab, fval, fsmall)
        if ph != phase_prev:
            phase_prev = ph
            phase_start_t = c["t"][i]
        base = phase_banner(base, ph, c["t"][i] - phase_start_t, fbig, fsmall)
        pth = os.path.join(outdir, "f_%05d.jpg" % i)
        base.convert("RGB").save(pth, quality=quality, subsampling=1)
        if i % 100 == 0:
            print("[showcase] %s %d/%d t=%.1fs" % (kind, i, n, c["t"][i]), flush=True)
    close_renderer(r)
    return n


def make_title(path, W, H, seconds, fps, kind="title"):
    n = int(seconds * fps)
    outdir = os.path.join(FRAMES, os.path.basename(path) + "_frames")
    os.makedirs(outdir, exist_ok=True)
    f1 = font(FONT_B, 152)
    f2 = font(FONT_M, 44)
    f3 = font(FONT_M, 22)
    f4 = font(FONT_B, 24)
    f5 = font(FONT_M, 18)
    for i in range(n):
        a = ease(i / (fps * 0.7)) * (1.0 - ease((i - (n - fps * 0.55)) / (fps * 0.55)))
        base = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(base)
        # faint grid
        for x in range(0, W, 80):
            d.line([x, 0, x, H], fill=(14, 23, 38), width=1)
        for y in range(0, H, 80):
            d.line([0, y, W, y], fill=(14, 23, 38), width=1)
        # radial glow
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        for rr, aa in [(760, 20), (560, 25), (360, 30)]:
            gd.ellipse([W // 2 - rr, 200 - rr, W // 2 + rr, 200 + rr + 300], fill=(20, 120, 160, aa))
        base = Image.alpha_composite(base.convert("RGBA"), glow)
        d = ImageDraw.Draw(base)
        if kind == "title":
            text(d, (W // 2, 210), "ATMO", font=f1, fill=INK, anchor="ma")
            d.line([W // 2 - 280, 410, W // 2 + 280, 410], fill=(*CYAN, int(255 * a)), width=3)
            text(d, (W // 2, 445), "陆空两模态无人机", font=f2, fill=INK, anchor="ma")
            text(d, (W // 2, 512), "完整飞行 · 四臂分裂 · 物理级行为演示", font=f3, fill=DIM, anchor="ma")
            # chips
            chips = ["垂直起飞", "前飞巡航", "精准着陆", "坡面爬升"]
            cw = 190
            x0 = W // 2 - (cw * 4 + 18 * 3) // 2
            for k, s in enumerate(chips):
                x = x0 + k * (cw + 18)
                rounded(d, (x, 630, x + cw, 684), 10, (10, 24, 40, 200), (*CYAN, 90), 1)
                text(d, (x + cw // 2, 646), s, font=f4, fill=CYAN, anchor="ma")
            text(d, (W // 2, 780), "MuJoCo 3.16  ·  1 kHz 物理  ·  50 Hz 控制  ·  1920×1080 / 30 fps", font=f5, fill=DIM, anchor="ma")
        elif kind == "chapter":
            # big chapter number on the left, explanation on the right
            text(d, (250, 300), "02", font=font(FONT_B, 260), fill=(*CYAN, int(240 * a)), anchor="ma")
            d.rectangle([390, 250, 396, 600], fill=(*CYAN, int(210 * a)))
            text(d, (450, 270), "四臂分裂", font=font(FONT_B, 92), fill=INK)
            text(d, (454, 378), "SPLIT-MODE SLOPE CLIMB", font=f3, fill=DIM)
            text(d, (454, 440), "前臂折向坡面  ·  后推力保持竖直  ·  前后推力轴 90°", font=font(FONT_M, 27), fill=INK)
            bullets = ["四独立臂吸收机身俯仰", "载荷分配闭环", "25° 坡面爬升"]
            for k, b in enumerate(bullets):
                y = 520 + k * 54
                d.ellipse([456, y + 10, 466, y + 20], fill=CYAN)
                text(d, (482, y), b, font=f3, fill=DIM)
            text(d, (454, 720), "CHAPTER 02  /  坡面接触行为", font=f5, fill=CYAN)
        else:
            text(d, (W // 2, 190), "行为 DEMO", font=f2, fill=CYAN, anchor="ma")
            text(d, (W // 2, 262), "完整飞行 + 四臂分裂爬坡", font=font(FONT_B, 72), fill=INK, anchor="ma")
            d.line([W // 2 - 360, 375, W // 2 + 360, 375], fill=(*CYAN, int(220 * a)), width=2)
            stats = [("27.3 s", "连续飞行"), ("2.40 m", "最大高度"), ("6.1°", "最大俯仰"), ("89.99°", "推力轴夹角")]
            for k, (v, lab) in enumerate(stats):
                x = 300 + k * 330
                rounded(d, (x, 455, x + 280, 590), 16, (8, 18, 32, 210), (60, 96, 130, 120), 1)
                text(d, (x + 140, 475), v, font=font(FONT_B, 46), fill=CYAN, anchor="ma")
                text(d, (x + 140, 540), lab, font=f3, fill=DIM, anchor="ma")
            text(d, (W // 2, 680), "ATMO  ·  MuJoCo 物理闭环  ·  2026-10-21", font=f5, fill=DIM, anchor="ma")
        # fade
        alpha = 0.20 + 0.80 * a
        base = Image.blend(Image.new("RGBA", (W, H), (0, 0, 0, 255)), base, alpha)
        base.convert("RGB").save(os.path.join(outdir, "f_%05d.jpg" % i), quality=92)
    return outdir, n


def encode_frames(frame_dir, out, fps, n, crf=17):
    return encode(frame_dir, out, fps, n, crf=crf, preset="slow")


def concat_mp4(paths, out):
    lst = os.path.join(OUT, "_concat.txt")
    with open(lst, "w") as f:
        for p in paths:
            f.write("file '%s'\n" % os.path.abspath(p).replace("'", "'\\''"))
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
           "-safe", "0", "-i", lst, "-c:v", "libx264", "-preset", "slow", "-crf", "17",
           "-pix_fmt", "yuv420p", "-r", "30", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", default=os.path.join(OUT, "demo_flight.npz"))
    ap.add_argument("--split", default=os.path.join(OUT, "demo_split.npz"))
    ap.add_argument("--out", default=os.path.join(VID, "atmo_behavior_demo.mp4"))
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--only", choices=["flight", "split"], default="")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--preview", type=int, default=-1)
    ap.add_argument("--keep-frames", action="store_true")
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.lower().split("x"))
    os.makedirs(VID, exist_ok=True)

    model = os.path.join(HERE, "atmo_showcase_slope.xml")
    if a.preview >= 0:
        c = load_clip(a.flight, mujoco.MjModel.from_xml_path(model), a.fps)
        # quick single-frame path
        m, d, rotor_ids, base_quats = setup_model(model)
        d.qpos[:] = c["qpos"][min(a.preview, len(c["qpos"]) - 1)]
        mujoco.mj_forward(m, d)
        fit_framebuffer(m, W, H)
        r = mujoco.Renderer(m, H, W)
        cam = mujoco.MjvCamera()
        p = d.qpos[:3]
        cam.lookat[:] = [p[0], 0.62 * p[1], max(p[2], 0.24)]
        cam.distance, cam.azimuth, cam.elevation = 2.05, 28.0, -16.0
        r.update_scene(d, cam)
        img = r.render()
        Image.fromarray(img).save(os.path.join(OUT, "showcase_preview.jpg"), quality=94)
        close_renderer(r)
        print("preview ->", os.path.join(OUT, "showcase_preview.jpg"))
        return

    clips = []
    if a.only != "split":
        print("[showcase] loading flight clip", flush=True)
        c = load_clip(a.flight, mujoco.MjModel.from_xml_path(model), a.fps)
        d0 = os.path.join(FRAMES, "flight")
        n = render_clip(c, model, "flight", d0, a.fps, (W, H), a.quality, a.max_frames)
        p = encode_frames(d0, os.path.join(VID, "_ch1.mp4"), a.fps, n, a.crf)
        clips.append(p)
        if not a.keep_frames:
            shutil.rmtree(d0, ignore_errors=True)
    if a.only != "flight":
        print("[showcase] loading split clip", flush=True)
        c2 = load_clip(a.split, mujoco.MjModel.from_xml_path(model), a.fps)
        d1 = os.path.join(FRAMES, "split")
        n2 = render_clip(c2, model, "split", d1, a.fps, (W, H), a.quality, a.max_frames)
        p2 = encode_frames(d1, os.path.join(VID, "_ch2.mp4"), a.fps, n2, a.crf)
        clips.append(p2)
        if not a.keep_frames:
            shutil.rmtree(d1, ignore_errors=True)
    if a.only:
        print("segment ->", clips[0])
        return

    # title / end cards
    td, nt = make_title(os.path.join(VID, "_title.mp4"), W, H, 3.4, a.fps, "title")
    tn = encode_frames(td, os.path.join(VID, "_title.mp4"), a.fps, nt, a.crf)
    ed, ne = make_title(os.path.join(VID, "_end.mp4"), W, H, 3.6, a.fps, "end")
    en = encode_frames(ed, os.path.join(VID, "_end.mp4"), a.fps, ne, a.crf)
    cd, nc = make_title(os.path.join(VID, "_chapter.mp4"), W, H, 2.6, a.fps, "chapter")
    cn = encode_frames(cd, os.path.join(VID, "_chapter.mp4"), a.fps, nc, a.crf)

    final = os.path.join(VID, "atmo_behavior_demo.mp4")
    concat_mp4([os.path.join(VID, "_title.mp4"), os.path.join(VID, "_ch1.mp4"),
                os.path.join(VID, "_chapter.mp4"), os.path.join(VID, "_ch2.mp4"),
                os.path.join(VID, "_end.mp4")], final)
    print("[showcase] DONE", final, probe(final), flush=True)


if __name__ == "__main__":
    main()
