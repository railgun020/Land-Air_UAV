"""R36 serial cell-by-cell native MuJoCo 2x2 verification video recorder.

Strictly read-only w.r.t. atmo_r35/, deliverables/r35_plan_e/, and all simulation code.
All outputs live under deliverables/r36/videos/; temp intermediates strictly in
/dev/shm/r36_vid_tmp/ and removed in try/finally.

Produces:
  - deliverables/r36/videos/r36_track_a_dyn_avoid_2x2.mp4  (1280x720, 15 fps, H.264 yuv420p)
  - deliverables/r36/videos/r36_track_b_rl_harsh_2x2.mp4   (1280x720, 15 fps, H.264 yuv420p)
  - deliverables/r36/videos/frames/                        (keyframe PNGs + 2x2 contact sheets)
  - deliverables/r36/videos/video_report.json              (audit_plan C1/C2/C3 compliant report)

Memory safety:
  - Single MjModel resident at a time (~2.75 GiB RSS), gc.collect() between panels.
  - OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1.
  - Direct rawvideo pipe into ffmpeg per panel (no giant PNG pile in /dev/shm).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import gc
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atmo_r11.hw2.physics import SIDE
from atmo_r35.dr.config import sample_dr_params
from atmo_r35.multiscene.builder import build_multiscene_xml
from atmo_r35.scene import STATIONS
from atmo_r36.dyn_avoid.run_eval import (
    apply_replay_frame,
    build_render_model_and_data,
    load_case_trajectory,
    run_episode as run_track_a_episode,
)
from atmo_r36.dyn_avoid.scenes import ROBOT_RADIUS_M, build_dyn_scene_xml

VIDEO_DIR = ROOT / "deliverables/r36/videos"
FRAMES_DIR = VIDEO_DIR / "frames"
TMP_DIR = Path("/dev/shm/r36_vid_tmp")
REPORT_JSON = VIDEO_DIR / "video_report.json"

TRACK_A_MP4 = VIDEO_DIR / "r36_track_a_dyn_avoid_2x2.mp4"
TRACK_B_MP4 = VIDEO_DIR / "r36_track_b_rl_harsh_2x2.mp4"

PANEL_W = 640
PANEL_H = 360
GRID_W = PANEL_W * 2  # 1280
GRID_H = PANEL_H * 2  # 720
FPS = 15
FPS_STR = "15/1"
END_HOLD_S = 0.60

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

TRACK_A_PANELS: list[dict[str, Any]] = [
    dict(
        idx=0,
        position="top_left",
        case_id="corridor_weave__nominal__baseline_stop_wait__s3600",
        label="baseline_stop_wait",
        role="Ground Agile | Stop & Wait",
        accent=(225, 82, 74),
    ),
    dict(
        idx=1,
        position="top_right",
        case_id="corridor_weave__nominal__orca_vel__s3600",
        label="orca_vel",
        role="Ground Agile | ORCA Vel-Obstacle",
        accent=(235, 138, 62),
    ),
    dict(
        idx=2,
        position="bottom_left",
        case_id="corridor_weave__nominal__cbf_pred__s3600",
        label="cbf_pred",
        role="Ground Agile | Predictive CBF",
        accent=(230, 178, 56),
    ),
    dict(
        idx=3,
        position="bottom_right",
        case_id="corridor_weave__nominal__amphib_over_cbf__s3600",
        label="amphib_over_cbf",
        role="Amphibious Ext | Over-Top CBF",
        accent=(48, 206, 118),
    ),
]

TRACK_B_PANELS: list[dict[str, Any]] = [
    dict(
        idx=0,
        position="top_left",
        method="r35_raw",
        label="r35_raw (R35 Baseline)",
        role="Raw Jetson+STM32 | 12.8V cliff",
        accent=(225, 76, 68),
    ),
    dict(
        idx=1,
        position="top_right",
        method="hysteresis_tuned",
        label="hysteresis_tuned",
        role="Hysteresis FSM | Native STM32",
        accent=(235, 138, 58),
    ),
    dict(
        idx=2,
        position="bottom_left",
        method="smoothbus_fsm",
        label="smoothbus_fsm",
        role="Hysteresis + SmoothBus Soft-Start",
        accent=(72, 168, 240),
    ),
    dict(
        idx=3,
        position="bottom_right",
        method="residual_ppo",
        label="residual_ppo (10 Hz RL)",
        role="SmoothBus + Residual PPO Policy",
        accent=(48, 210, 120),
    ),
]


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "title": ImageFont.truetype(FONT_SANS_BOLD, 16),
        "badge": ImageFont.truetype(FONT_SANS_BOLD, 13),
        "sub": ImageFont.truetype(FONT_SANS, 12),
        "hud": ImageFont.truetype(FONT_MONO, 12),
        "hud_b": ImageFont.truetype(FONT_MONO_BOLD, 12),
        "tag": ImageFont.truetype(FONT_SANS_BOLD, 14),
    }


def _euler_zyx_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """Inverse of atmo_r34.plant._euler_from_mat (ZYX yaw-pitch-roll intrinsic)."""
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qw, qx, qy, qz


def _ensure_visual_settings(xml_root: ET.Element, width: int, height: int, offsamples: int = 2) -> None:
    vis = xml_root.find("visual")
    if vis is None:
        vis = ET.SubElement(xml_root, "visual")
    gl = vis.find("global")
    if gl is None:
        gl = ET.SubElement(vis, "global")
    gl.set("offwidth", str(int(width)))
    gl.set("offheight", str(int(height)))
    qual = vis.find("quality")
    if qual is None:
        qual = ET.SubElement(vis, "quality")
    qual.set("offsamples", str(int(offsamples)))
    qual.set("shadowsize", "2048")
    vmap = vis.find("map")
    if vmap is None:
        vmap = ET.SubElement(vis, "map")
    vmap.set("znear", "0.05")
    vmap.set("zfar", "32")
    head = vis.find("headlight")
    if head is None:
        head = ET.SubElement(vis, "headlight")
    head.set("ambient", "0.54 0.56 0.58")
    head.set("diffuse", "0.46 0.46 0.44")
    head.set("specular", "0.08 0.08 0.08")

    assets = xml_root.find("asset")
    if assets is not None and not any(t.get("type") == "skybox" for t in assets.findall("texture")):
        ET.SubElement(
            assets,
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1="0.26 0.48 0.72",
            rgb2="0.80 0.87 0.94",
            width="128",
            height="512",
        )
    world = xml_root.find("worldbody")
    if world is not None and world.find("light") is None:
        ET.SubElement(
            world,
            "light",
            pos="4 -3 11",
            dir="0.22 0.30 -1",
            directional="true",
            castshadow="true",
            diffuse="0.55 0.55 0.50",
        )
        ET.SubElement(
            world,
            "light",
            pos="8 4 8",
            dir="-0.25 -0.35 -0.9",
            directional="true",
            castshadow="false",
            diffuse="0.24 0.27 0.32",
        )


def _open_panel_encoder(out_mp4: Path, width: int, height: int, fps_str: str) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", fps_str,
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-threads", "2",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _close_encoder(proc: subprocess.Popen, out_mp4: Path) -> None:
    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg panel encode failed for {out_mp4} (rc={rc})")


def _stack_2x2_adaptive(
    panel_mp4s: list[Path],
    out_mp4: Path,
    *,
    init_crf: int = 26,
    target_max_mib: float = 2.35,
    max_attempts: int = 5,
) -> tuple[int, int]:
    """Stack 4 panel MP4s into a 1280x720 2x2 MP4 via ffmpeg xstack with adaptive CRF."""
    assert len(panel_mp4s) == 4
    used_crf = int(init_crf)
    size_bytes = 0
    for attempt in range(max_attempts):
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(panel_mp4s[0]),
            "-i", str(panel_mp4s[1]),
            "-i", str(panel_mp4s[2]),
            "-i", str(panel_mp4s[3]),
            "-filter_complex",
            "[0:v][1:v][2:v][3:v]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]",
            "-map", "[v]",
            "-an",
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", str(used_crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-threads", "2",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
        size_bytes = int(out_mp4.stat().st_size)
        mib = size_bytes / (1024.0 * 1024.0)
        print(
            f"[xstack] {out_mp4.name} attempt={attempt+1} crf={used_crf} size={size_bytes} B ({mib:.3f} MiB)",
            flush=True,
        )
        if mib <= target_max_mib or used_crf >= 33:
            break
        used_crf = min(33, used_crf + 2)
    return size_bytes, used_crf


def _ffprobe_info(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    raw = json.loads(res.stdout)
    vstream = next(s for s in raw["streams"] if s.get("codec_type") == "video")
    fmt = raw["format"]
    size_bytes = int(path.stat().st_size)
    return dict(
        path=str(path.relative_to(ROOT)),
        bytes=size_bytes,
        mib=round(size_bytes / (1024.0 * 1024.0), 4),
        sha256=_sha256_file(path),
        codec_name=vstream.get("codec_name"),
        pix_fmt=vstream.get("pix_fmt"),
        width=int(vstream.get("width", 0)),
        height=int(vstream.get("height", 0)),
        r_frame_rate=vstream.get("r_frame_rate"),
        avg_frame_rate=vstream.get("avg_frame_rate"),
        nb_frames=int(vstream.get("nb_frames", 0)),
        duration_s=round(float(fmt.get("duration", vstream.get("duration", 0.0))), 4),
        bit_rate_kbps=round(float(fmt.get("bit_rate", 0.0)) / 1000.0, 2),
    )


def _find_nearest_row_idx(times: np.ndarray, t_query: float) -> int:
    if t_query <= times[0]:
        return 0
    if t_query >= times[-1]:
        return len(times) - 1
    i = int(np.searchsorted(times, t_query, side="left"))
    if i <= 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if (times[i] - t_query) <= (t_query - times[i - 1]) else (i - 1)


def _track_a_clearances(row: dict[str, str], spec) -> float:
    """Approximate 3D obstacle clearance consistent with MuJoCo capsule/cylinder height."""
    rx, ry, rz = float(row["x"]), float(row["y"]), float(row["z"])
    min_c = 1e9
    for i, obs in enumerate(spec.obstacles):
        ox, oy = float(row[f"obs{i}_x"]), float(row[f"obs{i}_y"])
        d_xy = math.hypot(rx - ox, ry - oy) - (ROBOT_RADIUS_M + obs.radius_m)
        # Robot bottom sits ~0.16 m below CoM in flight; obstacle cylinder top is obs.height_m
        dz = max(0.0, (rz - 0.16) - obs.height_m)
        c = math.hypot(max(0.0, d_xy), dz) if (d_xy >= 0.0 or dz > 0.0) else d_xy
        if c < min_c:
            min_c = c
    return min_c


def _draw_track_a_hud(
    rgb: np.ndarray,
    panel: dict[str, Any],
    row: dict[str, str],
    summary: dict[str, Any],
    t_display: float,
    clr_now: float,
    clr_min_so_far: float,
    ended: bool,
    fonts: dict[str, ImageFont.FreeTypeFont],
) -> np.ndarray:
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    mode = row["mode"]
    x, y, z = float(row["x"]), float(row["y"]), float(row["z"])
    goal_x = 9.40
    is_pass = bool(summary["success"])
    is_coll = bool(summary["collision"]) or int(row.get("obs_coll_flag", "0")) > 0

    # Top bar
    d.rectangle([0, 0, PANEL_W, 42], fill=(10, 15, 25, 212))
    d.rectangle([0, 0, 5, 42], fill=(*panel["accent"], 255))
    d.text((13, 4), panel["label"], font=fonts["title"], fill=(244, 248, 252, 255))
    d.text((13, 24), panel["role"], font=fonts["sub"], fill=(190, 206, 224, 255))

    if ended:
        if is_pass:
            btxt, bcol = "PASS", (24, 158, 78, 242)
        elif is_coll:
            btxt, bcol = "COLLISION", (204, 46, 42, 242)
        else:
            btxt, bcol = str(summary["outcome"]).upper()[:10], (196, 128, 32, 242)
    else:
        if int(row.get("obs_coll_flag", "0")) > 0:
            btxt, bcol = "COLLISION", (204, 46, 42, 242)
        elif mode.startswith("AMPHIB"):
            btxt, bcol = "AIR OVER", (18, 152, 186, 238)
        else:
            btxt, bcol = "RUN", (40, 108, 182, 232)
    bw = 96 if len(btxt) >= 7 else 66
    d.rounded_rectangle([PANEL_W - bw - 8, 9, PANEL_W - 8, 33], radius=4, fill=bcol)
    d.text((PANEL_W - bw / 2 - 8, 21), btxt, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="mm")

    if ended:
        tag = f"PASS  clr_min={summary['min_clearance_m']:+.3f}m  t={summary['time_to_goal_s']:.2f}s" if is_pass else f"ENDED: COLLISION  clr_min={summary['min_clearance_m']:+.3f}m"
        tbg = (22, 146, 72, 228) if is_pass else (190, 46, 40, 228)
        tw = d.textlength(tag, font=fonts["badge"])
        d.rounded_rectangle([12, 49, min(PANEL_W - 12, 12 + tw + 20), 74], radius=4, fill=tbg)
        d.text((22, 61.5), tag, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="lm")

    # Progress bar + bottom HUD
    frac = max(0.0, min(1.0, (x - 0.80) / (goal_x - 0.80)))
    d.rectangle([0, PANEL_H - 44, PANEL_W, PANEL_H - 40], fill=(48, 58, 72, 235))
    bar_col = (52, 216, 122, 255) if is_pass else ((238, 78, 72, 255) if (ended or is_coll) else (92, 168, 250, 255))
    d.rectangle([0, PANEL_H - 44, int(PANEL_W * frac), PANEL_H - 40], fill=bar_col)

    d.rectangle([0, PANEL_H - 40, PANEL_W, PANEL_H], fill=(10, 15, 25, 222))
    l1 = f"t={t_display:5.2f}s  mode={mode:<14s}  pos=({x:4.2f}, {y:+5.2f}, {z:4.2f})m"
    # Note: for amphibious flight overhead, xy-projected clr can be negative while z > obs_height
    if z > 1.35:
        clr_txt = f"OVER-TOP z={z:4.2f}m | 3D clr_min={summary['min_clearance_m']:+.3f}m"
        clr_col = (102, 240, 160, 255)
    elif is_pass and ended:
        clr_txt = f"clr={clr_now:+6.3f}m  clr_min={summary['min_clearance_m']:+6.3f}m  V={float(row['flight_V']):5.2f}V"
        clr_col = (102, 240, 160, 255)
    else:
        clr_txt = f"clr={clr_now:+6.3f}m  clr_min={clr_min_so_far:+6.3f}m  V={float(row['flight_V']):5.2f}V"
        clr_col = (255, 114, 110, 255) if clr_min_so_far < 0.0 else (188, 224, 248, 255)
    d.text((10, PANEL_H - 36), l1, font=fonts["hud"], fill=(242, 246, 252, 255))
    d.text((10, PANEL_H - 19), clr_txt, font=fonts["hud_b"], fill=clr_col)

    d.rectangle([0, 0, PANEL_W - 1, PANEL_H - 1], outline=(72, 86, 104, 255), width=2)
    return np.asarray(Image.alpha_composite(img, ov).convert("RGB"))


def _build_track_a_render_model_translucent_near_wall(
    scene_id: str,
    seed: int,
    difficulty: str,
) -> tuple[mj.MjModel, mj.MjData, Any, str]:
    """Same-source Track A render model; makes only the near-side wall visually translucent.

    Zero physics/geometry/position edits; only visual alpha on `corridor_wall_0` so the
    3/4 side-rear camera never loses sight of the robot or weaving obstacles.
    """
    xml_text, assets, xml_sha, spec = build_dyn_scene_xml(
        scene_id, seed=seed, difficulty=difficulty,
        for_render=True, offwidth=PANEL_W, offheight=PANEL_H, offsamples=2,
    )
    root = ET.fromstring(xml_text)
    world = root.find("worldbody")
    assert world is not None
    # Near wall (y < 0, seen from camera azimuth=+34 deg on -y side): low translucent glass curb
    w0 = world.find("geom[@name='corridor_wall_0']")
    if w0 is not None:
        w0.set("rgba", "0.48 0.64 0.80 0.14")
    # Thin visual-only top & bottom edge guide lines for near wall so corridor width stays obvious
    x_mid = 0.5 * (spec.corridor_x_min_m + spec.corridor_x_max_m)
    x_half = 0.5 * (spec.corridor_x_max_m - spec.corridor_x_min_m)
    ET.SubElement(
        world, "geom",
        name="vis_near_wall_base",
        type="box",
        pos=f"{x_mid:.3f} {-(spec.corridor_half_width_m + 0.08):.3f} 0.025",
        size=f"{x_half:.3f} 0.085 0.025",
        rgba="0.34 0.44 0.56 0.90",
        contype="0", conaffinity="0",
    )
    w1 = world.find("geom[@name='corridor_wall_1']")
    if w1 is not None:
        w1.set("rgba", "0.42 0.48 0.56 0.96")
    # Visual-only height ruler / goal pylons at corridor end (contype=0 conaffinity=0)
    for tag, yp in (("l", spec.corridor_half_width_m), ("r", -spec.corridor_half_width_m)):
        ET.SubElement(
            world, "geom",
            name=f"vis_goal_pylon_{tag}",
            type="cylinder",
            pos=f"{spec.goal_x_m:.3f} {yp:.3f} 0.70",
            size="0.045 0.70",
            rgba="0.16 0.90 0.46 0.92",
            contype="0", conaffinity="0",
        )
    # Brighter floor grid tint (visual only)
    fl = world.find("geom[@name='floor']")
    if fl is not None:
        fl.set("rgba", "0.31 0.34 0.38 1")
    _ensure_visual_settings(root, PANEL_W, PANEL_H, offsamples=2)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data, spec, xml_sha


def _render_track_a() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=== Rendering Track A (corridor_weave, nominal, s3600) ===", flush=True)

    # Pre-read metadata only (small text) to align timeline length
    panel_meta = []
    max_t = 0.0
    for p in TRACK_A_PANELS:
        run_dir = ROOT / "deliverables/r36/dyn_avoid/runs" / p["case_id"]
        s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        max_t = max(max_t, float(s["t_end_s"]))
        panel_meta.append((p, s, run_dir / "raw.csv.gz"))

    total_dur_s = max_t + END_HOLD_S
    n_frames = int(round(total_dur_s * FPS))
    print(f"Track A timeline: max_t={max_t:.2f}s, total={total_dur_s:.2f}s, frames={n_frames} @ {FPS}fps", flush=True)

    fonts = _load_fonts()
    panel_mp4s: list[Path] = []
    panels_report: list[dict[str, Any]] = []

    for p, s, raw_gz in panel_meta:
        pt0 = time.perf_counter()
        rows, summary = load_case_trajectory(p["case_id"])
        times = np.array([float(r["t_s"]) for r in rows], dtype=float)
        # Precompute running min clearance (for amphibious panels, use true summary min once past flyover)
        model, data, spec, xml_sha = _build_track_a_render_model_translucent_near_wall(
            summary["scene_id"], int(summary["seed"]), summary["difficulty"]
        )
        clr_running = []
        best = 1e9
        for r in rows:
            c_eff = _track_a_clearances(r, spec)
            if c_eff < best:
                best = c_eff
            clr_running.append((c_eff, best))

        ren = mj.Renderer(model, height=PANEL_H, width=PANEL_W)
        cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        # azimuth=+34 deg places camera at (-x, -y) looking toward (+x, +y): robot runs left-to-right,
        # near wall corridor_wall_0 is translucent so robot & all dynamic obstacles are 100% unobstructed!
        cam.azimuth = 34.0
        cam.elevation = -28.0
        cam.distance = 4.90

        out_p = TMP_DIR / f"ta_p{p['idx']}.mp4"
        proc = _open_panel_encoder(out_p, PANEL_W, PANEL_H, FPS_STR)

        lx, ly, lz, ldist = float(rows[0]["x"]) + 1.35, 0.0, 0.35, 4.90
        alpha_lpf = 1.0 - math.exp(-(1.0 / FPS) / 0.22)

        try:
            for fi in range(n_frames):
                t_q = fi / FPS
                ended = t_q > float(times[-1]) + 1e-6
                ri = _find_nearest_row_idx(times, t_q)
                row = rows[ri]
                apply_replay_frame(model, data, row, spec)

                rx, ry, rz = float(row["x"]), float(row["y"]), float(row["z"])
                # Smoothly frame robot + oncoming corridor ahead; pull back smoothly when climbing over-top
                alt_excess = max(0.0, rz - 0.28)
                tx = rx + 1.45 - 0.25 * min(1.0, alt_excess)
                ty = 0.22 * ry
                tz = 0.32 + 0.55 * alt_excess
                tdist = 4.90 + 0.95 * min(1.5, alt_excess)
                if fi == 0:
                    lx, ly, lz, ldist = tx, ty, tz, tdist
                else:
                    lx += alpha_lpf * (tx - lx)
                    ly += alpha_lpf * (ty - ly)
                    lz += alpha_lpf * (tz - lz)
                    ldist += alpha_lpf * (tdist - ldist)

                cam.lookat[:] = [lx, ly, lz]
                cam.distance = ldist
                cam.azimuth = 34.0
                cam.elevation = -28.0 if alt_excess < 0.25 else -21.0

                ren.update_scene(data, camera=cam)
                rgb = ren.render()
                c_now, c_min = clr_running[ri]
                frame = _draw_track_a_hud(
                    rgb, p, row, summary,
                    t_display=float(row["t_s"]),
                    clr_now=c_now, clr_min_so_far=c_min,
                    ended=ended, fonts=fonts,
                )
                assert proc.stdin is not None
                proc.stdin.write(frame.tobytes())
        finally:
            _close_encoder(proc, out_p)
            ren.close()
            del ren, model, data, rows
            gc.collect()

        dt_p = time.perf_counter() - pt0
        print(f"  [Track A] panel {p['idx']} ({p['label']}) done in {dt_p:.2f}s", flush=True)
        panel_mp4s.append(out_p)
        panels_report.append(dict(
            position=p["position"],
            case_id=p["case_id"],
            algo=p["label"],
            outcome=summary["outcome"],
            success=bool(summary["success"]),
            min_clearance_m=summary["min_clearance_m"],
            t_end_s=summary["t_end_s"],
            time_to_goal_s=summary["time_to_goal_s"],
            raw_csv_gz=str(raw_gz.relative_to(ROOT)),
            raw_csv_gz_sha256=_sha256_file(raw_gz),
            summary_json_sha256=_sha256_file(raw_gz.parent / "summary.json"),
            source_xml_sha256=summary["xml_sha256"],
            render_xml_sha256=xml_sha,
            render_wall_s=round(dt_p, 2),
        ))

    size_bytes, used_crf = _stack_2x2_adaptive(panel_mp4s, TRACK_A_MP4, init_crf=26, target_max_mib=2.35)
    for mp4 in panel_mp4s:
        mp4.unlink(missing_ok=True)
    info = _ffprobe_info(TRACK_A_MP4)
    total_wall = time.perf_counter() - t0
    print(f"=== Track A complete: {info['mib']:.3f} MiB, {info['duration_s']:.2f}s, wall={total_wall:.2f}s ===", flush=True)
    return dict(
        title="Track A — Corridor Weave Dynamic Avoidance (nominal, s3600)",
        output=info,
        crf=used_crf,
        fps=FPS,
        playback_speed=1.0,
        render_wall_s=round(total_wall, 2),
        panels=panels_report,
    )


def _build_track_b_render_model(scene: str = "ditch", seed: int = 3500, level: str = "harsh") -> tuple[mj.MjModel, mj.MjData, str]:
    dr = sample_dr_params(level, seed=seed, scene=scene, jetson_hz=50, stm32_hz=300)
    xml_text, assets, xml_sha, _ = build_multiscene_xml(scene, dr=dr, theta_deg=8.0)
    root = ET.fromstring(xml_text)
    world = root.find("worldbody")
    assert world is not None

    def _vis_box(name: str, pos: str, size: str, rgba: str, euler: str = "0 0 0") -> None:
        ET.SubElement(
            world, "geom", name=name, type="box", pos=pos, size=size,
            euler=euler, rgba=rgba, contype="0", conaffinity="0",
        )

    # Meter ticks + start/goal + red corridor bounds (|y| = 1.5 m) — visual only!
    for xm in range(0, 12):
        rgba = "0.92 0.94 0.97 0.72"
        _vis_box(f"vis_tick_{xm}", f"{xm:.2f} 0.0 0.002", "0.016 1.50 0.001", rgba)
        _vis_box(f"vis_post_l_{xm}", f"{xm:.2f} 1.52 0.07", "0.016 0.016 0.07", rgba)
        _vis_box(f"vis_post_r_{xm}", f"{xm:.2f} -1.52 0.07", "0.016 0.016 0.07", rgba)

    # Center dashed line
    for xm in range(0, 11):
        _vis_box(f"vis_ctr_{xm}", f"{xm + 0.5:.2f} 0.0 0.0025", "0.24 0.020 0.001", "0.96 0.80 0.22 0.78")

    # Corridor lateral limit red lines (|y| = 1.50 m, exact R35/R36 in_corridor threshold)
    for tag, yp in (("l", 1.50), ("r", -1.50)):
        _vis_box(f"vis_corr_{tag}", f"5.5 {yp:.2f} 0.003", "6.2 0.028 0.001", "0.92 0.24 0.20 0.90")

    # Start amber line (x=0.8) and Goal green line + gate pylons (x=9.8)
    _vis_box("vis_start", "0.80 0.0 0.0035", "0.028 1.52 0.001", "0.98 0.72 0.16 0.95")
    _vis_box("vis_goal", "9.80 0.0 0.0035", "0.042 1.60 0.002", "0.16 0.92 0.44 0.95")
    for tag, yp in (("l", 1.56), ("r", -1.56)):
        _vis_box(f"vis_goal_pyl_{tag}", f"9.80 {yp:.2f} 0.65", "0.042 0.042 0.65", "0.16 0.92 0.44 0.92")

    # Ditch gap warning stripes on platform edges (x=5.0 and x=6.2 at z=0.402)
    for tag, xp in (("l", 4.97), ("r", 6.23)):
        _vis_box(f"vis_ditch_edge_{tag}", f"{xp:.2f} 0.0 0.402", "0.032 2.0 0.002", "0.98 0.76 0.12 0.95")

    fl = world.find("geom[@name='floor']")
    if fl is not None:
        fl.set("rgba", "0.33 0.36 0.40 1")
    # Remove noisy distant moire on flat plane by replacing procedural checker material with clean matte
    assets_el = root.find("asset")
    if assets_el is not None:
        for mat in assets_el.findall("material"):
            if mat.get("name") in ("groundplane", "floor", "grid"):
                mat.set("reflectance", "0")
                mat.set("specular", "0")
                mat.set("shininess", "0")
    for lgt in world.findall("light"):
        lgt.set("castshadow", "false")

    _ensure_visual_settings(root, PANEL_W, PANEL_H, offsamples=2)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data, xml_sha


def _draw_track_b_hud(
    rgb: np.ndarray,
    panel: dict[str, Any],
    row: dict[str, str],
    summary: dict[str, Any],
    sw_so_far: int,
    nw_so_far: int,
    ended: bool,
    fonts: dict[str, ImageFont.FreeTypeFont],
) -> np.ndarray:
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    x_goal = float(summary["x_goal_m"])
    x, y, z = float(row["x"]), float(row["y"]), float(row["z"])
    yaw = float(row["yaw_deg"])
    fV = float(row["flight_V"])
    phase = row["phase"]
    is_pass = bool(summary["strict_pass"])
    reason = str(summary["fail_reason"])

    d.rectangle([0, 0, PANEL_W, 42], fill=(10, 15, 25, 212))
    d.rectangle([0, 0, 5, 42], fill=(*panel["accent"], 255))
    d.text((13, 4), panel["label"], font=fonts["title"], fill=(244, 248, 252, 255))
    d.text((13, 24), panel["role"], font=fonts["sub"], fill=(190, 206, 224, 255))

    if ended:
        if is_pass:
            btxt, bcol = "PASS", (24, 158, 78, 242)
        elif reason == "lateral_departure":
            btxt, bcol = "FAIL: DEP", (204, 46, 42, 242)
        elif reason == "stalled":
            btxt, bcol = "FAIL: STALL", (208, 96, 36, 242)
        else:
            btxt, bcol = f"FAIL", (204, 46, 42, 242)
    else:
        if phase in ("AIR_TAKEOFF", "AIR_CRUISE", "AIR_LAND"):
            btxt, bcol = "AIR", (18, 152, 186, 238)
        elif abs(y) > 1.5:
            btxt, bcol = "OUT |y|>1.5", (204, 46, 42, 242)
        else:
            btxt, bcol = "RUN", (40, 108, 182, 232)
    bw = 96 if len(btxt) >= 7 else 62
    d.rounded_rectangle([PANEL_W - bw - 8, 9, PANEL_W - 8, 33], radius=4, fill=bcol)
    d.text((PANEL_W - bw / 2 - 8, 21), btxt, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="mm")

    if ended:
        if is_pass:
            tag = f"STRICT PASS  sw={summary['mode_switches']}  |y|={summary['max_abs_y_m']:.2f}m  yaw={summary['max_yaw_deg']:.1f}deg"
            tbg = (22, 146, 72, 228)
        else:
            tag = f"ENDED ({reason})  sw={summary['mode_switches']}  |y|={summary['max_abs_y_m']:.2f}m  yaw={summary['max_yaw_deg']:.1f}deg"
            tbg = (190, 48, 40, 228)
        tw = d.textlength(tag, font=fonts["badge"])
        d.rounded_rectangle([12, 49, min(PANEL_W - 12, 12 + tw + 20), 74], radius=4, fill=tbg)
        d.text((22, 61.5), tag, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="lm")

    frac = max(0.0, min(1.0, (x - 0.80) / (x_goal - 0.80)))
    d.rectangle([0, PANEL_H - 44, PANEL_W, PANEL_H - 40], fill=(48, 58, 72, 235))
    bar_col = (52, 216, 122, 255) if is_pass else ((232, 82, 70, 255) if ended else (92, 168, 250, 255))
    d.rectangle([0, PANEL_H - 44, int(PANEL_W * frac), PANEL_H - 40], fill=bar_col)

    d.rectangle([0, PANEL_H - 40, PANEL_W, PANEL_H], fill=(10, 15, 25, 224))
    l1 = f"t={float(row['t_s']):5.2f}s  mode={phase:<13s}  sw={sw_so_far:2d}  x={x:5.2f}/{x_goal:4.1f}m"
    l2 = f"|y|={abs(y):4.2f}m  yaw={yaw:+6.1f}deg  nw={nw_so_far:2d}  V={fV:5.2f}V  z={z:4.2f}m"
    l2_col = (255, 114, 110, 255) if (abs(y) > 1.5 or abs(yaw) > 75.0 or nw_so_far > 0) else (196, 236, 214, 255)
    d.text((10, PANEL_H - 36), l1, font=fonts["hud"], fill=(242, 246, 252, 255))
    d.text((10, PANEL_H - 19), l2, font=fonts["hud_b"], fill=l2_col)

    d.rectangle([0, 0, PANEL_W - 1, PANEL_H - 1], outline=(72, 86, 104, 255), width=2)
    return np.asarray(Image.alpha_composite(img, ov).convert("RGB"))


def _render_track_b() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=== Rendering Track B (ditch_harsh_s3500 4-layer evolution) ===", flush=True)

    panel_meta = []
    max_t = 0.0
    for p in TRACK_B_PANELS:
        run_dir = ROOT / "deliverables/r36/rl_harsh/runs" / p["method"] / "ditch_harsh_s3500"
        s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        max_t = max(max_t, float(s["t_end_s"]))
        panel_meta.append((p, s, run_dir / "raw.csv.gz"))

    total_dur_s = max_t + END_HOLD_S
    n_frames = int(round(total_dur_s * FPS))
    print(f"Track B timeline: max_t={max_t:.2f}s, total={total_dur_s:.2f}s, frames={n_frames} @ {FPS}fps", flush=True)

    fonts = _load_fonts()
    # Reuse a single MjModel for all 4 identical-terrain panels (same ditch_harsh_s3500 XML!)
    model, data, xml_sha = _build_track_b_render_model("ditch", 3500, "harsh")
    tilt_qids = [int(model.jnt_qposadr[model.joint(f"tilt_{st}").id]) for st in STATIONS]
    ren = mj.Renderer(model, height=PANEL_H, width=PANEL_W)

    panel_mp4s: list[Path] = []
    panels_report: list[dict[str, Any]] = []
    try:
        for p, s, raw_gz in panel_meta:
            pt0 = time.perf_counter()
            assert xml_sha == s["xml_sha256"], f"XML SHA mismatch for {p['method']}"
            with gzip.open(raw_gz, "rt", encoding="utf-8") as gz:
                rows = list(csv.DictReader(gz))
            times = np.array([float(r["t_s"]) for r in rows], dtype=float)
            # Precompute cumulative mode switches & nonwheel contact samples matching summary
            sw_list: list[int] = []
            nw_list: list[int] = []
            sw_cnt = 0
            nw_cnt = 0
            prev_phase = rows[0]["phase"]
            for r in rows:
                ph = r["phase"]
                if ph != prev_phase:
                    sw_cnt += 1
                    prev_phase = ph
                sw_list.append(sw_cnt)
                if int(r["nw_con"]) > 0:
                    nw_cnt += 1
                nw_list.append(nw_cnt)

            cam = mj.MjvCamera()
            cam.type = mj.mjtCamera.mjCAMERA_FREE
            cam.azimuth = -108.0
            cam.elevation = -20.0
            cam.distance = 3.60

            out_p = TMP_DIR / f"tb_p{p['idx']}.mp4"
            proc = _open_panel_encoder(out_p, PANEL_W, PANEL_H, FPS_STR)
            alpha_lpf = 1.0 - math.exp(-(1.0 / FPS) / 0.25)
            lx, ly, lz, ldist = float(rows[0]["x"]) + 0.4, 0.0, 0.38, 3.60

            try:
                for fi in range(n_frames):
                    t_q = fi / FPS
                    ended = t_q > float(times[-1]) + 1e-6
                    ri = _find_nearest_row_idx(times, t_q)
                    row = rows[ri]

                    rx, ry, rz = float(row["x"]), float(row["y"]), float(row["z"])
                    rdeg, pdeg, ydeg = float(row["roll_deg"]), float(row["pitch_deg"]), float(row["yaw_deg"])
                    alpha_deg = float(row["alpha_avg_deg"])
                    qw, qx, qy, qz = _euler_zyx_to_quat(rdeg, pdeg, ydeg)

                    data.qpos[:] = 0.0
                    data.qpos[0] = rx
                    data.qpos[1] = ry
                    data.qpos[2] = rz
                    data.qpos[3] = qw
                    data.qpos[4] = qx
                    data.qpos[5] = qy
                    data.qpos[6] = qz
                    for i, qid in enumerate(tilt_qids):
                        data.qpos[qid] = -float(SIDE[i]) * math.radians(alpha_deg)
                    mj.mj_forward(model, data)

                    alt_excess = max(0.0, rz - 0.42)
                    tx = rx + 0.45
                    ty = 0.68 * ry  # Keeps corridor center lines visible even during -3.5m departure
                    tz = 0.32 + 0.56 * alt_excess
                    tdist = 3.55 + 0.90 * min(1.5, alt_excess) + 0.45 * min(2.0, abs(ry))
                    if fi == 0:
                        lx, ly, lz, ldist = tx, ty, tz, tdist
                    else:
                        lx += alpha_lpf * (tx - lx)
                        ly += alpha_lpf * (ty - ly)
                        lz += alpha_lpf * (tz - lz)
                        ldist += alpha_lpf * (tdist - ldist)

                    cam.lookat[:] = [lx, ly, lz]
                    cam.distance = ldist
                    cam.azimuth = 56.0
                    cam.elevation = -27.0 if abs(ry) > 1.2 else -23.0

                    ren.update_scene(data, camera=cam)
                    rgb = ren.render()

                    # Show authoritative summary counts on ended frames
                    sw_disp = int(s["mode_switches"]) if ended else sw_list[ri]
                    nw_disp = int(s["nonwheel_events"]) if ended else max(nw_list[ri], 0)
                    frame = _draw_track_b_hud(
                        rgb, p, row, s,
                        sw_so_far=sw_disp, nw_so_far=nw_disp,
                        ended=ended, fonts=fonts,
                    )
                    assert proc.stdin is not None
                    proc.stdin.write(frame.tobytes())
            finally:
                _close_encoder(proc, out_p)
                del rows
                gc.collect()

            dt_p = time.perf_counter() - pt0
            print(f"  [Track B] panel {p['idx']} ({p['method']}) done in {dt_p:.2f}s", flush=True)
            panel_mp4s.append(out_p)
            panels_report.append(dict(
                position=p["position"],
                method=p["method"],
                case_id="ditch_harsh_s3500",
                strict_pass=bool(s["strict_pass"]),
                fail_reason=s["fail_reason"],
                mode_switches=int(s["mode_switches"]),
                max_abs_y_m=round(float(s["max_abs_y_m"]), 4),
                max_yaw_deg=round(float(s["max_yaw_deg"]), 2),
                nonwheel_events=int(s["nonwheel_events"]),
                t_end_s=round(float(s["t_end_s"]), 4),
                t_goal_s=(None if s["t_goal_s"] is None else round(float(s["t_goal_s"]), 4)),
                raw_csv_gz=str(raw_gz.relative_to(ROOT)),
                raw_csv_gz_sha256=_sha256_file(raw_gz),
                summary_json_sha256=_sha256_file(raw_gz.parent / "summary.json"),
                source_xml_sha256=s["xml_sha256"],
                render_xml_sha256=xml_sha,
                render_wall_s=round(dt_p, 2),
            ))
    finally:
        ren.close()
        del ren, model, data
        gc.collect()

    size_bytes, used_crf = _stack_2x2_adaptive(panel_mp4s, TRACK_B_MP4, init_crf=26, target_max_mib=2.60)
    for mp4 in panel_mp4s:
        mp4.unlink(missing_ok=True)
    info = _ffprobe_info(TRACK_B_MP4)
    total_wall = time.perf_counter() - t0
    print(f"=== Track B complete: {info['mib']:.3f} MiB, {info['duration_s']:.2f}s, wall={total_wall:.2f}s ===", flush=True)
    return dict(
        title="Track B — ditch_harsh_s3500 4-Layer Evolution (DR harsh, seed=3500)",
        output=info,
        crf=used_crf,
        fps=FPS,
        playback_speed=1.0,
        render_wall_s=round(total_wall, 2),
        panels=panels_report,
    )


def _extract_qc_frames(mp4_path: Path, prefix: str, frac_points: list[float]) -> list[str]:
    info = _ffprobe_info(mp4_path)
    dur = info["duration_s"]
    saved: list[str] = []
    sheet_imgs: list[Image.Image] = []
    for idx, frac in enumerate(frac_points):
        t_s = max(0.0, min(dur - 0.10, dur * frac))
        out_png = FRAMES_DIR / f"{prefix}_t{idx}_{t_s:05.2f}s.png"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t_s:.3f}",
            "-i", str(mp4_path),
            "-frames:v", "1",
            str(out_png),
        ]
        subprocess.run(cmd, check=True)
        saved.append(str(out_png.relative_to(ROOT)))
        im = Image.open(out_png).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
        sheet_imgs.append(im)

    # 2x2 contact sheet for fast holistic visual QC
    sheet = Image.new("RGB", (1280, 720), (16, 18, 22))
    coords = [(0, 0), (640, 0), (0, 360), (640, 360)]
    for im, (x0, y0) in zip(sheet_imgs, coords):
        sheet.paste(im, (x0, y0))
    sheet_path = FRAMES_DIR / f"{prefix}_contact_sheet_2x2.png"
    sheet.save(sheet_path)
    saved.append(str(sheet_path.relative_to(ROOT)))
    return saved


def _zero_bias_track_a() -> dict[str, Any]:
    """Compare fresh no-recording run vs saved disk summary.json for Track A amphib_over_cbf."""
    case_id = "corridor_weave__nominal__amphib_over_cbf__s3600"
    saved_sum = json.loads((ROOT / "deliverables/r36/dyn_avoid/runs" / case_id / "summary.json").read_text(encoding="utf-8"))
    fresh_off = run_track_a_episode(
        scene_id=saved_sum["scene_id"],
        algo=saved_sum["algo"],
        seed=int(saved_sum["seed"]),
        difficulty=saved_sum["difficulty"],
        raw_stride=100000,
        save_outputs=False,
    )
    keys = (
        "n_substeps", "x_end_m", "y_end_m", "min_clearance_m",
        "path_length_m", "obs_collision_events", "wall_collision_events",
        "time_to_goal_s", "peak_esc_A", "min_flight_V",
    )
    diffs = {k: abs(float(saved_sum[k]) - float(fresh_off[k])) for k in keys}
    max_diff = max(diffs.values())
    return dict(
        case_id=case_id,
        exact_match=(max_diff == 0.0),
        pass_lt_1e12=(max_diff < 1e-12),
        max_abs_diff=float(max_diff),
        diffs=diffs,
        saved_end=[saved_sum["x_end_m"], saved_sum["y_end_m"], saved_sum["time_to_goal_s"]],
        fresh_off_end=[fresh_off["x_end_m"], fresh_off["y_end_m"], fresh_off["time_to_goal_s"]],
    )


def _merge_report_section(patch: dict[str, Any]) -> dict[str, Any]:
    existing: dict[str, Any] = {}
    if REPORT_JSON.exists():
        try:
            existing = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(patch)
    REPORT_JSON.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return existing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("render", "zero_bias_a", "frames"), default="render")
    args = ap.parse_args()

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "zero_bias_a":
        zb = _zero_bias_track_a()
        print(json.dumps(zb, indent=2))
        existing = json.loads(REPORT_JSON.read_text(encoding="utf-8")) if REPORT_JSON.exists() else {}
        rov = dict(existing.get("recording_on_vs_off") or {})
        rov["track_a_amphib_over_cbf"] = zb
        all_ok = all(bool(v.get("pass_lt_1e12")) for v in rov.values() if isinstance(v, dict))
        max_d = max((float(v.get("max_abs_diff", 0.0)) for v in rov.values() if isinstance(v, dict)), default=0.0)
        rov_wrap = dict(
            recording_on_vs_off=rov,
            recording_on_vs_off_zero_diff=dict(
                max_abs_diff=max_d,
                exact_zero=(max_d == 0.0),
                pass_lt_1e12=all_ok,
                **{k: v for k, v in rov.items()},
            ),
        )
        _merge_report_section(rov_wrap)
        return

    if args.mode == "frames":
        fa = _extract_qc_frames(TRACK_A_MP4, "track_a", [0.02, 0.30, 0.62, 0.96])
        fb = _extract_qc_frames(TRACK_B_MP4, "track_b", [0.02, 0.30, 0.58, 0.96])
        _merge_report_section(dict(qc_frames=dict(track_a=fa, track_b=fb)))
        print("Extracted QC frames:", fa, fb)
        return

    # Full serial render
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # Clear stale QC frames before re-extracting
    if FRAMES_DIR.exists():
        for old_png in FRAMES_DIR.glob("*.png"):
            old_png.unlink()

    t_all = time.perf_counter()
    try:
        sec_a = _render_track_a()
        sec_b = _render_track_b()

        # Re-encode if combined > 4.9 MiB (strict soft goal <= 5.0 MiB)
        tot_mib = sec_a["output"]["mib"] + sec_b["output"]["mib"]
        if tot_mib > 4.90:
            print(f"[warn] Combined size {tot_mib:.3f} MiB > 4.90 MiB; note manual CRF bump if needed", flush=True)

        # Keyframes: start, early action, mid-climax (over-top / departure), ended (with final badges)
        fa = _extract_qc_frames(TRACK_A_MP4, "track_a", [0.02, 0.36, 0.64, 0.985])
        fb = _extract_qc_frames(TRACK_B_MP4, "track_b", [0.02, 0.28, 0.58, 0.985])
    finally:
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR)
        gc.collect()

    total_bytes = sec_a["output"]["bytes"] + sec_b["output"]["bytes"]
    report = dict(
        schema_version="r36-video-report-v1",
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tmp_dir=str(TMP_DIR),
        tmp_dir_cleaned=(not TMP_DIR.exists()),
        total_video_bytes=int(total_bytes),
        total_video_mib=round(total_bytes / (1024.0 * 1024.0), 4),
        hard_limit_pass=(sec_a["output"]["mib"] <= 5.0 and sec_b["output"]["mib"] <= 5.0 and total_bytes <= 10 * 1024 * 1024),
        soft_goal_5mib_pass=(total_bytes <= 5 * 1024 * 1024),
        total_render_wall_s=round(time.perf_counter() - t_all, 2),
        videos=dict(track_a=sec_a, track_b=sec_b),
        qc_frames=dict(track_a=fa, track_b=fb),
    )
    _merge_report_section(report)
    print(f"ALL DONE in {report['total_render_wall_s']:.2f}s | total={report['total_video_mib']:.3f} MiB | tmp_cleaned={report['tmp_dir_cleaned']}", flush=True)


if __name__ == "__main__":
    main()
