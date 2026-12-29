"""R34 synchronized closed-loop 2x2 comparison video recorder.

Features:
- Strictly real 1200 Hz MuJoCo free-base closed-loop simulation (unmodified plant physics).
- Physics-isolated rendering via a separate `render_model` + `render_data` copy:
  guarantees bit-exact zero deviation between recording ON and recording OFF.
- Fixed oblique side camera in world frame per panel with 0.5 m painted wall ticks
  (visual-only geoms added exclusively to render_model) so climb progress is immediately visible.
- Compact 2x2 grid (768x432, 12.5 fps = 96 substeps/frame, H.264/libx264 CRF 28-30)
  targeting 0.5-1.5 MiB total output size.
- Uses /dev/shm/r34_vid_tmp/ for temporary frames/preview and cleans it up after encoding.
- Performs full raw.csv.gz bit-exact comparison (max |diff| < 1e-12) between recording ON
  and deterministic recording-OFF replays in deliverables/r34/runs/*/raw.csv.gz.
- Writes deliverables/r34/videos/video_meta.json with per-frame step, t_s, and panel snapshots.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .controllers import PosPropController, RevPropController, WheelOnlyController
from .metrics import evaluate_climb
from .plant import ClimbPlant, DT_SUB
from .scan import OUT, ROOT, save_compact_run
from .scene import (
    DEFAULTS,
    SOURCE,
    STATIONS,
    WALL_HALF_THICK,
    _configure_scene,
    _reweight,
    wall_frame,
)
from atmo_r11.hw2.physics import KF

VIDEO_DIR = OUT / "videos"
VIDEO_PATH = VIDEO_DIR / "r34_angle_comparison.mp4"
META_PATH = VIDEO_DIR / "video_meta.json"
TMP_DIR = Path("/dev/shm/r34_vid_tmp")

PANEL_W = 384
PANEL_H = 216
GRID_W = PANEL_W * 2  # 768
GRID_H = PANEL_H * 2  # 432
DUR_S = 12.0
SUBSTEPS_PER_FRAME = 96  # 4 control ticks = 0.08 s => 12.5 fps (exact integer ticks)
FPS_STR = "25/2"  # 12.5 fps exact rational
FPS_FLOAT = 12.5
N_TICKS = int(round(DUR_S / 0.02))  # 600 ticks = 14400 substeps
N_FRAMES = (N_TICKS // 4) + 1  # 151 frames: step = 0, 96, 192, ..., 14400

FONT_MONO_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_SANS_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

PANELS = [
    dict(
        id="wheel_only_6p40",
        run_dir="wheel_only_pass_6p40",
        title="WHEEL_ONLY | 6.40°",
        subtitle="Belly, alpha=90°/90°",
        verdict="PASS",
        spec=dict(kind="wheel_only", theta_deg=6.4, rate=5.5),
        look_s_m=2.75,
        cam_dist=2.30,
    ),
    dict(
        id="pos_prop_8p60",
        run_dir="pos_prop_powell_pass_8p60",
        title="POS_PROP (Stock 80A) | 8.60°",
        subtitle="alpha=59.1°/72.2° Fn=32N",
        verdict="PASS",
        spec=dict(
            kind="pos_prop",
            theta_deg=8.6,
            alpha_f_deg=59.05,
            alpha_r_deg=72.24,
            target_fn_N=32.0,
            rate=4.0,
            head_cap_deg=4.85,
        ),
        look_s_m=2.45,
        cam_dist=2.05,
    ),
    dict(
        id="pos_prop_8p70",
        run_dir="pos_prop_powell_fail_8p70",
        title="POS_PROP (Stock 80A) | 8.70°",
        subtitle="alpha=59.1°/72.2° Fn=32N",
        verdict="FAIL",
        spec=dict(
            kind="pos_prop",
            theta_deg=8.7,
            alpha_f_deg=59.05,
            alpha_r_deg=72.24,
            target_fn_N=32.0,
            rate=4.0,
            head_cap_deg=4.85,
        ),
        look_s_m=2.45,
        cam_dist=2.05,
    ),
    dict(
        id="rev_prop_e100_10p10",
        run_dir="rev_prop_e100_pass_10p10",
        title="REV_PROP eta=1.00 | 10.10°",
        subtitle="alpha=61.5°/52.0° F=-45N",
        verdict="PASS",
        spec=dict(
            kind="rev_prop",
            theta_deg=10.1,
            eta_rev=1.0,
            alpha_f_deg=61.5,
            alpha_r_deg=52.0,
            f_f_N=-45.0,
            f_r_N=-45.0,
            rate=5.8,
            head_cap_deg=4.92,
        ),
        look_s_m=2.45,
        cam_dist=2.05,
    ),
]


def _check_mem_avail(min_gib: float = 9.5) -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail = float(line.split()[1]) / (1024.0 * 1024.0)
                if avail < min_gib:
                    raise RuntimeError(f"MemAvailable {avail:.2f} GiB < {min_gib:.2f} GiB")
                return avail
    raise RuntimeError("Could not read MemAvailable")


def _build_plant_and_ctrl(spec: dict) -> tuple[ClimbPlant, object]:
    kind = spec["kind"]
    th = float(spec["theta_deg"])
    dur_s = float(spec.get("dur_s", DUR_S))
    n_ticks = int(round(dur_s / 0.02))
    max_sub = n_ticks * 24 + 48
    seed = int(spec.get("seed", 3400))

    if kind == "wheel_only":
        p = ClimbPlant(
            th, "wheel_only", "belly", alpha_init_deg=(90.0, 90.0),
            seed=seed, max_substeps=max_sub, gravity_proxy=False,
            early_stop=False, record_history=True,
        )
        c = WheelOnlyController(rate=float(spec["rate"]), alpha_deg=90.0)
    elif kind == "pos_prop":
        af, ar, tfn = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"]), float(spec["target_fn_N"])
        cf, cr = math.cos(math.radians(af)), math.cos(math.radians(ar))
        w0 = [min(1300.0, math.sqrt(tfn * 0.25 / cf / KF))] * 2 + [
            min(1300.0, math.sqrt(tfn * 0.25 / cr / KF))
        ] * 2
        p = ClimbPlant(
            th, "pos_prop", "belly", alpha_init_deg=(af, ar), init_prop_rad_s=w0,
            seed=seed, max_substeps=max_sub, gravity_proxy=False,
            early_stop=False, record_history=True,
        )
        c = PosPropController(
            alpha_f_deg=af,
            alpha_r_deg=ar,
            target_fn_N=tfn,
            bias_fn_f_N=float(spec.get("bias_fn_f_N", 0.0)),
            rate=float(spec.get("rate", 4.0)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 0.0)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.0)),
            ki_pitch_load=float(spec.get("ki_pitch_load", 0.0)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.0)),
            ki_roll_load=float(spec.get("ki_roll_load", 0.0)),
            kp_guard=float(spec.get("kp_guard", 0.0)),
            kp_head_tilt=float(spec.get("kp_head_tilt", 1.0)),
            head_cap_deg=float(spec.get("head_cap_deg", 4.85)),
            max_per_rotor_N=float(spec.get("max_per_rotor_N", 48.0)),
        )
    elif kind == "rev_prop":
        af, ar = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"])
        ff, fr, eta = float(spec["f_f_N"]), float(spec["f_r_N"]), float(spec["eta_rev"])
        w_lim = 1260.0
        wf = max(-w_lim, -math.sqrt(abs(ff) / (KF * eta)))
        wr = max(-w_lim, -math.sqrt(abs(fr) / (KF * eta)))
        p = ClimbPlant(
            th, "rev_prop", "belly", eta_rev=eta, alpha_init_deg=(af, ar),
            init_prop_rad_s=[wf, wf, wr, wr], seed=seed, max_substeps=max_sub,
            gravity_proxy=False, early_stop=False, record_history=True,
        )
        c = RevPropController(
            alpha_f_deg=af,
            alpha_r_deg=ar,
            f_f_N=ff,
            f_r_N=fr,
            eta_rev=eta,
            rate=float(spec.get("rate", 5.8)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 1.5)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.10)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.06)),
            head_cap_deg=float(spec.get("head_cap_deg", 4.85)),
            kp_head_tilt=float(spec.get("kp_head_tilt", 4.0)),
        )
    else:
        raise ValueError(f"Unsupported kind: {kind}")
    return p, c


def _build_render_model(theta_deg: float) -> mj.MjModel:
    """Create a physics-isolated render-only MjModel with higher offwidth and 0.5 m wall ticks."""
    p = dict(DEFAULTS)
    with ZipFile(SOURCE) as z:
        xml_bytes = z.read("model.xml")
        xml = ET.fromstring(xml_bytes)
        assets = {g.get("file"): z.read(g.get("file")) for g in xml.findall("asset/mesh")}

    for g in xml.findall("worldbody/body//geom"):
        if g.get("type") == "mesh" and not g.get("name", "").startswith("wheel_"):
            g.attrib.update(contype="2", conaffinity="1")

    frac = p["battery_allowance"]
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

    _configure_scene(xml, theta_deg, p, gravity_proxy=False)

    # Visual-only upgrades on render_model (NEVER touches physics model/data)
    vis = xml.find("visual")
    gl = vis.find("global")
    gl.set("offwidth", str(PANEL_W))
    gl.set("offheight", str(PANEL_H))
    qual = vis.find("quality")
    qual.set("offsamples", "4")

    world = xml.find("worldbody")
    # Make wall slightly darker slate so bright robot and white/amber 0.5 m markers pop
    wall_geom = world.find("geom[@name='wall_0']")
    if wall_geom is not None:
        wall_geom.set("rgba", ".34 .41 .48 1")

    T, N, _, ry = wall_frame(theta_deg, gravity_proxy=False)
    wall_origin = np.array([4.0, 0.0, 0.0], dtype=float)
    # 0.5 m cross-slope tick bars (amber at start s=2.0 m and integer meters, white at 0.5 m)
    for idx_m in range(3, 9):  # 1.5 m .. 4.0 m every 0.5 m
        s_m = idx_m * 0.5
        is_start = abs(s_m - 2.0) < 1e-6
        is_major = (idx_m % 2 == 0)
        pos = wall_origin + s_m * T + 0.002 * N
        rgba = ".98 .72 .18 1" if is_start else (".92 .94 .96 1" if is_major else ".70 .76 .82 1")
        half_len = 0.018 if is_start else (0.013 if is_major else 0.008)
        ET.SubElement(
            world,
            "geom",
            name=f"vis_tick_{idx_m}",
            type="box",
            pos=f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
            size=f"{half_len} 1.35 0.001",
            euler=f"0 {ry:.9f} 0",
            rgba=rgba,
            contype="0",
            conaffinity="0",
        )
    # Subtle longitudinal lane lines along y=+-0.55 m
    for si, y_lane in enumerate((-0.55, 0.55)):
        pos = wall_origin + 2.75 * T + np.array([0.0, y_lane, 0.0]) + 0.0018 * N
        ET.SubElement(
            world,
            "geom",
            name=f"vis_lane_{si}",
            type="box",
            pos=f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
            size="1.8 0.012 0.001",
            euler=f"0 {ry:.9f} 0",
            rgba=".82 .86 .90 0.9",
            contype="0",
            conaffinity="0",
        )

    text = ET.tostring(xml, encoding="unicode")
    return mj.MjModel.from_xml_string(text, assets)


def _make_fixed_camera(theta_deg: float, look_s_m: float, cam_dist: float) -> mj.MjvCamera:
    T, N, _, _ = wall_frame(theta_deg, gravity_proxy=False)
    wall_origin = np.array([4.0, 0.0, 0.0], dtype=float)
    look = wall_origin + look_s_m * T + 0.16 * N
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look
    cam.distance = cam_dist
    cam.azimuth = -102.0  # oblique side view: robot climbs clearly left -> right-up along slope
    cam.elevation = -14.0
    return cam


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "title": ImageFont.truetype(FONT_SANS_BOLD_PATH, 12),
        "badge": ImageFont.truetype(FONT_SANS_BOLD_PATH, 11),
        "sub": ImageFont.truetype(FONT_MONO_PATH, 9),
        "hud": ImageFont.truetype(FONT_MONO_PATH, 9),
        "hud_b": ImageFont.truetype(FONT_MONO_BOLD_PATH, 9),
    }


def _draw_panel_hud(
    rgb: np.ndarray,
    panel: dict,
    snap: dict,
    fonts: dict[str, ImageFont.FreeTypeFont],
    ds_final: float | None,
) -> Image.Image:
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top bar
    draw.rectangle([0, 0, PANEL_W, 30], fill=(10, 15, 24, 210))
    verdict = panel["verdict"]
    is_pass = verdict == "PASS"
    badge_bg = (22, 138, 66, 240) if is_pass else (196, 40, 40, 240)

    # Verdict badge (right top)
    draw.rounded_rectangle([PANEL_W - 52, 5, PANEL_W - 6, 24], radius=3, fill=badge_bg)
    draw.text((PANEL_W - 29, 14.5), verdict, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="mm")

    draw.text((7, 3), panel["title"], font=fonts["title"], fill=(242, 246, 252, 255))
    sub = panel["subtitle"]
    if ds_final is not None:
        sub = f"{sub} | win ds={ds_final:+.3f}m"
    draw.text((7, 17), sub, font=fonts["sub"], fill=(195, 210, 226, 255))

    # Bottom telemetry bar (3 compact lines)
    draw.rectangle([0, PANEL_H - 41, PANEL_W, PANEL_H], fill=(10, 15, 24, 215))

    t_s = snap["t_s"]
    phase = "SET" if t_s < 2.0 else "WIN"
    phase_col = (245, 194, 66, 255) if t_s < 2.0 else (110, 231, 183, 255)
    L = snap["wall_loads_N"]
    min_l = min(L)
    l_col = (255, 110, 110, 255) if min_l < 0.2 else (232, 240, 248, 255)

    line1 = f"step={snap['step']:5d}  t={t_s:5.2f}s  sT={snap['s_T_m']:.3f}m  vT={snap['v_T_mps']:+.3f}m/s"
    line2 = f"Fn=[{L[0]:4.1f},{L[1]:4.1f},{L[2]:4.1f},{L[3]:4.1f}]N  hd={snap['head_err_deg']:4.2f}°  rl={snap['roll_err_deg']:4.2f}°"
    line3 = f"ESC={snap['max_esc_A']:4.1f}A  V={snap['flight_V']:5.2f}V  |  {phase}"

    draw.text((6, PANEL_H - 38), line1, font=fonts["hud"], fill=(240, 246, 252, 255))
    draw.text((6, PANEL_H - 26), line2, font=fonts["hud"], fill=l_col)
    draw.text((6, PANEL_H - 14), line3, font=fonts["hud"], fill=(205, 222, 240, 255))

    # Window progress bar along very top of bottom HUD strip
    frac = max(0.0, min(1.0, t_s / DUR_S))
    w_start = int(PANEL_W * (2.0 / DUR_S))
    draw.rectangle([0, PANEL_H - 43, PANEL_W, PANEL_H - 41], fill=(55, 65, 81, 230))
    draw.rectangle([w_start, PANEL_H - 43, PANEL_W, PANEL_H - 41], fill=(64, 120, 175, 230))
    draw.rectangle([0, PANEL_H - 43, int(PANEL_W * frac), PANEL_H - 41], fill=phase_col)

    # Subtle outer panel border
    draw.rectangle([0, 0, PANEL_W - 1, PANEL_H - 1], outline=(70, 82, 98, 255), width=1)

    return Image.alpha_composite(img, overlay).convert("RGB")


def _snapshot_from_plant(plant: ClimbPlant, step: int) -> dict:
    if step == 0:
        obs = plant.raw
        L = obs["wall_loads"]
        return dict(
            step=0,
            t_s=0.0,
            s_T_m=round(float(obs["s_T"]), 5),
            v_T_mps=round(float(obs["v_T"]), 5),
            head_err_deg=round(float(obs["head_err_deg"]), 4),
            roll_err_deg=round(float(obs["max_roll_err_deg"]), 4),
            wall_loads_N=[round(float(x), 4) for x in L],
            max_esc_A=round(float(np.max(plant.esc_A)), 4),
            max_motor_A=round(float(np.max(plant.motor_A)), 4),
            flight_V=round(float(plant.power["flight"]["V"]), 4),
            thrust_N=[round(float(x), 3) for x in plant.force],
        )
    idx = plant._idx - 1
    b = plant._buf
    return dict(
        step=int(step),
        t_s=round(float(b["t"][idx]), 6),
        s_T_m=round(float(b["s_T"][idx]), 5),
        v_T_mps=round(float(b["v_T"][idx]), 5),
        head_err_deg=round(float(b["head_err_deg"][idx]), 4),
        roll_err_deg=round(float(b["max_roll_err_deg"][idx]), 4),
        wall_loads_N=[round(float(x), 4) for x in b["wall_loads"][idx]],
        max_esc_A=round(float(b["max_esc_A"][idx]), 4),
        max_motor_A=round(float(b["max_motor_A"][idx]), 4),
        flight_V=round(float(b["flight_V"][idx]), 4),
        thrust_N=[round(float(x), 3) for x in b["thrust_N"][idx]],
    )


def _compare_raw_csv_gz(path_a: Path, path_b: Path) -> dict:
    """Strictly compare two raw.csv.gz files cell-by-cell and return max abs diff."""
    with gzip.open(path_a, "rt", encoding="utf-8") as fa, gzip.open(path_b, "rt", encoding="utf-8") as fb:
        ra = csv.reader(fa)
        rb = csv.reader(fb)
        ha = next(ra)
        hb = next(rb)
        if ha != hb:
            raise AssertionError(f"Header mismatch: {ha} vs {hb}")
        max_diff = 0.0
        max_col = None
        max_row = -1
        n_rows = 0
        for row_i, (la, lb) in enumerate(zip(ra, rb)):
            if len(la) != len(lb):
                raise AssertionError(f"Row {row_i} length mismatch")
            for ci, (va, vb) in enumerate(zip(la, lb)):
                if va == vb:
                    continue
                d = abs(float(va) - float(vb))
                if d > max_diff:
                    max_diff = d
                    max_col = ha[ci]
                    max_row = row_i
            n_rows += 1
        extra_a = next(ra, None)
        extra_b = next(rb, None)
        if extra_a is not None or extra_b is not None:
            raise AssertionError("Row count mismatch")
    return dict(
        rows=n_rows,
        cols=len(ha),
        max_abs_diff=float(max_diff),
        max_diff_col=max_col,
        max_diff_row=max_row,
        exact_zero=(max_diff == 0.0),
        pass_lt_1e12=(max_diff < 1e-12),
    )


def _ensure_baseline_8p70() -> None:
    """Save deterministic recording-OFF baseline for pos_prop_powell_fail_8p70 if absent."""
    run_dir = OUT / "runs" / "pos_prop_powell_fail_8p70"
    if (run_dir / "raw.csv.gz").exists() and (run_dir / "summary.json").exists():
        return
    spec = PANELS[2]["spec"]
    p, c = _build_plant_and_ctrl(spec)
    for _ in range(N_TICKS):
        p.step_direct(c.command(p))
    traj = p.trajectory()
    meta = p.meta()
    ev = evaluate_climb(traj, meta, win_start_s=2.0, win_end_s=12.0)
    mask = (traj["t"] > 2.0 + 1e-9) & (traj["t"] <= 12.0 + 1e-9)
    L = traj["wall_loads"][mask]
    ev["mean_per_wheel_N"] = [round(float(x), 3) for x in np.mean(L, axis=0)]
    ev["pct_substeps_lt_0p2N"] = [round(float(x), 2) for x in (L < 0.2).mean(axis=0) * 100.0]
    save_compact_run(run_dir, spec, traj, meta, ev, stride=4)
    print(f"[baseline] saved {run_dir.name}: strict_pass={ev['strict_pass']} ds={ev['ds_base_m']:.4f} reason={ev['fail_reason']}", flush=True)


def run_preview(preview_out: Path | None = None) -> None:
    _check_mem_avail(9.5)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    fonts = _load_fonts()
    tiles = []
    # Step to t=6.0 s (300 ticks) and render one 2x2 preview PNG
    for panel in PANELS:
        p, c = _build_plant_and_ctrl(panel["spec"])
        rm = _build_render_model(panel["spec"]["theta_deg"])
        rd = mj.MjData(rm)
        cam = _make_fixed_camera(panel["spec"]["theta_deg"], panel["look_s_m"], panel["cam_dist"])
        ren = mj.Renderer(rm, height=PANEL_H, width=PANEL_W)
        for _ in range(300):
            p.step_direct(c.command(p))
        rd.qpos[:] = p.data.qpos
        rd.qvel[:] = p.data.qvel
        mj.mj_forward(rm, rd)
        ren.update_scene(rd, camera=cam)
        rgb = ren.render()
        ren.close()
        snap = _snapshot_from_plant(p, p.steps)
        tiles.append(_draw_panel_hud(rgb, panel, snap, fonts, ds_final=None))
    canvas = Image.new("RGB", (GRID_W, GRID_H))
    canvas.paste(tiles[0], (0, 0))
    canvas.paste(tiles[1], (PANEL_W, 0))
    canvas.paste(tiles[2], (0, PANEL_H))
    canvas.paste(tiles[3], (PANEL_W, PANEL_H))
    out_png = preview_out if preview_out is not None else (TMP_DIR / "preview_6s.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f"[preview] saved {out_png} ({out_png.stat().st_size} bytes)", flush=True)


def run_record(crf: int = 29, preset: str = "slow") -> None:
    t0 = time.perf_counter()
    mem0 = _check_mem_avail(9.5)
    _ensure_baseline_8p70()

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # First run the 4 physics plants + isolated renderers, saving raw RGB frames to /dev/shm/r34_vid_tmp/
    # and saving recording-ON raw.csv.gz to /dev/shm/r34_vid_tmp/on_runs/<case>/ for exact zero-diff audit.
    on_runs_dir = TMP_DIR / "on_runs"
    on_runs_dir.mkdir(parents=True, exist_ok=True)

    fonts = _load_fonts()
    frame_rgb_panels: list[list[np.ndarray]] = [[] for _ in range(N_FRAMES)]
    panel_snaps: list[list[dict]] = [[] for _ in range(4)]
    panel_evals: list[dict] = []
    zero_diff_report: dict[str, dict] = {}

    for pi, panel in enumerate(PANELS):
        _check_mem_avail(9.5)
        tp = time.perf_counter()
        p, c = _build_plant_and_ctrl(panel["spec"])
        rm = _build_render_model(panel["spec"]["theta_deg"])
        rd = mj.MjData(rm)
        cam = _make_fixed_camera(panel["spec"]["theta_deg"], panel["look_s_m"], panel["cam_dist"])
        ren = mj.Renderer(rm, height=PANEL_H, width=PANEL_W)

        def capture(frame_idx: int, step_num: int) -> None:
            rd.qpos[:] = p.data.qpos
            rd.qvel[:] = p.data.qvel
            mj.mj_forward(rm, rd)
            ren.update_scene(rd, camera=cam)
            rgb = ren.render().copy()
            frame_rgb_panels[frame_idx].append(rgb)
            panel_snaps[pi].append(_snapshot_from_plant(p, step_num))

        # Initial frame t=0.00 s, step=0
        capture(0, 0)
        fidx = 1
        for tick in range(1, N_TICKS + 1):
            p.step_direct(c.command(p))
            if tick % 4 == 0:
                capture(fidx, p.steps)
                fidx += 1
        assert fidx == N_FRAMES, f"Expected {N_FRAMES} frames, got {fidx}"
        ren.close()

        # Save recording-ON raw.csv.gz in /dev/shm and verify exact <1e-12 vs recording-OFF baseline
        traj = p.trajectory()
        meta = p.meta()
        ev = evaluate_climb(traj, meta, win_start_s=2.0, win_end_s=12.0)
        panel_evals.append(dict(
            id=panel["id"],
            run_dir=panel["run_dir"],
            strict_pass=ev["strict_pass"],
            fail_reason=ev["fail_reason"],
            ds_base_m=round(ev["ds_base_m"], 6),
            min_wheel_N=round(ev["min_wheel_N"], 4),
            peak_head_err_deg=round(ev["peak_head_err_deg"], 4),
            peak_roll_err_deg=round(ev["peak_roll_err_deg"], 4),
            peak_esc_A=round(ev["peak_esc_A"], 4),
            min_flight_V=round(ev["min_flight_V"], 4),
        ))
        on_summary = save_compact_run(on_runs_dir / panel["run_dir"], panel["spec"], traj, meta, ev, stride=4)
        baseline_csv = OUT / "runs" / panel["run_dir"] / "raw.csv.gz"
        on_csv = on_runs_dir / panel["run_dir"] / "raw.csv.gz"
        cmp_res = _compare_raw_csv_gz(on_csv, baseline_csv)
        zero_diff_report[panel["id"]] = dict(
            baseline_raw_csv_gz=str(baseline_csv.relative_to(ROOT)),
            on_raw_csv_bytes=on_summary["raw_csv_bytes"],
            **cmp_res,
        )
        print(
            f"[panel {pi}] {panel['id']:22s} pass={str(ev['strict_pass']):5s} "
            f"ds={ev['ds_base_m']:+.4f}m max_diff={cmp_res['max_abs_diff']:.3e} "
            f"zero={cmp_res['exact_zero']} ({time.perf_counter()-tp:.1f}s)",
            flush=True,
        )
        if not cmp_res["pass_lt_1e12"]:
            raise AssertionError(f"Zero-deviation check failed for {panel['id']}: {cmp_res}")

    # Compose 2x2 frames with HUD overlays and save temporarily as raw pipe into ffmpeg libx264
    frames_dir = TMP_DIR / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    meta_frames = []
    for fi in range(N_FRAMES):
        step_num = fi * SUBSTEPS_PER_FRAME
        t_s = round(step_num * DT_SUB, 6)
        canvas = Image.new("RGB", (GRID_W, GRID_H))
        frame_panels = {}
        for pi, panel in enumerate(PANELS):
            tile = _draw_panel_hud(
                frame_rgb_panels[fi][pi],
                panel,
                panel_snaps[pi][fi],
                fonts,
                ds_final=panel_evals[pi]["ds_base_m"],
            )
            ox = (pi % 2) * PANEL_W
            oy = (pi // 2) * PANEL_H
            canvas.paste(tile, (ox, oy))
            frame_panels[panel["id"]] = panel_snaps[pi][fi]
        canvas.save(frames_dir / f"frame_{fi:04d}.png")
        meta_frames.append(dict(frame_index=fi, step=step_num, t_s=t_s, panels=frame_panels))

    # Free RGB memory before encoding
    frame_rgb_panels.clear()

    # Encode H.264 MP4 (yuv420p for universal playback); auto-tune CRF once if outside [0.5, 1.45] MiB
    used_crf = crf
    for attempt in range(3):
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-framerate", FPS_STR,
            "-i", str(frames_dir / "frame_%04d.png"),
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(used_crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-threads", "2",
            str(VIDEO_PATH),
        ]
        subprocess.run(cmd, check=True)
        video_bytes = VIDEO_PATH.stat().st_size
        mib = video_bytes / (1024.0 * 1024.0)
        if mib > 1.45 and used_crf < 34:
            used_crf = min(34, used_crf + 3)
        elif mib < 0.50 and used_crf > 18:
            used_crf = max(18, used_crf - 4)
        else:
            break
    crf = used_crf

    # Also save 3 key verification PNG frames temporarily? No - keep disk lean, audit can extract from mp4.
    meta_obj = dict(
        video_path=str(VIDEO_PATH.relative_to(ROOT)),
        video_bytes=video_bytes,
        video_mib=round(video_bytes / (1024.0 * 1024.0), 4),
        resolution=f"{GRID_W}x{GRID_H}",
        panel_resolution=f"{PANEL_W}x{PANEL_H}",
        layout="2x2",
        fps=FPS_FLOAT,
        fps_rational=FPS_STR,
        substeps_per_frame=SUBSTEPS_PER_FRAME,
        physics_hz=1200,
        control_hz=50,
        duration_s=round(N_FRAMES / FPS_FLOAT, 4),
        total_frames=N_FRAMES,
        codec="h264 (libx264, yuv420p)",
        crf=crf,
        preset=preset,
        mem_avail_start_gib=round(mem0, 2),
        wall_elapsed_s=round(time.perf_counter() - t0, 2),
        panel_specs=[
            dict(
                id=p["id"],
                position=["top_left", "top_right", "bottom_left", "bottom_right"][i],
                title=p["title"],
                verdict=p["verdict"],
                spec=p["spec"],
                eval=panel_evals[i],
                camera=dict(type="free_fixed", look_s_m=p["look_s_m"], distance_m=p["cam_dist"], azimuth_deg=-102.0, elevation_deg=-14.0),
            )
            for i, p in enumerate(PANELS)
        ],
        recording_on_vs_off_zero_diff=zero_diff_report,
        all_zero_diff_pass=all(v["pass_lt_1e12"] for v in zero_diff_report.values()),
        frames=meta_frames,
    )
    META_PATH.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up /dev/shm/r34_vid_tmp immediately
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    tmp_exists = TMP_DIR.exists()
    print(
        f"[done] video={VIDEO_PATH} bytes={video_bytes} ({video_bytes/1024:.1f} KiB, {video_bytes/1048576:.3f} MiB) "
        f"frames={N_FRAMES} all_zero_diff={meta_obj['all_zero_diff_pass']} tmp_cleaned={not tmp_exists} "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preview", "record"], default="record")
    ap.add_argument("--crf", type=int, default=29)
    ap.add_argument("--preset", type=str, default="slow")
    ap.add_argument("--preview-out", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "preview":
        run_preview(preview_out=args.preview_out)
    else:
        run_record(crf=args.crf, preset=args.preset)


if __name__ == "__main__":
    main()
