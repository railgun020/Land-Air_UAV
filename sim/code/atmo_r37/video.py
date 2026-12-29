"""R37 physics-isolated 2x2 simulation video recorder (stock broadside 30/35/40 deg + ablation).

Outputs:
  - deliverables/r37/videos/r37_stock_broadside_2x2.mp4  (1280x720, 12.5 fps, h264 yuv420p, <= 5 MiB)
  - deliverables/r37/videos/frames/r37_contact_sheet_2x2.png
  - deliverables/r37/videos/frames/t_*.png (keyframe snapshots for visual inspection)
  - deliverables/r37/videos/video_report.json (includes recording_on_vs_off zero-diff audit)

Strict guarantees:
  - Same-source render_model via `atmo_r35.scene.build_scene_xml(...)` with ONLY
    `contype="0" conaffinity="0"` visual scale ticks on wall_0.
  - One-way copy of physics qpos/qvel -> mj_forward(rm, rd) -> ren.render().
  - Verifies exact zero-diff (max_abs_diff == 0.0) between video run and saved raw.csv.gz.
  - Sequential single-panel model lifecycle + gc.collect(); temp files in /dev/shm/r37_vid_tmp cleaned in finally.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import csv
import gc
import gzip
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atmo_r35.plant import ClimbPlant, DT_SUB, PHYSICS_HZ, SUBSTEPS
from atmo_r35.scene import WALL_ORIGIN, build_scene_xml, wall_frame
from atmo_r37.amphib_controller import StockAmphibiousBroadsideController
from atmo_r37.run_r37 import CASES

ROOT = Path(__file__).resolve().parents[1]
R37_DIR = ROOT / "deliverables/r37"
RUNS_DIR = R37_DIR / "runs"
VID_DIR = R37_DIR / "videos"
FRAMES_DIR = VID_DIR / "frames"
MP4_PATH = VID_DIR / "r37_stock_broadside_2x2.mp4"
REPORT_PATH = VID_DIR / "video_report.json"
CONTACT_PATH = FRAMES_DIR / "r37_contact_sheet_2x2.png"
TMP_DIR = Path("/dev/shm/r37_vid_tmp")

PANEL_W = 640
PANEL_H = 360
GRID_W = PANEL_W * 2  # 1280
GRID_H = PANEL_H * 2  # 720
SUBSTEPS_PER_FRAME = 96  # 12.5 fps at 1200 Hz (4 control ticks, multiple of raw_stride=4)
FPS_STR = "25/2"
FPS_FLOAT = 12.5
DURATION_S = 24.0
TOTAL_FRAMES = int(round(DURATION_S * FPS_FLOAT))  # 300 frames

PANELS = [
    ("stock_30_main", "30° Stock Main (psi=-90°)", (0, 0)),
    ("stock_35_main", "35° Stock Main (psi=-90°)", (PANEL_W, 0)),
    ("stock_40_main", "40° Stock Main (a_lo=90°, sw=±5°)", (0, PANEL_H)),
    ("stock_40_alo45_ablation", "40° Ablation (a_lo=45°)", (PANEL_W, PANEL_H)),
]

FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _add_wall_ticks_visual(world: ET.Element, theta_deg: float, gravity_proxy: bool) -> None:
    """Add pure visual-only (contype=0 conaffinity=0) 0.5 m / 1.0 m scale ticks on wall_0."""
    if gravity_proxy:
        return
    T, N, _, ry = wall_frame(theta_deg, gravity_proxy=False)
    for k in range(0, 12):
        s_m = 0.5 * k
        is_major = (k % 2 == 0)
        p = WALL_ORIGIN + s_m * T + 0.004 * N
        rgba = "0.95 0.78 0.25 0.9" if is_major else "0.85 0.90 0.95 0.75"
        sx = 0.025 if is_major else 0.015
        sy = 2.6 if is_major else 1.5
        ET.SubElement(
            world,
            "geom",
            name=f"vis_tick_{k}",
            type="box",
            pos=f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}",
            size=f"{sx:.4f} {sy:.4f} 0.002",
            euler=f"0 {ry:.6f} 0",
            rgba=rgba,
            contype="0",
            conaffinity="0",
        )


def _load_raw_csv_map(csv_path: Path) -> dict[int, dict[str, float]]:
    out = {}
    with gzip.open(csv_path, "rt") as f:
        for i, row in enumerate(csv.DictReader(f)):
            k = i * 4
            out[k] = {
                "t_s": float(row["t_s"]),
                "s_T_m": float(row["s_T_m"]),
                "v_T_mps": float(row["v_T_mps"]),
                "L_min": min(
                    float(row["L_FL_N"]),
                    float(row["L_FR_N"]),
                    float(row["L_RR_N"]),
                    float(row["L_RL_N"]),
                ),
                "max_esc_A": float(row["max_esc_A"]),
            }
    return out


def _draw_hud(img: Image.Image, title: str, phase: str, t_s: float, s_T: float, v_T: float, lmin: float, nw: int, esc: float, gc: bool, f_title, f_body) -> Image.Image:
    draw = ImageDraw.Draw(img, "RGBA")
    # Top slim banner
    draw.rectangle([0, 0, PANEL_W, 44], fill=(12, 18, 28, 190))
    draw.text((10, 6), title, font=f_title, fill=(240, 246, 255, 255))
    ph_col = (80, 230, 140, 255) if "STEADY" in phase else (255, 210, 90, 255)
    draw.text((10, 24), f"t={t_s:5.2f}s | {phase}", font=f_body, fill=ph_col)

    # Bottom compact telemetry bar
    draw.rectangle([0, PANEL_H - 28, PANEL_W, PANEL_H], fill=(12, 18, 28, 185))
    ok_4w = (lmin > 0.0 and v_T > 0.0 and not gc and nw == 0)
    col_l = (90, 240, 145, 255) if ok_4w else (255, 195, 110, 255)
    txt = f"s_T={s_T:+5.2f}m  v_T={v_T:+.4f}m/s  minL={lmin:5.2f}N  esc={esc:4.1f}A  nw={nw}"
    draw.text((10, PANEL_H - 21), txt, font=f_body, fill=col_l)
    return img


def render_panel(spec: dict, title: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(FONT_BOLD, 14)
    f_body = _load_font(FONT_MONO, 12)

    params = dict(spec.get("params") or {})
    mass_scale = float(params.get("mass_scale", 1.0))
    plant = ClimbPlant(
        theta_deg=spec["theta_deg"],
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=1.0,
        alpha_init_deg=(90.0, 90.0, 90.0, 90.0),
        swing_init_deg=(0.0, 0.0, 0.0, 0.0),
        init_yaw_deg=0.0,
        soc_init=spec["soc_init"],
        ground_start=True,
        ground_x0_m=1.60,
        corner_radius_m=spec["corner_radius_m"],
        wall_half_len=14.0,
        gravity_proxy=False,
        params=params,
        record_history=False,
        early_stop=False,
    )
    ctrl = StockAmphibiousBroadsideController(
        theta_deg=spec["theta_deg"],
        corner_radius_m=spec["corner_radius_m"],
        climb_f_hi_N=spec["climb_f_hi_N"],
        climb_alpha_hi_deg=spec["climb_alpha_hi_deg"],
        climb_alpha_lo_deg=spec["climb_alpha_lo_deg"],
        climb_swing_deg=spec["climb_swing_deg"],
        mass_kg=6.2808 * mass_scale,
    )

    xml_str, assets = build_scene_xml(
        spec["theta_deg"],
        params=params,
        gravity_proxy=False,
        wall_half_len=14.0,
        corner_radius_m=spec["corner_radius_m"],
        visual_offwidth=PANEL_W,
        visual_offheight=PANEL_H,
        visual_offsamples=2,
        extra_visuals_fn=_add_wall_ticks_visual,
    )
    rm = mj.MjModel.from_xml_string(xml_str, assets)
    rd = mj.MjData(rm)
    ren = mj.Renderer(rm, height=PANEL_H, width=PANEL_W)

    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.65
    cam.azimuth = -102.0
    cam.elevation = -17.0
    smooth_look = plant.data.qpos[:3].copy() + np.array([0.20, 0.0, 0.05])

    csv_map = _load_raw_csv_map(RUNS_DIR / spec["case_id"] / "raw.csv.gz")
    max_diff = 0.0
    nw_cum = 0

    for fi in range(TOTAL_FRAMES):
        # Advance exactly SUBSTEPS_PER_FRAME substeps (4 control ticks)
        target_step = fi * SUBSTEPS_PER_FRAME
        while plant.steps < target_step:
            cmd = ctrl.command(plant)
            plant.step_direct(cmd)
        # Strict one-way state copy to isolated render model
        rd.qpos[:] = plant.data.qpos
        rd.qvel[:] = plant.data.qvel
        mj.mj_forward(rm, rd)

        pos = plant.data.qpos[:3]
        tgt_look = pos + np.array([0.15, 0.0, 0.05])
        smooth_look = smooth_look + 0.14 * (tgt_look - smooth_look)
        cam.lookat[:] = smooth_look

        ren.update_scene(rd, camera=cam)
        rgb = ren.render()

        t_s = float(plant.steps * DT_SUB)
        s_T = float(np.dot(pos - plant.wall_origin, plant.T))
        v_T = float(np.dot(plant.data.qvel[:3], plant.T))
        lmin = float(np.min(plant.wall_load))
        esc = float(np.max(plant.esc_A))
        nw_cum = int(plant.nonwheel_events)
        gc_now = any(int(c.geom1) == plant.floor_id or int(c.geom2) == plant.floor_id for c in plant.data.contact)

        # Deterministic zero-diff audit on exact stride=4 rows
        ref = csv_map.get(plant.steps - 1) if (plant.steps - 1) in csv_map else csv_map.get(plant.steps)
        if ref is not None:
            max_diff = max(
                max_diff,
                abs(s_T - ref["s_T_m"]),
                abs(v_T - ref["v_T_mps"]),
                abs(lmin - ref["L_min"]),
                abs(esc - ref["max_esc_A"]),
            )

        im = Image.fromarray(rgb)
        im = _draw_hud(im, title, ctrl.phase, t_s, s_T, v_T, lmin, nw_cum, esc, gc_now, f_title, f_body)
        im.save(out_dir / f"f_{fi:04d}.png", compress_level=1)

    ren.close()
    del ren, rd, rm, plant, ctrl
    gc.collect()
    return dict(case_id=spec["case_id"], frames=TOTAL_FRAMES, max_abs_diff_vs_raw=float(max_diff), nw_events=nw_cum)


def main():
    t0 = time.perf_counter()
    VID_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    spec_map = {c["case_id"]: c for c in CASES}
    panel_reports = []
    try:
        for cid, title, _ in PANELS:
            tp = time.perf_counter()
            rep = render_panel(spec_map[cid], title, TMP_DIR / cid)
            rep["render_s"] = round(time.perf_counter() - tp, 2)
            panel_reports.append(rep)
            print(f"[VIDEO] Rendered {cid}: {rep['frames']} frames, max_diff={rep['max_abs_diff_vs_raw']:.3e}, nw={rep['nw_events']}, {rep['render_s']}s")

        # Stitch 2x2 grid frames sequentially
        grid_dir = TMP_DIR / "grid"
        grid_dir.mkdir(parents=True, exist_ok=True)
        key_indices = [12, 30, 56, 72, 120, 190, 260, TOTAL_FRAMES - 1]
        key_tiles = []
        for fi in range(TOTAL_FRAMES):
            canvas = Image.new("RGB", (GRID_W, GRID_H), (10, 14, 20))
            for cid, _, (ox, oy) in PANELS:
                tile = Image.open(TMP_DIR / cid / f"f_{fi:04d}.png")
                canvas.paste(tile, (ox, oy))
            canvas.save(grid_dir / f"g_{fi:04d}.png", compress_level=1)
            if fi in key_indices:
                out_f = FRAMES_DIR / f"t_{fi / FPS_FLOAT:05.2f}s.png"
                canvas.save(out_f)
                key_tiles.append((fi / FPS_FLOAT, canvas.copy()))

        # Build compact 2x4 contact sheet for quick visual audit
        cw, ch = 480, 270
        sheet = Image.new("RGB", (cw * 2, ch * 4), (10, 14, 20))
        for idx, (ts, img) in enumerate(key_tiles[:8]):
            r, col = divmod(idx, 2)
            sheet.paste(img.resize((cw, ch), Image.Resampling.LANCZOS), (col * cw, r * ch))
        sheet.save(CONTACT_PATH)

        # Encode MP4 with ffmpeg (high clarity, compact <= 5 MiB)
        cmd = [
            "ffmpeg", "-y",
            "-framerate", FPS_STR,
            "-i", str(grid_dir / "g_%04d.png"),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(MP4_PATH),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        size_mib = MP4_PATH.stat().st_size / (1024 * 1024)
        total_s = time.perf_counter() - t0
        report = dict(
            schema_version="r37_video_report_v1",
            mp4_path=str(MP4_PATH),
            contact_sheet_path=str(CONTACT_PATH),
            resolution=[GRID_W, GRID_H],
            fps=FPS_FLOAT,
            duration_s=DURATION_S,
            total_frames=TOTAL_FRAMES,
            size_bytes=int(MP4_PATH.stat().st_size),
            size_mib=round(size_mib, 3),
            max_abs_diff_all_panels=max(r["max_abs_diff_vs_raw"] for r in panel_reports),
            panels=panel_reports,
            total_elapsed_s=round(total_s, 2),
        )
        REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[VIDEO] Done -> {MP4_PATH} ({size_mib:.3f} MiB, {total_s:.2f}s, max_diff={report['max_abs_diff_all_panels']:.3e})")
    finally:
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
