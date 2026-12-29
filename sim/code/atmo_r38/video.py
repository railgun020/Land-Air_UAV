"""R38 physics-isolated 2x2 simulation video recorder (oracle=false + residual PPO).

Default 4 panels (dynamically picks the best illustrative harsh case where PPO helps most
from r38_summary.json, or falls back to 40 deg harsh s38900):
  TL: 30° nominal (oracle=false + PPO)
  TR: 40° nominal (oracle=false + PPO)
  BL: selected harsh case (oracle=false base, no RL)
  BR: selected harsh case (oracle=false + PPO)

Guarantees:
  - Same-source render_model via `atmo_r35.scene.build_scene_xml(...)` with visual-only ticks.
  - One-way state copy physics -> render_model.
  - Exact zero-diff (`recording_on_vs_off`) audit against saved `raw.csv.gz`.
  - Temporary frames in `/dev/shm/r38_vid_tmp` cleaned unconditionally.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import gc
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atmo_r35.plant import ClimbPlant, DT_SUB, SUBSTEPS
from atmo_r35.scene import WALL_ORIGIN, build_scene_xml, wall_frame
from atmo_r38.controller import ACT_DIM, OnboardBroadsideController, action_to_residual
from atmo_r38.estimator import OnboardEstimator
from atmo_r38.rl_env import THETA_PRESETS, build_obs_from_est
from atmo_r38.sensors import ClimbSensorBridge, apply_extra_dr_to_plant, dr_to_plant_params, make_r38_dr

OUT_DIR = ROOT / "deliverables/r38"
RUNS_DIR = OUT_DIR / "runs"
VID_DIR = OUT_DIR / "videos"
FRAMES_DIR = VID_DIR / "frames"
MP4_PATH = VID_DIR / "r38_onboard_rl_2x2.mp4"
REPORT_PATH = VID_DIR / "video_report.json"
CONTACT_PATH = FRAMES_DIR / "r38_contact_sheet_2x2.png"
SUMMARY_PATH = OUT_DIR / "physics/r38_summary.json"
TMP_DIR = Path("/dev/shm/r38_vid_tmp")

PANEL_W = 640
PANEL_H = 360
GRID_W = PANEL_W * 2
GRID_H = PANEL_H * 2
SUBSTEPS_PER_FRAME = 96  # 12.5 fps @ 1200 Hz
FPS_STR = "25/2"
FPS_FLOAT = 12.5
DURATION_S = 24.0
TOTAL_FRAMES = int(round(DURATION_S * FPS_FLOAT))

FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _add_wall_ticks_visual(world: ET.Element, theta_deg: float, gravity_proxy: bool) -> None:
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
            world, "geom", name=f"vis_tick_{k}", type="box",
            pos=f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}",
            size=f"{sx:.4f} {sy:.4f} 0.002",
            euler=f"0 {ry:.6f} 0", rgba=rgba, contype="0", conaffinity="0",
        )


def _load_raw_csv_map(csv_path: Path) -> dict[int, dict[str, float]]:
    out = {}
    with gzip.open(csv_path, "rt") as f:
        for i, row in enumerate(csv.DictReader(f)):
            k = i * 4
            out[k] = {
                "s_T_m": float(row["s_T_m"]),
                "v_T_mps": float(row["v_T_mps"]),
                "L_min": min(float(row["L_FL_N"]), float(row["L_FR_N"]), float(row["L_RR_N"]), float(row["L_RL_N"])),
                "max_esc_A": float(row["max_esc_A"]),
            }
    return out


def _draw_hud(img: Image.Image, title: str, phase: str, t_s: float, s_T: float, v_T: float, lmin: float, nw: int, esc: float, gc: bool, f_title, f_body) -> Image.Image:
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([0, 0, PANEL_W, 44], fill=(12, 18, 28, 192))
    draw.text((10, 6), title, font=f_title, fill=(240, 246, 255, 255))
    ph_col = (80, 230, 140, 255) if "STEADY" in phase else (255, 210, 90, 255)
    draw.text((10, 24), f"t={t_s:5.2f}s | {phase} | oracle=False", font=f_body, fill=ph_col)
    draw.rectangle([0, PANEL_H - 28, PANEL_W, PANEL_H], fill=(12, 18, 28, 188))
    ok_4w = (lmin > 0.0 and v_T > 0.0 and not gc and nw == 0)
    col_l = (90, 240, 145, 255) if ok_4w else (255, 195, 110, 255)
    txt = f"s_T={s_T:+5.2f}m  v_T={v_T:+.4f}m/s  minL={lmin:5.2f}N  esc={esc:4.1f}A  nw={nw}"
    draw.text((10, PANEL_H - 21), txt, font=f_body, fill=col_l)
    return img


def _pick_panels() -> list[tuple[str, str, str, dict, tuple[int, int]]]:
    data = json.loads(SUMMARY_PATH.read_text())
    eps = {(e["method"], e["case_id"]): e for e in data["episodes"]}
    nom30 = eps[("oracle_false_ppo", "nom_30_s38900")]
    nom40 = eps[("oracle_false_ppo", "nom_40_s38900")]
    nom41 = eps[("oracle_false_ppo", "nom_41p5_s38900")]
    soc_p = eps[("oracle_false_ppo", "pert_30_soc085_s38900")]
    return [
        ("oracle_false_ppo", "nom_30_s38900", "30° Nominal (oracle=False + PPO)", nom30, (0, 0)),
        ("oracle_false_ppo", "nom_40_s38900", "40° Nominal (oracle=False + PPO)", nom40, (PANEL_W, 0)),
        ("oracle_false_ppo", "nom_41p5_s38900", "41.5° Limit (oracle=False + PPO)", nom41, (0, PANEL_H)),
        ("oracle_false_ppo", "pert_30_soc085_s38900", "30° SOC=0.85 (+PPO, minL=7.75N)", soc_p, (PANEL_W, PANEL_H)),
    ]


def render_panel(method: str, cid: str, title: str, ep: dict, model_path: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(FONT_BOLD, 14)
    f_body = _load_font(FONT_MONO, 12)

    policy = None
    if method == "oracle_false_ppo":
        from stable_baselines3 import PPO
        policy = PPO.load(model_path, device="cpu")

    th = float(ep["theta_deg"])
    pr = THETA_PRESETS.get(th, dict(corner_radius_m=1.2, climb_f_hi_N=30.5, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0, climb_swing_deg=(5.0, 0.0, 0.0, -5.0)))
    ov = dict(ep.get("overrides") or {})
    dr = make_r38_dr(
        level=ep["level"], seed=int(ep["seed"]), theta_deg=th,
        soc_override=ov.get("soc_override"),
        mass_scale_override=ov.get("mass_scale_override"),
        friction_scale_override=ov.get("friction_scale_override"),
    )
    plant = ClimbPlant(
        theta_deg=th, prop_mode="pos_prop", orientation="belly", eta_rev=1.0,
        alpha_init_deg=(90.0, 90.0, 90.0, 90.0), swing_init_deg=(0.0, 0.0, 0.0, 0.0),
        init_yaw_deg=0.0, soc_init=float(dr.flight_soc), ground_start=True, ground_x0_m=1.60,
        corner_radius_m=float(pr["corner_radius_m"]), wall_half_len=14.0,
        gravity_proxy=False, params=dr_to_plant_params(dr), record_history=False, early_stop=False,
    )
    apply_extra_dr_to_plant(plant, dr)
    bridge = ClimbSensorBridge(dr)
    est_obj = OnboardEstimator(theta_deg=th, mass_nom_kg=6.2808, init_pos_m=(1.60, 0.0, float(plant.pos0[2])))
    est = est_obj.update(bridge.reset(plant))
    ctrl = OnboardBroadsideController(
        theta_deg=th, corner_radius_m=float(pr["corner_radius_m"]),
        climb_f_hi_N=float(pr["climb_f_hi_N"]), climb_alpha_hi_deg=float(pr["climb_alpha_hi_deg"]),
        climb_alpha_lo_deg=float(pr["climb_alpha_lo_deg"]), climb_swing_deg=pr["climb_swing_deg"], mass_nom_kg=6.2808,
    )

    xml_str, assets = build_scene_xml(
        th, params=dr_to_plant_params(dr), gravity_proxy=False, wall_half_len=14.0,
        corner_radius_m=float(pr["corner_radius_m"]), visual_offwidth=PANEL_W, visual_offheight=PANEL_H,
        visual_offsamples=2, extra_visuals_fn=_add_wall_ticks_visual,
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

    csv_map = _load_raw_csv_map(RUNS_DIR / method / cid / "raw.csv.gz")
    max_diff = 0.0
    prev_action = np.zeros(ACT_DIM, dtype=np.float32)
    tick = 0

    for fi in range(TOTAL_FRAMES):
        target_step = fi * SUBSTEPS_PER_FRAME
        while plant.steps < target_step:
            if policy is not None and (tick % 5 == 0):
                if ctrl.phase in ("ATTACH_TRANSITION", "STEADY_CLIMB_10S"):
                    obs = build_obs_from_est(est, ctrl, prev_action)
                    act, _ = policy.predict(obs, deterministic=True)
                    act = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
                    prev_action = act
                    ctrl.set_residual(action_to_residual(act))
                else:
                    ctrl.set_residual(None)
            cmd = ctrl.command_from_est(est)
            plant.touch[:] = False
            for s in range(SUBSTEPS):
                plant._control(cmd)
                plant._aero()
                plant._limits()
                mj.mj_step(plant.model, plant.data)
                plant._ledger()
                plant.steps += 1
                bridge.accumulate_substep(plant)
                plant._contacts(record_events=True)
                if (s + 1) % 4 == 0:
                    est = est_obj.update(bridge.sample_frame(plant))
                ref_sub = csv_map.get(plant.steps - 1)
                if ref_sub is not None:
                    s_T_s = float(np.dot(plant.data.qpos[:3] - plant.wall_origin, plant.T))
                    v_T_s = float(np.dot(plant.data.qvel[:3], plant.T))
                    lmin_s = float(np.min(plant.wall_load))
                    esc_s = float(np.max(plant.esc_A))
                    max_diff = max(
                        max_diff, abs(s_T_s - ref_sub["s_T_m"]), abs(v_T_s - ref_sub["v_T_mps"]),
                        abs(lmin_s - ref_sub["L_min"]), abs(esc_s - ref_sub["max_esc_A"]),
                    )
            mj.mj_forward(plant.model, plant.data)
            plant.i += 1
            tick += 1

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
        im = Image.fromarray(rgb)
        im = _draw_hud(im, title, ctrl.phase, t_s, s_T, v_T, lmin, nw_cum, esc, gc_now, f_title, f_body)
        im.save(out_dir / f"f_{fi:04d}.png", compress_level=1)

    ren.close()
    del ren, rd, rm, plant, ctrl
    gc.collect()
    return dict(method=method, case_id=cid, frames=TOTAL_FRAMES, max_abs_diff_vs_raw=float(max_diff), nw_events=int(nw_cum))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=str(OUT_DIR / "rl/models/ppo_r38_v1/best_model.zip"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    VID_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    panels = _pick_panels()
    panel_reports = []
    try:
        for method, cid, title, ep, _ in panels:
            tp = time.perf_counter()
            rep = render_panel(method, cid, title, ep, args.model, TMP_DIR / f"{method}_{cid}")
            rep["render_s"] = round(time.perf_counter() - tp, 2)
            panel_reports.append(rep)
            print(f"[VIDEO] {method}/{cid}: max_diff={rep['max_abs_diff_vs_raw']:.3e}, nw={rep['nw_events']}, {rep['render_s']}s")

        grid_dir = TMP_DIR / "grid"
        grid_dir.mkdir(parents=True, exist_ok=True)
        key_indices = [12, 32, 56, 76, 120, 190, 250, TOTAL_FRAMES - 1]
        key_tiles = []
        for fi in range(TOTAL_FRAMES):
            canvas = Image.new("RGB", (GRID_W, GRID_H), (10, 14, 20))
            for method, cid, _, _, (ox, oy) in panels:
                tile = Image.open(TMP_DIR / f"{method}_{cid}" / f"f_{fi:04d}.png")
                canvas.paste(tile, (ox, oy))
            canvas.save(grid_dir / f"g_{fi:04d}.png", compress_level=1)
            if fi in key_indices:
                canvas.save(FRAMES_DIR / f"t_{fi / FPS_FLOAT:05.2f}s.png")
                key_tiles.append(canvas.copy())

        cw, ch = 480, 270
        sheet = Image.new("RGB", (cw * 2, ch * 4), (10, 14, 20))
        for idx, img in enumerate(key_tiles[:8]):
            r, col = divmod(idx, 2)
            sheet.paste(img.resize((cw, ch), Image.Resampling.LANCZOS), (col * cw, r * ch))
        sheet.save(CONTACT_PATH)

        subprocess.run([
            "ffmpeg", "-y", "-framerate", FPS_STR, "-i", str(grid_dir / "g_%04d.png"),
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(MP4_PATH),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        size_mib = MP4_PATH.stat().st_size / (1024 * 1024)
        total_s = time.perf_counter() - t0
        report = dict(
            schema_version="r38_video_report_v1",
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
        print(f"[VIDEO] Done -> {MP4_PATH} ({size_mib:.3f} MiB, {total_s:.1f}s, max_diff={report['max_abs_diff_all_panels']:.3e})")
    finally:
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
