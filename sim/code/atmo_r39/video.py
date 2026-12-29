"""R39 2x2 split-screen comparison videos + recording_on_vs_off zero-bias verification.

Outputs (under deliverables/r39/videos/):
  - r39_amphib_vs_quad_scenes_2x2.mp4   (1280x720, h264 yuv420p, 10 fps, <= 5.0 MiB)
  - r39_perch_wind_2x2.mp4              (1280x720, h264 yuv420p, 10 fps, <= 5.0 MiB)
  - video_report.json
  - frames/r39_contact_sheet_2x2.png, r39_perch_wind_contact_sheet.png (+ raw keyframes)

Rendering runs strictly serially: one MjModel + one mj.Renderer alive at a time.
Temp files live in /dev/shm/r39_vid_tmp and are removed on successful completion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

# Prefer EGL offscreen rendering; allow override via CLI / env.
if "--gl" in sys.argv:
    os.environ["MUJOCO_GL"] = sys.argv[sys.argv.index("--gl") + 1]
else:
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atmo_r39.avionics_bridge import R39AvionicsBridge
from atmo_r39.controllers import R39AmphibController, R39QuadController
from atmo_r39.models import get_scene_spec
from atmo_r39.plant import R39Plant, SUBSTEPS

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "deliverables/r39/videos"
FRAMES_DIR = OUT_DIR / "frames"
TMP_DIR = Path("/dev/shm/r39_vid_tmp")
RAW_JSON = ROOT / "deliverables/r39/physics/r39_raw_results.json"

TILE_W, TILE_H = 640, 360
VID_W, VID_H = 1280, 720
FPS = 10
CTRL_HZ = 50
FRAMES_EVERY_CTRL = CTRL_HZ // FPS  # 5 ctrl frames -> every 0.10 s sim time
MAX_SIZE_BYTES = int(5.0 * 1024 * 1024)

FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


F_TITLE = _font(FONT_BOLD_PATH, 14)
F_BODY = _font(FONT_BOLD_PATH, 13)
F_REG = _font(FONT_REG_PATH, 12)
F_MONO = _font(FONT_MONO_PATH, 13)
F_BADGE = _font(FONT_BOLD_PATH, 13)

MODE_COLORS = {
    "ROLL": (34, 197, 94),
    "FLY": (56, 189, 248),
    "TO_AIR": (249, 115, 22),
    "TO_GROUND": (250, 204, 21),
    "HOVER": (129, 140, 248),
    "HOVER_WAIT": (167, 139, 250),
    "LAND": (250, 204, 21),
    "LANDED_OFF": (148, 163, 184),
    "PERCH_WAIT_OFF": (167, 139, 250),
    "ROLL_TO_PERCH": (74, 222, 128),
    "ROLL_REPOS": (74, 222, 128),
    "FLY_TO_PERCH": (56, 189, 248),
    "FLY_REPOS": (56, 189, 248),
}


def apply_render_visual_tweaks(plant: R39Plant) -> None:
    """Visual-only alpha tweaks (model.geom_rgba never affects physics; verified below)."""
    m = plant.model
    tweaks: dict[str, tuple[float, float, float, float]] = {}
    if plant.scene_id == "low_ceiling_narrow":
        # Make camera-side wall and ceiling highly transparent so wheels/body/wall bounds are clear
        tweaks["corridor_wall_r"] = (0.30, 0.52, 0.85, 0.12)
        tweaks["corridor_ceiling"] = (0.28, 0.36, 0.48, 0.20)
    elif plant.scene_id in ("adverse_crosswind_strong", "adverse_crosswind_mild"):
        tweaks["wind_wall_r"] = (0.40, 0.55, 0.85, 0.11)
        tweaks["wind_wall_l"] = (0.40, 0.55, 0.85, 0.38)
    for name, rgba in tweaks.items():
        gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            m.geom_rgba[gid] = rgba


# Camera configs: (azimuth, elevation, distance, lookat_dx, lookat_y_gain, lookat_z_offset, lookat_z_min)
CAM_PRESETS: dict[str, dict[str, Any]] = {
    "main_TL": dict(az=66.0, el=-23.0, dist=4.7, dx=0.45, ygain=0.65, zoff=0.15, zmin=0.32, lerp=0.12),
    "main_TR": dict(az=62.0, el=-25.0, dist=3.25, dx=0.40, ygain=0.9, zoff=0.0, zmin=0.28, lerp=0.16),
    "main_BL": dict(az=54.0, el=-21.0, dist=3.75, dx=0.45, ygain=1.0, zoff=0.05, zmin=0.30, lerp=0.16),
    "main_BR": dict(az=68.0, el=-22.0, dist=4.8, dx=0.40, ygain=0.7, zoff=0.05, zmin=0.35, lerp=0.14),
    "aux_TL": dict(az=68.0, el=-22.0, dist=4.5, dx=0.45, ygain=1.0, zoff=0.05, zmin=0.32, lerp=0.14),
    "aux_TR": dict(az=68.0, el=-22.0, dist=4.7, dx=0.45, ygain=1.0, zoff=0.05, zmin=0.32, lerp=0.14),
    "aux_BL": dict(az=70.0, el=-22.0, dist=4.6, dx=0.45, ygain=0.8, zoff=0.10, zmin=0.32, lerp=0.14),
    "aux_BR": dict(az=70.0, el=-22.0, dist=5.0, dx=0.50, ygain=0.85, zoff=0.10, zmin=0.35, lerp=0.14),
}

MAIN_PANELS = [
    dict(
        slot="TL", key="main_TL",
        scene_id="long_range_hybrid", vehicle_mode="amphib", label="AMPHIB",
        role="roll + hop 0.36 m barrier + roll",
        caption="Roll + short hop over 0.36 m step -> goal; ~1.91 Wh",
        duration_s=26.0,
    ),
    dict(
        slot="TR", key="main_TR",
        scene_id="low_ceiling_narrow", vehicle_mode="amphib", label="AMPHIB",
        role="roll under 0.72 m low ceiling",
        caption="0.72 m low roof: wheels roll through; ~0.057 Wh",
        duration_s=26.0,
    ),
    dict(
        slot="BL", key="main_BL",
        scene_id="low_ceiling_narrow", vehicle_mode="quad_lightweight", label="QUAD-LW",
        role="physically stuck at tunnel mouth",
        caption="Stuck at tunnel mouth x=2.51 m -> ~5.83 Wh BLOCK",
        duration_s=26.0,
    ),
    dict(
        slot="BR", key="main_BR",
        scene_id="rough_high_gap_quad_wins", vehicle_mode="quad_lightweight", label="QUAD-LW",
        role="quad wins rough high-gap terrain",
        caption="Honest boundary: quad 1.29 Wh beats amphib 2.31 Wh",
        duration_s=26.0,
    ),
]

AUX_PANELS = [
    dict(
        slot="TL", key="aux_TL",
        scene_id="perch_and_wait", vehicle_mode="amphib", label="AMPHIB",
        role="perch & wait with ground bus off",
        caption="Perch-and-wait (motors off during wait): ~0.09 Wh",
        duration_s=23.4,
    ),
    dict(
        slot="TR", key="aux_TR",
        scene_id="perch_and_wait", vehicle_mode="quad_lw_landed", label="QUAD-LW-land",
        role="fly to perch, land, relaunch",
        caption="Best quad landed-wait baseline: ~1.11 Wh",
        duration_s=23.4,
    ),
    dict(
        slot="BL", key="aux_BL",
        scene_id="adverse_crosswind_strong", vehicle_mode="amphib", label="AMPHIB",
        role="roll through 18.4 N crosswind",
        caption="18.4 N peak crosswind on ground: ~0.08 Wh",
        duration_s=23.4,
    ),
    dict(
        slot="BR", key="aux_BR",
        scene_id="adverse_crosswind_strong", vehicle_mode="quad_lightweight", label="QUAD-LW",
        role="fly through crosswind (drift & tilt)",
        caption="Crosswind flight: 1.65 Wh, dy=1.21 m, tilt 30.7 deg",
        duration_s=23.4,
    ),
]


def _make_controller(spec, vehicle_mode: str, mass_kg: float):
    if vehicle_mode == "amphib":
        return R39AmphibController(spec, mass_kg)
    return R39QuadController(spec, mass_kg, can_land_wait=(vehicle_mode == "quad_lw_landed"))


def _draw_hud(
    img_rgb: np.ndarray,
    p: dict[str, Any],
    tel: dict[str, Any],
) -> bytes:
    im = Image.fromarray(img_rgb).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Top translucent banner
    d.rounded_rectangle((6, 5, TILE_W - 6, 63), radius=7, fill=(10, 16, 26, 218), outline=(70, 88, 110, 160), width=1)
    d.text((14, 10), p["scene_id"], font=F_TITLE, fill=(240, 244, 250, 255))

    # Status badge (top-right)
    status = tel["status"]
    scol = (34, 197, 94) if status == "PASS" else ((239, 68, 68) if status == "BLOCK" else (59, 130, 246))
    bx0, by0, bx1, by1 = TILE_W - 92, 10, TILE_W - 14, 33
    d.rounded_rectangle((bx0, by0, bx1, by1), radius=5, fill=scol + (245,))
    tw = d.textlength(status, font=F_BADGE)
    d.text(((bx0 + bx1 - tw) / 2.0, by0 + 3), status, font=F_BADGE, fill=(255, 255, 255, 255))

    # Line 2: vehicle label + mode pill
    d.text((14, 35), p["label"], font=F_BODY, fill=(148, 210, 255, 255))
    lx = 14 + d.textlength(p["label"], font=F_BODY) + 12
    mode = tel["mode"] or "ROLL"
    mcol = MODE_COLORS.get(mode, (148, 163, 184))
    mw = d.textlength(mode, font=F_BODY) + 16
    d.rounded_rectangle((lx, 33, lx + mw, 56), radius=4, fill=mcol + (235,))
    d.text((lx + 8, 36), mode, font=F_BODY, fill=(10, 16, 26, 255))
    # Role description right of mode pill (truncate to fit before right edge)
    rx = lx + mw + 10
    role_txt = p["role"]
    max_rw = TILE_W - 14 - rx
    while role_txt and d.textlength(role_txt, font=F_REG) > max_rw:
        role_txt = role_txt[:-2]
    d.text((rx, 38), role_txt, font=F_REG, fill=(205, 214, 226, 255))

    # Bottom goal progress bar
    prog = max(0.0, min(1.0, (tel["x"] - tel["start_x"]) / max(1e-6, tel["goal_x"] - tel["start_x"])))
    d.rectangle((6, 284, TILE_W - 6, 289), fill=(15, 23, 34, 210))
    if prog > 0.005:
        d.rectangle((6, 284, 6 + int((TILE_W - 12) * prog), 289), fill=(56, 189, 248, 255))

    # Bottom telemetry panel
    d.rounded_rectangle((6, 291, TILE_W - 6, TILE_H - 5), radius=6, fill=(10, 16, 26, 218), outline=(70, 88, 110, 160), width=1)
    line1 = f"t={tel['t']:5.2f}s   x={tel['x']:5.2f}m   E={tel['wh']:.3f}Wh"
    line1b = f"minV={tel['min_v']:.2f}V  escA={tel['esc_a']:.1f}A"
    d.text((14, 296), line1, font=F_MONO, fill=(240, 244, 250, 255))
    w1 = d.textlength(line1b, font=F_REG)
    d.text((TILE_W - 14 - w1, 297), line1b, font=F_REG, fill=(250, 204, 21, 255))

    if tel.get("extra"):
        cap2 = tel["extra"]
    else:
        cap2 = p["caption"]
    # Keep caption inside tile
    while cap2 and d.textlength(cap2, font=F_REG) > (TILE_W - 28):
        cap2 = cap2[:-2]
    d.text((14, 320), cap2, font=F_REG, fill=(196, 212, 228, 255))

    out = Image.alpha_composite(im, ov).convert("RGB")
    return out.tobytes()


def _fmt_pct_diff(val: float) -> str:
    return f"{val:.3f}"


def simulate_panel(
    p: dict[str, Any],
    ref_map: dict[str, dict[str, Any]],
    for_render: bool = True,
    render: bool = True,
    record_states: bool = True,
) -> dict[str, Any]:
    """Run closed-loop 1200 Hz plant at 50 Hz control. Strictly serial rendering."""
    t_wall0 = time.perf_counter()
    spec = get_scene_spec(p["scene_id"])
    vm = p["vehicle_mode"]
    plant = R39Plant(p["scene_id"], vm, for_render=for_render)
    if for_render and render:
        apply_render_visual_tweaks(plant)

    bridge = R39AvionicsBridge(seed=39000, init_pos=tuple(float(v) for v in plant.pos0))
    ctrl = _make_controller(spec, vm, plant.total_mass_kg)

    renderer = mj.Renderer(plant.model, height=TILE_H, width=TILE_W) if (render and for_render) else None
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cp = CAM_PRESETS[p["key"]]

    pos = np.array([float(plant.data.qpos[0]), float(plant.data.qpos[1]), float(plant.data.qpos[2])])
    look = np.array([pos[0] + cp["dx"], pos[1] * cp["ygain"], max(cp["zmin"], pos[2] + cp["zoff"])])

    duration_s = float(p["duration_s"])
    max_ctrl_steps = int(round(duration_s * CTRL_HZ))

    states: list[tuple[float, float, float, float, float]] = []
    tiles: list[bytes] = []
    x_hist: list[tuple[float, float]] = []

    goal_reached = False
    goal_time_s: float | None = None
    terminated = False
    terminal_reason = ""
    status = "RUN"
    tel: dict[str, Any] = {}

    def make_tel(ck_t: float, done_hold: bool) -> dict[str, Any]:
        nonlocal status
        x_now = float(plant.data.qpos[0])
        y_now = float(plant.data.qpos[1])
        # Physical blockage detection: exclude intentional perch-and-wait stop phases
        wait_modes = ("PERCH_WAIT_OFF", "LANDED_OFF", "HOVER_WAIT", "LAND", "ROLL_TO_PERCH", "FLY_TO_PERCH")
        cur_mode = str(ctrl.mode_label)
        stuck_now = False
        if (
            not goal_reached
            and cur_mode not in wait_modes
            and plant.t_s > 4.0
            and x_now < spec.goal_x_m - 1.0
            and len(x_hist) >= 20
        ):
            x_2s_ago = x_hist[-21][1] if len(x_hist) >= 21 else x_hist[0][1]
            if abs(x_now - x_2s_ago) < 0.15:
                stuck_now = True
        if goal_reached:
            status = "PASS"
        elif plant.flipped or plant.bus_collapse or stuck_now or done_hold:
            status = "BLOCK"
        else:
            status = "RUN"

        extra = None
        if p["scene_id"].startswith("adverse_crosswind"):
            extra = f"Wind Fy={plant.last_wind_vec[1]:+.1f} N (max {plant.max_abs_wind_N:.1f} N) | y={y_now:+.2f} m"
        elif done_hold and goal_reached:
            extra = f"Goal reached at {goal_time_s:.2f}s | " + p["caption"]
        return dict(
            t=float(plant.t_s), x=x_now, mode=str(ctrl.mode_label),
            wh=float(plant.power["flight"]["Wh"] + plant.power["ground"]["Wh"]),
            min_v=float(plant.power["flight"]["min_V"]), esc_a=float(plant.peak_esc_A),
            start_x=float(spec.start_x_m), goal_x=float(spec.goal_x_m),
            status=status, extra=extra,
        )

    def render_tile(done_hold: bool) -> None:
        nonlocal look
        t_arr = np.array([float(plant.data.qpos[0]), float(plant.data.qpos[1]), float(plant.data.qpos[2])])
        target_look = np.array([
            t_arr[0] + cp["dx"],
            t_arr[1] * cp["ygain"],
            max(cp["zmin"], t_arr[2] * 0.55 + cp["zoff"] + 0.12),
        ])
        look = (1.0 - cp["lerp"]) * look + cp["lerp"] * target_look
        cam.lookat[:] = look
        cam.azimuth = cp["az"]
        cam.elevation = cp["el"]
        cam.distance = cp["dist"]
        renderer.update_scene(plant.data, cam)
        rgb = renderer.render()
        tiles.append(_draw_hud(rgb, p, tel if not done_hold else make_tel(plant.t_s, True)))

    # t = 0 initial render
    x_hist.append((0.0, float(pos[0])))
    tel = make_tel(0.0, False)
    if renderer is not None:
        render_tile(False)
    states.append(tuple(float(v) for v in (pos[0], pos[1], pos[2], plant.power["flight"]["Wh"], plant.power["ground"]["Wh"])))

    try:
        for ck in range(max_ctrl_steps):
            if not terminated:
                est = bridge.sample_and_estimate(plant)
                cmd = ctrl.command(est)
                plant.apply_command(cmd["tilt_deg"], cmd["swing_deg"], cmd["wheel_rad_s"], cmd["prop_rad_s"])
                for _ in range(SUBSTEPS):
                    plant.step_substep()

                states.append(tuple(float(v) for v in (
                    plant.data.qpos[0], plant.data.qpos[1], plant.data.qpos[2],
                    plant.power["flight"]["Wh"], plant.power["ground"]["Wh"],
                )))
                x_hist.append((plant.t_s, float(plant.data.qpos[0])))

                x_true = float(plant.data.qpos[0])
                if not goal_reached and x_true >= spec.goal_x_m - 0.22:
                    if p["scene_id"] != "perch_and_wait" or getattr(ctrl, "_perch_done", True):
                        goal_reached = True
                        goal_time_s = float(plant.t_s)
                        terminated = True
                        terminal_reason = "goal_reached"
                if not terminated and plant.flipped and plant.t_s > 0.5:
                    terminated = True
                    terminal_reason = "flipped"
                if not terminated and plant.bus_collapse and float(plant.data.qpos[2]) < 0.08 and vm != "amphib":
                    terminated = True
                    terminal_reason = "bus_collapse"

            if (ck + 1) % FRAMES_EVERY_CTRL == 0 or ck == max_ctrl_steps - 1:
                tel = make_tel(plant.t_s, terminated)
                if renderer is not None:
                    render_tile(terminated)

        # Pad final frame if duration wasn't an exact multiple of 0.1 s
        target_frames = int(round(duration_s * FPS))
        while renderer is not None and len(tiles) < target_frames:
            tel = make_tel(plant.t_s, True)
            render_tile(True)
        tiles = tiles[: max(1, int(round(duration_s * FPS)))]
    finally:
        if renderer is not None:
            renderer.close()
        # Free MjModel / MjData before next panel to guarantee strict serial model occupancy
        del renderer, plant

    tag = f"{p['scene_id']}__{vm}"
    ref = ref_map.get(tag, {})
    info = dict(
        tag=tag,
        scene_id=p["scene_id"],
        vehicle_mode=vm,
        sim_end_t_s=round(float(states[-1][4] * 0 + (len(states) - 1) * 0.02), 3),
        states_array=np.array(states, dtype=np.float64),
        tiles=tiles if render else None,
        goal_reached=bool(goal_reached),
        goal_time_s=round(goal_time_s, 3) if goal_time_s is not None else None,
        final_status=status,
        final_wh=round(float(states[-1][3] + states[-1][4]), 5),
        final_x=round(float(states[-1][0]), 3),
        ref_total_Wh=ref.get("total_Wh"),
        ref_success=ref.get("success"),
        wall_s=round(time.perf_counter() - t_wall0, 2),
    )
    # Exact simulated time from states count: states[0] is t=0, rest each 0.02 s (except if terminated early)
    # Use explicit len * DT_CTRL only for non-terminated steps; states has one entry per executed ctrl step + t=0 entry
    info["sim_steps_executed"] = len(states) - 1
    info["sim_time_s"] = round(info["sim_steps_executed"] / CTRL_HZ, 3)
    del states, x_hist
    return info


def compose_2x2(tiles_per_frame: list[bytes]) -> bytes:
    canvas = Image.new("RGB", (VID_W, VID_H), (12, 16, 24))
    for idx, tb in enumerate(tiles_per_frame):
        r, c = divmod(idx, 2)
        tile = Image.frombytes("RGB", (TILE_W, TILE_H), tb)
        canvas.paste(tile, (c * TILE_W, r * TILE_H))
    d = ImageDraw.Draw(canvas)
    d.rectangle((TILE_W - 2, 0, TILE_W + 1, VID_H), fill=(15, 20, 28))
    d.rectangle((0, TILE_H - 2, VID_W, TILE_H + 1), fill=(15, 20, 28))
    return canvas.tobytes()


def encode_video(frames: list[bytes], out_path: Path) -> dict[str, Any]:
    attempts = [
        ("-crf", "18", "-maxrate", "2800k", "-bufsize", "5600k"),
        ("-crf", "21", "-maxrate", "1800k", "-bufsize", "3600k"),
        ("-crf", "24", "-maxrate", "1350k", "-bufsize", "2700k"),
    ]
    chosen = None
    for i, extra in enumerate(attempts):
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{VID_W}x{VID_H}", "-r", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium",
            *extra,
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for fb in frames:
                proc.stdin.write(fb)
            proc.stdin.close()
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with rc={rc}")
        size_b = out_path.stat().st_size
        print(f"  [encode] attempt {i + 1} -> {out_path.name}: {size_b / (1024*1024):.3f} MiB", flush=True)
        chosen = extra
        if size_b <= int(4.85 * 1024 * 1024):
            break
    # ffprobe verification
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames,bit_rate:format=duration,bit_rate,size",
            "-of", "json", str(out_path),
        ],
        capture_output=True, text=True, check=True,
    )
    pj = json.loads(probe.stdout)
    st = pj["streams"][0]
    fm = pj["format"]
    size_bytes = int(fm.get("size", out_path.stat().st_size))
    info = dict(
        path=str(out_path),
        filename=out_path.name,
        size_bytes=size_bytes,
        size_mib=round(size_bytes / (1024.0 * 1024.0), 4),
        under_5mib=bool(size_bytes <= MAX_SIZE_BYTES),
        width=int(st["width"]),
        height=int(st["height"]),
        codec=st["codec_name"],
        pix_fmt=st["pix_fmt"],
        fps=FPS,
        n_frames=int(st["nb_read_frames"]),
        duration_s=round(float(fm["duration"]), 3),
        bitrate_bps=int(float(fm.get("bit_rate") or st.get("bit_rate") or 0)),
        bitrate_mbps=round(int(float(fm.get("bit_rate") or 0)) / 1e6, 4),
        encoder_options=chosen,
        moov_faststart=True,
    )
    return info


def make_contact_sheet(video_path: Path, stem: str) -> str:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    # Duration from ffprobe
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video_path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip())
    probes = [("20%", "p20", 0.20 * dur), ("50%", "p50", 0.50 * dur), ("80%", "p80", 0.80 * dur), ("END", "end", max(0.0, dur - 0.15))]
    sheet = Image.new("RGB", (VID_W * 2, (VID_H + 34) * 2), (14, 20, 30))
    d = ImageDraw.Draw(sheet)
    for i, (lbl, slug, ts) in enumerate(probes):
        fp = FRAMES_DIR / f"{stem}_{slug}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{ts:.3f}", "-i", str(video_path), "-frames:v", "1", str(fp)],
            check=True,
        )
        im = Image.open(fp).convert("RGB")
        r, c = divmod(i, 2)
        ox, oy = c * VID_W, r * (VID_H + 34)
        sheet.paste(im, (ox, oy + 34))
        d.text((ox + 16, oy + 8), f"{stem}  |  {lbl} checkpoint  (video t = {ts:.2f} s / {dur:.2f} s)", font=_font(FONT_BOLD_PATH, 18), fill=(235, 242, 250))
    out_png = FRAMES_DIR / f"{stem}.png"
    sheet.save(out_png)
    return str(out_png)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gl", default=None, help="MuJoCo GL backend (default egl)")
    ap.add_argument("--skip-aux", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    ref_map = {r["tag"]: r for r in raw["results"]}

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "resolution": [VID_W, VID_H],
        "tile_resolution": [TILE_W, TILE_H],
        "fps": FPS,
        "codec": "h264",
        "pix_fmt": "yuv420p",
        "videos": {},
        "recording_on_vs_off": {},
    }

    # ---------------- Main video ----------------
    print("[R39-video] Running main 2x2 panels (serial)...", flush=True)
    main_sims = []
    for p in MAIN_PANELS:
        s_on = simulate_panel(p, ref_map, for_render=True, render=True)
        s_off = simulate_panel(p, ref_map, for_render=False, render=False)
        arr_on = s_on.pop("states_array")
        arr_off = s_off.pop("states_array")
        n_cmp = min(len(arr_on), len(arr_off))
        diff_fields = np.abs(arr_on[:n_cmp] - arr_off[:n_cmp])
        per_field = diff_fields.max(axis=0).tolist() if n_cmp else [0, 0, 0, 0, 0]
        max_diff = float(diff_fields.max()) if n_cmp else 0.0
        r39_rec = dict(
            scene_id=p["scene_id"],
            vehicle_mode=p["vehicle_mode"],
            tag=s_on["tag"],
            for_render_on=True,
            for_render_off=False,
            compared_fields=["x", "y", "z", "flight_Wh", "ground_Wh"],
            compared_rows=int(n_cmp),
            rows_equal_length=bool(len(arr_on) == len(arr_off)),
            per_field_max_abs_diff={k: float(v) for k, v in zip(["x", "y", "z", "flight_Wh", "ground_Wh"], per_field)},
            max_abs_diff=max_diff,
            zero_bias_pass=bool(max_diff < 1e-12 and len(arr_on) == len(arr_off)),
            sim_end_t_s=s_on["sim_time_s"],
            goal_reached=s_on["goal_reached"],
            goal_time_s=s_on["goal_time_s"],
            final_wh=s_on["final_wh"],
            final_x=s_on["final_x"],
            ref_total_Wh=s_on["ref_total_Wh"],
        )
        report["recording_on_vs_off"][s_on["tag"]] = r39_rec
        print(f"  [main {p['slot']}] {s_on['tag']} end_t={s_on['sim_time_s']}s wh={s_on['final_wh']:.4f} status={s_on['final_status']} rec_max_diff={max_diff:.3e} rows={n_cmp} wall={s_on['wall_s']:.1f}s", flush=True)
        main_sims.append(s_on)
        del s_off, arr_on, arr_off, diff_fields

    n_main = min(len(s["tiles"]) for s in main_sims)
    print(f"[R39-video] Compositing main {n_main} frames...", flush=True)
    main_frames = [compose_2x2([s["tiles"][k] for s in main_sims]) for k in range(n_main)]
    main_mp4 = OUT_DIR / "r39_amphib_vs_quad_scenes_2x2.mp4"
    report["videos"]["main"] = encode_video(main_frames, main_mp4)
    report["videos"]["main"]["panels"] = [s["tag"] for s in main_sims]
    report["videos"]["main"]["contact_sheet"] = make_contact_sheet(main_mp4, "r39_contact_sheet_2x2")
    del main_frames
    for s in main_sims:
        s["tiles"] = None

    # ---------------- Auxiliary video ----------------
    if not args.skip_aux:
        print("[R39-video] Running auxiliary 2x2 panels (serial)...", flush=True)
        aux_sims = []
        for p in AUX_PANELS:
            s_on = simulate_panel(p, ref_map, for_render=True, render=True)
            s_off = simulate_panel(p, ref_map, for_render=False, render=False)
            arr_on = s_on.pop("states_array")
            arr_off = s_off.pop("states_array")
            n_cmp = min(len(arr_on), len(arr_off))
            diff_fields = np.abs(arr_on[:n_cmp] - arr_off[:n_cmp])
            max_diff = float(diff_fields.max()) if n_cmp else 0.0
            report["recording_on_vs_off"][s_on["tag"]] = dict(
                scene_id=p["scene_id"], vehicle_mode=p["vehicle_mode"], tag=s_on["tag"],
                for_render_on=True, for_render_off=False,
                compared_fields=["x", "y", "z", "flight_Wh", "ground_Wh"],
                compared_rows=int(n_cmp), rows_equal_length=bool(len(arr_on) == len(arr_off)),
                max_abs_diff=max_diff,
                zero_bias_pass=bool(max_diff < 1e-12 and len(arr_on) == len(arr_off)),
                sim_end_t_s=s_on["sim_time_s"], goal_reached=s_on["goal_reached"],
                final_wh=s_on["final_wh"], final_x=s_on["final_x"], ref_total_Wh=s_on["ref_total_Wh"],
            )
            print(f"  [aux {p['slot']}] {s_on['tag']} end_t={s_on['sim_time_s']}s wh={s_on['final_wh']:.4f} status={s_on['final_status']} wall={s_on['wall_s']:.1f}s", flush=True)
            aux_sims.append(s_on)
            del s_off, arr_on, arr_off, diff_fields

        n_aux = min(len(s["tiles"]) for s in aux_sims)
        aux_frames = [compose_2x2([s["tiles"][k] for s in aux_sims]) for k in range(n_aux)]
        aux_mp4 = OUT_DIR / "r39_perch_wind_2x2.mp4"
        report["videos"]["aux"] = encode_video(aux_frames, aux_mp4)
        report["videos"]["aux"]["panels"] = [s["tag"] for s in aux_sims]
        report["videos"]["aux"]["contact_sheet"] = make_contact_sheet(aux_mp4, "r39_perch_wind_contact_sheet")
        del aux_frames

    report["all_zero_bias_pass"] = all(v["zero_bias_pass"] for v in report["recording_on_vs_off"].values())
    report["all_under_5mib"] = all(v["under_5mib"] for v in report["videos"].values())
    (OUT_DIR / "video_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R39-video] Wrote {OUT_DIR / 'video_report.json'}", flush=True)
    print(json.dumps(report["videos"], indent=2), flush=True)

    # Cleanup temp dir on success
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        print(f"[R39-video] Removed {TMP_DIR}", flush=True)


if __name__ == "__main__":
    main()
