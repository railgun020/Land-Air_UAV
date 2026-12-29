"""Record a MuJoCo qpos trajectory to a 25 fps MP4 (EGL offscreen render + system ffmpeg).

Pipeline
    npz["qpos"]  ->  mujoco.Renderer (MUJOCO_GL=egl, 640x480)  ->  f_00000.jpg ...
                 ->  system ffmpeg (libx264, yuv420p)            ->  <out>.mp4

The camera follows the root body every frame: distance 2.0 m, elevation -18 deg,
azimuth 40 deg (same framing as view_split.py, whose prettify()/framebuffer
helpers are reused here).  Only mjModel fields are brightened in memory; no XML
file is touched and no physics runs, so the recorded numbers are unaffected.

Frame timing
    mode "time"  (default, used for the deliverable videos): qpos is resampled on
        an exact 1/fps grid using the recorded t, so the MP4 lasts the recorded
        duration.  qpos[0:7] (free joint) is nlerp-ed and normalised; hinge
        coordinates are linearly interpolated.  This interpolates the playback
        only -- the simulation is never re-run.
    mode "frame": one recorded state per video frame (no resampling).  A 20 Hz
        recording then plays 1.25x faster than real time.

Usage (from mujoco_sim; MUJOCO_GL=egl is forced below):
    python record.py --npz out/landing_mujoco_ge.npz --model atmo.xml --tint vehicle --grey-floor --out out/videos/landing.mp4 --still out/videos/frames/landing.png --still-at 4.9
    python record.py --npz out/demo_takeoff.npz --model atmo.xml --tint vehicle --grey-floor --out out/videos/takeoff.mp4 --still out/videos/frames/takeoff.png --still-at 6.0
    python record.py --npz out/demo_slope.npz --model atmo_slope.xml --tint vehicle --grey-floor --out out/videos/slope.mp4 --still out/videos/frames/slope.png --still-at 10.7
    python record.py --npz out/demo_split.npz --split-look --slope auto --out out/videos/split.mp4 --still out/videos/frames/split.png
    python record.py --report        # ffprobe table for the four MP4s

--slope auto reads slope_deg from the demo_split summary and picks
atmo_split_slope.xml (25 deg) or atmo_split_slope<N>.xml, exactly like
view_split.py --slope.  After re-running demo_split.py, refresh split.mp4
with the one-line command above.

Options: --fps 25 --size 640x480 --azimuth 40 --elevation -18 --distance 2.0
         --lookat-z-min 0.25 --mode time|frame --quality 88 --crf 18
         --frame-dir DIR (reuse a scratch dir; default out/videos/_frames)
         --keep-frames --max-frames N --still PNG --still-at SECONDS
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")      # MUST precede import mujoco

import numpy as np
import mujoco

sys.path.insert(0, HERE)
import view_split as VS                       # prettify / fit_framebuffer / close_renderer

OUTD = os.path.join(HERE, "out")
VIDEOD = os.path.join(OUTD, "videos")
FRAMED = os.path.join(VIDEOD, "frames")
SCRATCH = os.path.join(VIDEOD, "_frames")


def free_joint_quat_adr(model):
    """qpos address of each free joint's quaternion (position is adr, quat adr+3).

    The old helper returned the position address and the caller then treated the
    four numbers [x, y, z, qw] as a quaternion.  That both flipped positions and
    normalised them, scaling the whole trajectory whenever the robot moved away
    from the origin.  Keep this helper strictly about the quaternion block.
    """
    out = []
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            out.append(int(model.jnt_qposadr[j]) + 3)
    return out


def resample(qpos, t, model, fps, mode="time"):
    """Return (frames, note): qpos sampled at exactly 1/fps when t is usable."""
    qpos = np.asarray(qpos, dtype=float)
    n = len(qpos)
    if qpos.ndim != 2 or qpos.shape[1] != model.nq:
        raise SystemExit("qpos shape %r does not match model nq=%d"
                         % (qpos.shape, model.nq))
    if mode == "frame":
        return qpos.copy(), "frame mode (1 recorded state = 1 video frame)"
    if t is None or len(t) != n or n < 2:
        return qpos.copy(), "no usable t vector, frame mode"

    t = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
        return qpos.copy(), "non-monotonic t, frame mode"

    durt = float(t[-1] - t[0])
    nf = int(np.ceil(durt * fps - 1e-9)) + 1
    grid = t[0] + np.arange(nf, dtype=float) / float(fps)
    grid = np.clip(grid, t[0], t[-1])
    j = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, n - 2)
    a = np.clip((grid - t[j]) / (t[j + 1] - t[j]), 0.0, 1.0)

    # make quaternion signs continuous, otherwise nlerp takes the long way round
    qs = qpos.copy()
    for adr in free_joint_quat_adr(model):
        for k in range(1, n):
            if np.dot(qs[k, adr:adr + 4], qs[k - 1, adr:adr + 4]) < 0.0:
                qs[k, adr:adr + 4] *= -1.0

    out = qs[j] + a[:, None] * (qs[j + 1] - qs[j])
    for adr in free_joint_quat_adr(model):
        q = out[:, adr - 3:adr + 1]
        nn = np.linalg.norm(q, axis=1)
        nn[nn < 1e-12] = 1.0
        out[:, adr:adr + 4] = q / nn[:, None]
    note = ("time resample: %d recorded states, t=%.2f..%.2f s -> %d frames"
            % (n, t[0], t[-1], nf))
    return out, note


def _under(model, g, body_name):
    """True when geom g lives in the subtree of the body called body_name."""
    b = int(model.geom_bodyid[g])
    while b > 0:
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) == body_name:
            return True
        b = int(model.body_parentid[b])
    return False


def vehicle_tint(model, grey_floor=False):
    """Readable in-memory colours for atmo.xml / atmo_slope.xml (cosmetic only).

    The stock wheels are rgba 0.12 (near black), the arms 0.6 and the floor the
    default blue; under the dim headlight the robot turned into black blobs in
    the EGL frames.  The armL subtree is painted blue and armR orange -- the
    same visual language view_split uses for front/rear -- so the pose and the
    spinning wheels stay readable.  Only mjModel.geom_rgba changes here: no XML
    is edited and no physics/dynamics field is touched.
    """
    left = {"arm": (0.24, 0.52, 0.95, 1.0), "wheel": (0.34, 0.62, 1.00, 1.0),
            "rotor": (0.18, 0.36, 0.72, 1.0)}
    right = {"arm": (0.95, 0.55, 0.15, 1.0), "wheel": (1.00, 0.68, 0.30, 1.0),
             "rotor": (0.72, 0.38, 0.10, 1.0)}
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        typ = int(model.geom_type[g])
        rgba = None
        if name == "floor":
            if grey_floor:
                rgba = (0.58, 0.60, 0.63, 1.0)
        elif name == "ramp":
            rgba = (0.66, 0.64, 0.58, 1.0)   # lighter than the grey floor
        elif name == "base_geom":
            rgba = (0.86, 0.87, 0.90, 1.0)
        else:
            for body, pal in (("armL", left), ("armR", right)):
                if not _under(model, g, body):
                    continue
                if typ == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                    rgba = pal["arm"]
                elif name.startswith("rotor"):
                    rgba = pal["rotor"]
                else:
                    rgba = pal["wheel"]
                break
        if rgba is not None:
            model.geom_rgba[g] = rgba


def set_cam(cam, data, azimuth=40.0, elevation=-18.0, distance=2.0,
            z_min=0.25, track_y=False):
    """Follow the root body; same look as view_split.set_cam()."""
    y = float(data.qpos[1]) if track_y else 0.0
    cam.lookat[:] = [float(data.qpos[0]), y,
                     max(float(data.qpos[2]), float(z_min))]
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)


def clear_frames(d):
    if not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
        return 0
    killed = 0
    for fn in os.listdir(d):
        if fn.startswith("f_") and fn.endswith(".jpg"):
            os.remove(os.path.join(d, fn))
            killed += 1
    return killed


def render_frames(model, data, frames, frame_dir, size, quality, cam_kw, log_every=0):
    """Write one JPEG per state; returns the number of files written."""
    from PIL import Image

    w, h = size
    VS.fit_framebuffer(model, w, h)
    r = mujoco.Renderer(model, h, w)
    cam = mujoco.MjvCamera()
    n = 0
    try:
        for q in frames:
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            set_cam(cam, data, **cam_kw)
            r.update_scene(data, cam)
            img = r.render()
            p = os.path.join(frame_dir, "f_%05d.jpg" % n)
            Image.fromarray(img).save(p, format="JPEG", quality=int(quality))
            n += 1
            if log_every and n % log_every == 0:
                print("[record]   %d/%d frames" % (n, len(frames)), flush=True)
    finally:
        VS.close_renderer(r)
    return n


def encode(frame_dir, out_mp4, fps, nframes, crf=18, preset="medium"):
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-framerate", "%g" % fps, "-start_number", "0",
           "-i", os.path.join(frame_dir, "f_%05d.jpg"),
           "-frames:v", str(int(nframes)),
           "-c:v", "libx264", "-preset", preset, "-crf", str(int(crf)),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4]
    subprocess.run(cmd, check=True)
    return out_mp4


def probe(mp4):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
           "-show_entries",
           "stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration",
           "-show_entries", "format=duration,size", "-of", "json", mp4]
    out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True).stdout
    js = json.loads(out)
    st = (js.get("streams") or [{}])[0]
    fm = js.get("format") or {}
    num, _, den = str(st.get("avg_frame_rate", "0/1")).partition("/")
    try:
        rate = float(num) / float(den or 1)
    except Exception:
        rate = 0.0
    return {"file": os.path.abspath(mp4),
            "codec": st.get("codec_name"),
            "width": int(st.get("width", 0)),
            "height": int(st.get("height", 0)),
            "frames": int(st.get("nb_read_frames", 0)),
            "fps": rate,
            "duration": float(fm.get("duration") or st.get("duration") or 0.0),
            "size": int(fm.get("size") or os.path.getsize(mp4))}


def extract_still(mp4, png, at_s):
    os.makedirs(os.path.dirname(os.path.abspath(png)), exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", "%.3f" % at_s, "-i", mp4, "-frames:v", "1", png]
    subprocess.run(cmd, check=True)
    return png


def npz_slope(z, default=25.0):
    """slope_deg from the summary array that demo_split.py stores in its npz."""
    try:
        return float(dict((str(k), str(v)) for k, v in z["summary"])["slope_deg"])
    except Exception:
        return float(default)


def split_model(slope):
    """Same file naming view_split.load() uses."""
    if abs(float(slope) - 25.0) < 1e-6:
        return "atmo_split_slope.xml"
    return "atmo_split_slope%d.xml" % round(float(slope))


def report(files):
    rows = []
    for p in files:
        if not os.path.exists(p):
            rows.append({"file": p, "missing": True})
            continue
        rows.append(probe(p))
    w = max([len(os.path.basename(r["file"])) for r in rows] + [4])
    print("%-*s %8s %10s %12s %12s" % (w, "file", "frames", "duration", "size", "resolution"))
    print("-" * (w + 46))
    for r in rows:
        if r.get("missing"):
            print("%-*s %8s %10s %12s %12s" % (w, os.path.basename(r["file"]), "-", "-", "-", "MISSING"))
            continue
        print("%-*s %8d %9.2fs %9.2f MB %12s"
              % (w, os.path.basename(r["file"]), r["frames"], r["duration"],
                 r["size"] / 1048576.0, "%dx%d @ %.0ffps" % (r["width"], r["height"], r["fps"])))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Render recorded qpos to 25 fps MP4.")
    ap.add_argument("--npz", help="npz with qpos (and optionally t)")
    ap.add_argument("--model", default="atmo.xml", help="MJCF, relative to mujoco_sim/")
    ap.add_argument("--out", help="output .mp4")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--size", default="640x480", help="WxH")
    ap.add_argument("--azimuth", type=float, default=40.0)
    ap.add_argument("--elevation", type=float, default=-18.0)
    ap.add_argument("--distance", type=float, default=2.0)
    ap.add_argument("--lookat-z-min", type=float, default=0.25)
    ap.add_argument("--track-y", action="store_true", help="also follow qpos[1] (default y=0)")
    ap.add_argument("--mode", default="time", choices=["time", "frame"])
    ap.add_argument("--quality", type=int, default=88, help="JPEG quality")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--frame-dir", default="", help="scratch dir for JPEGs (reused if given)")
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--split-look", action="store_true",
                    help="view_split cosmetics (front blue / rear orange tint)")
    ap.add_argument("--tint", default="none", choices=["none", "vehicle"],
                    help="brighten the vehicle geom colours in memory (cosmetic)")
    ap.add_argument("--grey-floor", action="store_true",
                    help="with --tint vehicle: neutral grey floor (no ramp models)")
    ap.add_argument("--still", default="", help="also write one PNG frame from the MP4")
    ap.add_argument("--still-at", type=float, default=-1.0,
                    help="time of the still in seconds (default: 60% of the clip)")
    ap.add_argument("--slope", default="",
                    help="pick the split model from a slope in degrees, or 'auto' "
                         "(reads slope_deg from the npz summary, like view_split --slope)")
    ap.add_argument("--report", action="store_true", help="ffprobe table for out/videos/*.mp4")
    a = ap.parse_args()

    if a.report:
        names = ["landing.mp4", "takeoff.mp4", "slope.mp4", "split.mp4"]
        report([os.path.join(VIDEOD, n) for n in names])
        return

    if not a.npz or not a.out:
        ap.error("--npz and --out are required (or use --report)")
    w, h = (int(v) for v in str(a.size).lower().replace(",", "x").split("x"))

    z = np.load(os.path.expanduser(a.npz))
    if "qpos" not in z:
        raise SystemExit("npz %s has no qpos key (run the demo with --save-qpos)" % a.npz)

    model_name = a.model
    if a.slope:
        slope = npz_slope(z) if str(a.slope).lower() == "auto" else float(a.slope)
        model_name = split_model(slope)
        print("[record] npz slope %g deg -> model %s" % (slope, model_name))
    model_path = model_name if os.path.isabs(model_name) else os.path.join(HERE, model_name)
    if not os.path.exists(model_path):
        raise SystemExit("model %s not found (is that slope recorded?)" % model_path)
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    VS.prettify(model)      # in-memory lighting/tint only (no physics, no XML edit)
    if a.tint == "vehicle" and not a.split_look:
        vehicle_tint(model, grey_floor=a.grey_floor)
    frames, note = resample(z["qpos"], z["t"] if "t" in z else None,
                            model, a.fps, a.mode)
    if a.max_frames:
        frames = frames[:a.max_frames]
    print("[record] %s -> %s" % (os.path.basename(a.npz), a.out))
    print("[record] model=%s nq=%d, %s" % (os.path.basename(model_path), model.nq, note))

    scratch = os.path.expanduser(a.frame_dir) if a.frame_dir else SCRATCH
    os.makedirs(scratch, exist_ok=True)
    clear_frames(scratch)
    cam_kw = dict(azimuth=a.azimuth, elevation=a.elevation, distance=a.distance,
                  z_min=a.lookat_z_min, track_y=a.track_y)
    t0 = os.times().elapsed
    n = render_frames(model, data, frames, scratch, (w, h), a.quality, cam_kw,
                      log_every=100)
    print("[record] rendered %d JPEGs in %.1f s" % (n, os.times().elapsed - t0),
          flush=True)
    encode(scratch, a.out, a.fps, n, a.crf)
    info = probe(a.out)
    print("[record] ffprobe: %d frames, %.3f s, %dx%d @ %.3f fps, %.2f MB"
          % (info["frames"], info["duration"], info["width"], info["height"],
             info["fps"], info["size"] / 1048576.0))

    if a.still:
        at = a.still_at if a.still_at >= 0 else 0.6 * info["duration"]
        at = min(max(at, 0.0), max(info["duration"] - 0.04, 0.0))
        extract_still(a.out, a.still, at)
        print("[record] still: %s @ %.2f s" % (a.still, at))

    if not a.keep_frames and not a.frame_dir:
        if os.path.abspath(scratch) == os.path.abspath(SCRATCH):
            shutil.rmtree(scratch, ignore_errors=True)
    print("[record] DONE", a.out)


if __name__ == "__main__":
    main()
