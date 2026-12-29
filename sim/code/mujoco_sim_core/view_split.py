"""MuJoCo viewer for the split-mode demo (replays out/demo_split.npz, full qpos).

Window mode  (needs a desktop GL/X session -- does NOT work headless):
    ~/项目/机器人/atmo_simv/bin/python view_split.py
    ~/项目/机器人/atmo_simv/bin/python view_split.py --slope 20

Browser stream mode  (EGL offscreen render + MJPEG, no display needed):
    ~/项目/机器人/atmo_simv/bin/python view_split.py --stream 8765
    # then open  http://127.0.0.1:8765
    #   /            page: title + legend + <img> of the stream
    #   /stream.mjpg multipart/x-mixed-replace MJPEG
    #   /status.json {"frames": N, "fps": X, "uptime": S}   (useful for tests)
    # stop with Ctrl-C (or kill); the port is released on exit.

Options:
    --slope DEG     slope of the recorded run               (default 25)
    --size WxH      stream resolution                       (default 640x480)
    --fps N         target render rate for the stream       (default 25)
    --stream PORT   serve MJPEG on 127.0.0.1:PORT instead of opening a window
    --host IP       bind address for --stream               (default 127.0.0.1)
    --max-frames N  render N frames then exit (self-test / CI)

Self-test (headless):
    cd mujoco_sim
    ~/项目/机器人/atmo_simv/bin/python view_split.py --stream 8765 &
    curl -m 5 -o /tmp/x.mjpg http://127.0.0.1:8765/stream.mjpg   # >10 KB, FFD8
    curl -s http://127.0.0.1:8765/status.json                    # fps >= 15
    kill %1

The trajectory is the recorded 50 Hz run: drive -> morph -> trim -> climb -> hold,
looped (709 frames).

Implementation notes / what used to be broken:
  * MUJOCO_GL=egl is set below *before* `import mujoco`.  The EGL context is
    created on, and only ever used from, the main thread: render_loop() runs on
    the main thread and the HTTP server runs on a daemon thread.  HTTP worker
    threads never touch GL -- they only read finished JPEG bytes out of Hub.
  * The original version ran the renderer in a thread and failed silently:
    mujoco.Renderer(m, 560, 900) raised
        ValueError: Image width 900 > framebuffer width 640
    because the model had no <visual><global offwidth/offheight> at all and
    MuJoCo's default offscreen framebuffer is only 640x480.
    The exception killed the daemon render thread, so Hub never received a
    frame, and /stream.mjpg hung at 0 bytes forever (the Condition was fine).
    Fix: --size defaults to 640x480 and fit_framebuffer() raises the model's
    offscreen buffer when a larger --size is requested; render errors now
    surface on the main thread instead of dying in a daemon thread.
  * A slow client never stalls the renderer: Hub keeps only the latest frame
    and clients drop skipped frames (standard MJPEG behaviour).
  * Cosmetics (cosmetic only -- mjModel fields in memory, the XMLs are never
    edited and no physics/number changes): the XML has no <light> and only a
    0.1/0.4 headlight, so offscreen frames came out almost black; prettify()
    brightens the headlight and tints front (blue) / rear (orange) arms+rotors
    so the split -- front wheels down, rear arms at 90 deg -- is readable.
    The camera follows the root at 2.0 m, azimuth 40 deg, elevation -18 deg,
    which frames the robot against the grey ramp instead of empty blue floor.

Verified (25 deg run, this box, headless EGL):
    ~/项目/机器人/atmo_simv/bin/python view_split.py --stream 8731 &
    curl -m 5 -o /tmp/x.mjpg http://127.0.0.1:8731/stream.mjpg
      -> 851968 bytes in 4 s, 104 parts, every part 640x480 JPEG (FFD8)
    curl -s http://127.0.0.1:8731/status.json
      -> {"frames": 690, "fps": 25.0, "uptime": 27.9}
"""
import argparse
import io
import json
import os
import sys
import threading
import time
from collections import deque

os.environ.setdefault("MUJOCO_GL", "egl")   # MUST precede `import mujoco`
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "out", "demo_split.npz")

FPS = 25          # default target render rate for the stream
MAX_FB = 2048     # cap on the offscreen framebuffer we will ask GL for


# -------------------------------------------------------------- cosmetics
# In-memory mjModel tweaks only: the XML files are never rewritten and nothing
# here touches the physics, so the recorded numbers stay exactly as they are.
HEADLIGHT = ((0.34, 0.34, 0.36),     # ambient
             (0.60, 0.60, 0.60),     # diffuse
             (0.10, 0.10, 0.10))     # specular
FRONT_RGBA = ((0.19, 0.48, 0.95, 1.0),   # arm / wheel
              (0.32, 0.62, 1.00, 1.0))   # rotor disc (a bit lighter)
REAR_RGBA = ((0.95, 0.52, 0.12, 1.0),
             (1.00, 0.68, 0.30, 1.0))
TINT = {"FL": FRONT_RGBA, "FR": FRONT_RGBA,
        "RL": REAR_RGBA, "RR": REAR_RGBA}


def prettify(m):
    """Brighten the headlight and colour-code front (blue) vs rear (orange).

    atmo_split*.xml has no <light> element and the stock headlight is only
    0.1 ambient / 0.4 diffuse with rgba 0.12-0.2 wheels, so the EGL offscreen
    frames were nearly black (mean pixel 19/255) and the split mode was
    unreadable.  Only mjModel fields change here -- no XML is touched.
    """
    hl = m.vis.headlight
    hl.ambient[:] = HEADLIGHT[0]
    hl.diffuse[:] = HEADLIGHT[1]
    hl.specular[:] = HEADLIGHT[2]
    m.vis.quality.offsamples = 4        # 4x MSAA (stock default, made explicit)
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        for tag, (body_rgba, rotor_rgba) in TINT.items():
            if name.endswith(tag + "_geom"):
                m.geom_rgba[g] = rotor_rgba if name.startswith("rotor") else body_rgba


# ------------------------------------------------------------------ scene
def load(slope=25.0):
    fn = ("atmo_split_slope.xml" if abs(slope - 25.0) < 1e-6
          else "atmo_split_slope%d.xml" % round(slope))
    path = os.path.join(HERE, fn)
    if not os.path.exists(path):
        print("[view_split] %s not found, using atmo_split_slope.xml" % fn,
              file=sys.stderr, flush=True)
        path = os.path.join(HERE, "atmo_split_slope.xml")
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    prettify(m)                     # visual only (see above)
    z = np.load(NPZ)
    return m, d, z


def put_state(m, d, z, k):
    d.qpos[:] = z["qpos"][k % len(z["qpos"])]
    mujoco.mj_forward(m, d)


def set_cam(cam, d):
    # Follow the root; look from the front-left, a bit above, so the grey ramp
    # stays behind the robot.  (azimuth 125 looked down-slope at empty floor and
    # the 1.9 m / elevation -14 framing left the robot small and unreadable.)
    cam.lookat[:] = [d.qpos[0], 0.0, max(d.qpos[2], 0.25)]
    cam.distance = 2.0
    cam.azimuth = 40.0
    cam.elevation = -18.0


def parse_size(s):
    try:
        w, h = (int(v) for v in str(s).lower().replace(",", "x").split("x"))
    except Exception:
        raise SystemExit("bad --size %r, expected WxH e.g. 640x480" % (s,))
    if not (32 <= w <= MAX_FB and 32 <= h <= MAX_FB):
        raise SystemExit("--size %dx%d out of range (32..%d)" % (w, h, MAX_FB))
    return w, h


def fit_framebuffer(m, w, h):
    """Grow the model's offscreen framebuffer so mujoco.Renderer accepts w x h.

    mujoco.Renderer raises ValueError when width/height exceed
    model.vis.global_.offwidth/offheight.  The XML sets no <visual> section, so
    MuJoCo's default 640x480 applies and any bigger --size used to kill the
    render thread without a trace.
    """
    g = m.vis.global_
    if g.offwidth < w or g.offheight < h:
        g.offwidth = max(g.offwidth, w)
        g.offheight = max(g.offheight, h)
        print("[view_split] offscreen framebuffer -> %dx%d (model had less)"
              % (g.offwidth, g.offheight), file=sys.stderr, flush=True)


# ------------------------------------------------------------------ window
def window(slope):
    import mujoco.viewer
    m, d, z = load(slope)
    n = len(z["qpos"])
    with mujoco.viewer.launch_passive(m, d) as v:
        i = 0
        while v.is_running():
            t0 = time.time()
            put_state(m, d, z, i)
            set_cam(v.cam, d)
            v.sync()
            i = (i + 1) % n
            dt = time.time() - t0
            time.sleep(max(0.0, 1.0 / 50.0 - dt))
    print("viewer closed")


# ------------------------------------------------------------------ stream
class Hub:
    """Latest-frame mailbox between the renderer and the HTTP threads.

    Producer: push(jpg) on the render (main) thread -- never blocks.
    Consumers: get(seq) returns (seq, jpg); jpg is b"" if nothing new arrived
    within `timeout`.  Slow clients therefore miss frames instead of stalling
    the simulation, which is exactly what MJPEG wants.
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._frame = b""
        self._seq = 0
        self._stop = False
        self._stamps = deque(maxlen=60)
        self.total = 0
        self.t0 = time.monotonic()

    # -- producer ---------------------------------------------------------
    def push(self, jpg):
        with self._cv:
            self._frame = jpg
            self._seq += 1
            self.total += 1
            self._stamps.append(time.monotonic())
            self._cv.notify_all()

    def stop(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()

    @property
    def stopped(self):
        with self._cv:
            return self._stop

    # -- consumers --------------------------------------------------------
    def get(self, seq, timeout=1.0):
        with self._cv:
            # wait_for() re-checks after every notify, and also returns when the
            # hub is stopped so client threads can never hang on shutdown.
            self._cv.wait_for(
                lambda: self._seq > seq or self._stop, timeout)
            if self._seq <= seq:
                return seq, b""
            return self._seq, self._frame

    def stats(self):
        now = time.monotonic()
        with self._cv:
            stamps = list(self._stamps)
            total = self.total
            t0 = self.t0
        fps = 0.0
        if len(stamps) >= 2:
            span = stamps[-1] - stamps[0]
            if span > 1e-6:
                fps = (len(stamps) - 1) / span
        return {"frames": total, "fps": round(fps, 1),
                "uptime": round(now - t0, 1)}


def close_renderer(r):
    """Free the offscreen GL context quietly.

    Renderer.close() stops at the first free() that raises; at interpreter
    shutdown EGL is already torn down and every free() raises EGLError, which
    then shows up as "Exception ignored in: <function Renderer.__del__>" on
    stderr after an otherwise clean exit.  Free both contexts here and always
    null them, so __del__ has nothing left to do.
    """
    for attr in ("_gl_context", "_mjr_context"):
        ctx = getattr(r, attr, None)
        if ctx is None:
            continue
        try:
            ctx.free()
        except Exception:
            pass
        try:
            setattr(r, attr, None)
        except Exception:
            pass


def render_loop(m, d, z, hub, w, h, fps=FPS, max_frames=0):
    """Render frames on the calling (main) thread and push JPEGs into `hub`."""
    from PIL import Image

    fit_framebuffer(m, w, h)
    r = mujoco.Renderer(m, h, w)      # EGL context created here, used here
    cam = mujoco.MjvCamera()
    qpos = z["qpos"]
    n = len(qpos)
    i = 0
    done = 0
    period = 1.0 / float(max(int(fps), 1))
    try:
        while not hub.stopped:
            t0 = time.perf_counter()
            d.qpos[:] = qpos[i]
            mujoco.mj_forward(m, d)
            set_cam(cam, d)
            r.update_scene(d, cam)
            img = r.render()
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=80)
            hub.push(buf.getvalue())
            done += 1
            i += 1
            if i >= n:                 # loop the recorded run
                i = 0
                time.sleep(0.5)        # short hold between loops
            if max_frames and done >= max_frames:
                break
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)
    finally:
        close_renderer(r)
    return done


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ATMO 分体模式回放 __W__x__H__</title>
<style>
 html,body{margin:0;background:#0e1116;color:#d7dde5}
 body{font:13px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;text-align:center;
      padding:14px 12px 22px}
 h1{margin:0 0 2px;font-size:17px;font-weight:650;letter-spacing:.2px}
 .sub{color:#8b97a6;font-size:12px}
 .legend{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin:10px 0 12px}
 .chip{display:inline-flex;align-items:center;gap:7px;padding:4px 11px;border-radius:999px;
       background:#171c24;border:1px solid #232b36;font-size:12px;color:#c3ccd8}
 .sw{width:10px;height:10px;border-radius:2px;display:inline-block}
 .front{background:#4ea1ff}.rear{background:#ffb04a}.axis{background:#9aa7b8}
 img{width:min(97vw,960px);aspect-ratio:4/3;object-fit:contain;background:#05070a;
     border:1px solid #28303b;border-radius:6px;display:block;margin:0 auto}
 .stat{margin-top:8px;color:#7f8b9a;font-size:12px;font-variant-numeric:tabular-nums}
</style></head>
<body>
<h1>ATMO 分体模式 (split mode) 回放</h1>
<div class="sub">__SLOPE__ 度坡 &middot; 前部地面模式 / 后部空中模式 &middot; 前后轴夹角 90&deg;
 &middot; __W__x__H__ @ __FPS__ fps</div>
<div class="legend">
 <span class="chip"><i class="sw front"></i>前 = 地面模式：轮毂驱动，速度环 + 防滑扭矩微调</span>
 <span class="chip"><i class="sw rear"></i>后 = 空中模式：旋翼前馈 + 俯仰 PD + 后轮法向力环</span>
 <span class="chip"><i class="sw axis"></i>前后轴夹角 90&deg;</span>
</div>
<img src="/stream.mjpg" alt="MJPEG stream">
<div class="stat" id="st">connecting&hellip;</div>
<script>
async function tick(){
  try{
    const j = await (await fetch('/status.json',{cache:'no-store'})).json();
    document.getElementById('st').textContent =
      '已渲染 ' + j.frames + ' 帧 · ' + j.fps.toFixed(1) + ' fps · 运行 ' + j.uptime.toFixed(0) + ' s';
  }catch(e){ document.getElementById('st').textContent = '等待画面…'; }
}
tick(); setInterval(tick, 1000);
</script>
</body></html>"""


def make_page(w, h, fps, slope):
    return (PAGE.replace("__W__", str(w))
                .replace("__H__", str(h))
                .replace("__FPS__", str(int(fps)))
                .replace("__SLOPE__", ("%g" % slope))
                .encode("utf-8"))


def stream(slope, port, w, h, fps=FPS, max_frames=0, host="127.0.0.1"):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hub = Hub()
    m, d, z = load(slope)
    page = make_page(w, h, fps, slope)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"   # MJPEG body is close-delimited

        def log_message(self, *a):
            pass

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            seq = 0
            try:
                while not hub.stopped:
                    seq, jpg = hub.get(seq, 1.0)
                    if not jpg:
                        continue          # nothing new yet; keep the pipe open
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()    # browsers need each part flushed
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/stream.mjpg", "/stream"):
                self._mjpeg()
            elif path == "/status.json":
                self._send(json.dumps(hub.stats()).encode(),
                           "application/json; charset=utf-8")
            elif path in ("/", "/index.html"):
                self._send(page, "text/html; charset=utf-8")
            else:
                self.send_error(404)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    srv_thread = threading.Thread(target=srv.serve_forever, name="mjpeg-http",
                                  daemon=True)
    srv_thread.start()
    print("open  http://127.0.0.1:%d  (%dx%d @ %d fps, Ctrl-C to stop)"
          % (port, w, h, int(fps)), flush=True)

    frames = 0
    try:
        frames = render_loop(m, d, z, hub, w, h, fps, max_frames)
    except KeyboardInterrupt:
        print("\n[view_split] interrupted", file=sys.stderr, flush=True)
    finally:
        hub.stop()                    # wake every client thread
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)
    print("[view_split] stopped after %d frames, port %d released"
          % (frames, port), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Replay the split-mode demo: desktop window or EGL MJPEG stream.")
    ap.add_argument("--slope", type=float, default=25.0)
    ap.add_argument("--stream", type=int, default=0, metavar="PORT",
                    help="serve MJPEG on this port instead of opening a window")
    ap.add_argument("--host", default="127.0.0.1", help="bind address for --stream")
    ap.add_argument("--size", default="640x480", help="stream resolution WxH")
    ap.add_argument("--fps", type=int, default=FPS, help="target render rate")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="render N frames then exit (self-test)")
    a = ap.parse_args()
    w, h = parse_size(a.size)
    if a.stream:
        stream(a.slope, a.stream, w, h, a.fps, a.max_frames, a.host)
    else:
        window(a.slope)
