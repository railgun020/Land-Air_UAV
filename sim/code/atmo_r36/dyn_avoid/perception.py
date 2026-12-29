"""Zero-oracle onboard 2D LiDAR + GNN-Kalman multi-object tracker (R36 Track A).

Hardware emulation [H]:
  - Horizontal 2D LiDAR mounted atop R9 mast (z = max(0.72, base_z + 0.30) m, avoids self-hits)
  - Field of view: 220 deg forward (-110 .. +110 deg), 73 beams (~3.06 deg spacing)
  - Range max: 7.0 m, range min: 0.25 m
  - Gaussian range noise: sigma = 0.025 m, random beam drop probability: 2%
  - Update rate: 25 Hz (every 48 physics substeps at 1200 Hz)
  - Transport latency: 1 frame (40 ms) ring buffer

STRICT ZERO-TRUTH-LEAKAGE GUARANTEE:
  - Uses MuJoCo mj_multiRay purely for physical ray distance measurement (no reading of
    hit geom name/bodyid, no reading of mocap_pos, qpos, or qvel of obstacles).
  - Transforms rays to world frame ONLY via noisy onboard odometry + noisy IMU yaw.
  - Excludes corridor side walls via static corridor half-width prior map.
  - Clusters remaining returns, applies geometric front-surface offset compensation, and
    tracks obstacle (x, y, vx, vy) purely via GNN data association + 2D constant-velocity Kalman filter.
  - Enforces FORBIDDEN_TRUTH_KEYS via assert_no_truth_leak().
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
import math
from typing import Any

import mujoco as mj
import numpy as np

from atmo_r35.avionics.sensors import AvionicsSensorFrame, FORBIDDEN_TRUTH_KEYS as _R35_FORBIDDEN

FORBIDDEN_TRUTH_KEYS: frozenset[str] = _R35_FORBIDDEN | frozenset(
    {
        "obs_true",
        "obs_true_pos",
        "obs_true_vel",
        "mocap_pos",
        "mocap_quat",
        "obstacle_poses_at",
        "true_obstacles",
        "geom_xpos",
        "obs_geom_ids",
        "oracle",
    }
)


@dataclass(frozen=True)
class TrackedObstacle:
    """Strictly estimated dynamic obstacle state (NO ground truth)."""

    track_id: int
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    radius_est_m: float
    pos_std_m: float
    vel_std_mps: float
    hits: int
    age_s: float


@dataclass(frozen=True)
class PerceptionPacket:
    """Zero-oracle perception output packet passed to planners."""

    t_s: float
    seq: int
    fresh: bool
    latency_ms: float
    fov_deg: float
    range_max_m: float
    num_beams: int
    num_valid_beams: int
    num_cluster_points: int
    tracks: tuple[TrackedObstacle, ...]
    min_front_range_m: float  # Raw lidar minimum range in |bearing| <= 28 deg sector
    min_raw_range_m: float  # Raw lidar minimum non-wall range in full FOV


_PERC_FIELDS = {f.name for f in fields(PerceptionPacket)} | {f.name for f in fields(TrackedObstacle)}
if _PERC_FIELDS & FORBIDDEN_TRUTH_KEYS:
    raise RuntimeError(f"Truth leak in perception schema: {_PERC_FIELDS & FORBIDDEN_TRUTH_KEYS}")


def assert_no_truth_leak(obj: Any, _path: str = "root") -> None:
    if isinstance(obj, (PerceptionPacket, TrackedObstacle)):
        names = {f.name for f in fields(obj)}
        bad = names & FORBIDDEN_TRUTH_KEYS
        if bad:
            raise AssertionError(f"Truth leak at {_path}: {sorted(bad)}")
        if isinstance(obj, PerceptionPacket):
            for tr in obj.tracks:
                assert_no_truth_leak(tr, f"{_path}.tracks")
        return
    if hasattr(obj, "__dataclass_fields__"):
        for name in obj.__dataclass_fields__:
            if name in FORBIDDEN_TRUTH_KEYS:
                raise AssertionError(f"Truth leak at {_path}.{name}")
            assert_no_truth_leak(getattr(obj, name), f"{_path}.{name}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_TRUTH_KEYS:
                raise AssertionError(f"Truth leak at {_path}[{k!r}]")
            assert_no_truth_leak(v, f"{_path}[{k!r}]")


class _KFTrack2D:
    """2D constant-velocity Kalman filter: state = [x, y, vx, vy]."""

    def __init__(self, tid: int, x: float, y: float, r_est: float, t_s: float):
        self.tid = tid
        self.x = np.array([x, y, 0.0, 0.0], dtype=float)
        self.P = np.diag([0.04, 0.04, 1.00, 1.00])
        self.r_est = float(r_est)
        self.hits = 1
        self.misses = 0
        self.t_init = float(t_s)
        self.t_last = float(t_s)

    def predict(self, dt: float) -> None:
        if dt <= 1e-6:
            return
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        # Process noise allowing sudden stops/turns (moderate acceleration sigma_a ~ 0.9 m/s^2)
        q_a = 0.85
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q = q_a * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=float,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, mx: float, my: float, r_meas: float, t_s: float) -> None:
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
        R = np.diag([0.055 * 0.055, 0.055 * 0.055])
        z = np.array([mx, my], dtype=float)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I4 = np.eye(4)
        self.P = (I4 - K @ H) @ self.P
        # Clamp physically implausible velocity spikes from single-frame cluster noise
        v_norm = float(math.hypot(self.x[2], self.x[3]))
        if v_norm > 1.8:
            self.x[2] *= 1.8 / v_norm
            self.x[3] *= 1.8 / v_norm
        self.r_est = 0.75 * self.r_est + 0.25 * float(r_meas)
        self.hits += 1
        self.misses = 0
        self.t_last = float(t_s)

    def to_msg(self, t_s: float) -> TrackedObstacle:
        pos_std = float(math.sqrt(max(1e-6, 0.5 * (self.P[0, 0] + self.P[1, 1]))))
        vel_std = float(math.sqrt(max(1e-6, 0.5 * (self.P[2, 2] + self.P[3, 3]))))
        return TrackedObstacle(
            track_id=int(self.tid),
            x_m=float(self.x[0]),
            y_m=float(self.x[1]),
            vx_mps=float(self.x[2]),
            vy_mps=float(self.x[3]),
            radius_est_m=float(np.clip(self.r_est, 0.16, 0.42)),
            pos_std_m=pos_std,
            vel_std_mps=vel_std,
            hits=int(self.hits),
            age_s=float(max(0.0, t_s - self.t_init)),
        )


class LidarTrackerPerception:
    """Simulates a noisy, delayed, finite-FOV 2D LiDAR + Kalman multi-object tracker."""

    def __init__(
        self,
        *,
        corridor_half_width_m: float,
        seed: int = 3600,
        rate_hz: float = 25.0,
        fov_deg: float = 220.0,
        n_beams: int = 73,
        range_max_m: float = 7.0,
        range_min_m: float = 0.22,
        range_noise_m: float = 0.025,
        drop_prob: float = 0.02,
        latency_frames: int = 1,
        geomgroup: tuple[int, ...] = (1, 1, 0, 0, 0, 0),
    ):
        self.corridor_half_width_m = float(corridor_half_width_m)
        self.rate_hz = float(rate_hz)
        self.period_s = 1.0 / self.rate_hz
        self.fov_deg = float(fov_deg)
        self.n_beams = int(n_beams)
        self.range_max_m = float(range_max_m)
        self.range_min_m = float(range_min_m)
        self.range_noise_m = float(range_noise_m)
        self.drop_prob = float(drop_prob)
        self.latency_frames = int(latency_frames)
        self.geomgroup = np.array(geomgroup, dtype=np.uint8)
        self.rng = np.random.default_rng(int(seed) * 131 + 1701)

        half_fov = math.radians(0.5 * self.fov_deg)
        self.angles_b = np.linspace(-half_fov, half_fov, self.n_beams, dtype=float)
        self._cos_a = np.cos(self.angles_b)
        self._sin_a = np.sin(self.angles_b)

        self._geomid_buf = np.empty(self.n_beams, dtype=np.int32)
        self._dist_buf = np.empty(self.n_beams, dtype=np.float64)
        self._ray_vecs = np.empty((self.n_beams, 3), dtype=np.float64)

        self._tracks: list[_KFTrack2D] = []
        self._next_tid = 1
        self._seq = 0
        self._last_scan_t = -1e9
        self._last_kf_t: float | None = None
        self._delay_q: deque[tuple[float, np.ndarray, float, float, float]] = deque(maxlen=8)
        self._latest_pkt = PerceptionPacket(
            t_s=0.0,
            seq=0,
            fresh=False,
            latency_ms=self.latency_frames * 1000.0 * self.period_s,
            fov_deg=self.fov_deg,
            range_max_m=self.range_max_m,
            num_beams=self.n_beams,
            num_valid_beams=0,
            num_cluster_points=0,
            tracks=(),
            min_front_range_m=self.range_max_m,
            min_raw_range_m=self.range_max_m,
        )

    def reset(self) -> PerceptionPacket:
        self._tracks.clear()
        self._next_tid = 1
        self._seq = 0
        self._last_scan_t = -1e9
        self._last_kf_t = None
        self._delay_q.clear()
        self._latest_pkt = PerceptionPacket(
            t_s=0.0,
            seq=0,
            fresh=False,
            latency_ms=self.latency_frames * 1000.0 * self.period_s,
            fov_deg=self.fov_deg,
            range_max_m=self.range_max_m,
            num_beams=self.n_beams,
            num_valid_beams=0,
            num_cluster_points=0,
            tracks=(),
            min_front_range_m=self.range_max_m,
            min_raw_range_m=self.range_max_m,
        )
        return self._latest_pkt

    def _cluster_detections(
        self,
        t_meas: float,
        ranges: np.ndarray,
        ox: float,
        oy: float,
        oyaw: float,
    ) -> tuple[list[tuple[float, float, float]], int, int, float, float]:
        """Convert raw noisy polar scan into estimated cylinder centers (NO geom ID inspection)."""
        valid = np.isfinite(ranges) & (ranges >= self.range_min_m) & (ranges < self.range_max_m - 0.04)
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            return [], 0, 0, self.range_max_m, self.range_max_m

        idx = np.flatnonzero(valid)
        ang_w = oyaw + self.angles_b[idx]
        r_v = ranges[idx]
        ux = np.cos(ang_w)
        uy = np.sin(ang_w)
        px = ox + r_v * ux
        py = oy + r_v * uy

        # Static map prior: ignore corridor outer wall returns
        wall_margin = self.corridor_half_width_m - 0.14
        non_wall = np.abs(py) < wall_margin
        if not np.any(non_wall):
            return [], n_valid, 0, self.range_max_m, self.range_max_m

        px = px[non_wall]
        py = py[non_wall]
        r_nw = r_v[non_wall]
        ux = ux[non_wall]
        uy = uy[non_wall]
        ang_nw_b = self.angles_b[idx][non_wall]

        min_raw = float(np.min(r_nw))
        front_mask = np.abs(ang_nw_b) <= math.radians(30.0)
        min_front = float(np.min(r_nw[front_mask])) if np.any(front_mask) else self.range_max_m

        # Sort by beam angle (already sorted) and group consecutive points within jump threshold
        pts_x, pts_y = px, py
        clusters: list[list[int]] = [[0]]
        for k in range(1, len(pts_x)):
            d = math.hypot(float(pts_x[k] - pts_x[k - 1]), float(pts_y[k] - pts_y[k - 1]))
            if d <= 0.34:
                clusters[-1].append(k)
            else:
                clusters.append([k])

        dets: list[tuple[float, float, float]] = []
        r_prior = 0.22
        for cl in clusters:
            cx_arr = pts_x[cl]
            cy_arr = pts_y[cl]
            # Span of visible arc
            if len(cl) >= 2:
                chord = math.hypot(float(cx_arr[-1] - cx_arr[0]), float(cy_arr[-1] - cy_arr[0]))
                r_est = float(np.clip(0.55 * chord + 0.04, 0.19, 0.36))
            else:
                r_est = r_prior
            # Shift front-surface hit inward along ray direction toward cylinder center
            mx = float(np.mean(cx_arr))
            my = float(np.mean(cy_arr))
            umx = float(np.mean(ux[cl]))
            umy = float(np.mean(uy[cl]))
            un = math.hypot(umx, umy)
            if un > 1e-6:
                umx /= un
                umy /= un
            # Single-beam returns offset by ~r_prior; wide arcs offset slightly less
            shift = 0.72 * r_est if len(cl) >= 3 else 0.85 * r_prior
            dets.append((mx + shift * umx, my + shift * umy, r_est))

        return dets, n_valid, int(len(pts_x)), min_front, min_raw

    def _update_tracker(self, t_meas: float, dets: list[tuple[float, float, float]]) -> None:
        if self._last_kf_t is None:
            dt = self.period_s
        else:
            dt = max(0.0, min(0.25, t_meas - self._last_kf_t))
        self._last_kf_t = t_meas

        for tr in self._tracks:
            tr.predict(dt)

        # Greedy GNN association (tracks sorted by maturity)
        used_dets = set()
        used_tracks = set()
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            for di, (dx, dy, _) in enumerate(dets):
                dist = math.hypot(dx - float(tr.x[0]), dy - float(tr.x[1]))
                if dist <= 0.75:
                    pairs.append((dist, ti, di))
        pairs.sort(key=lambda item: item[0])
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            dx, dy, dr = dets[di]
            self._tracks[ti].update(dx, dy, dr, t_meas)

        for ti, tr in enumerate(self._tracks):
            if ti not in used_tracks:
                tr.misses += 1

        for di, (dx, dy, dr) in enumerate(dets):
            if di in used_dets:
                continue
            self._tracks.append(_KFTrack2D(self._next_tid, dx, dy, dr, t_meas))
            self._next_tid += 1

        # Prune stale tracks (keep briefly through occlusion)
        self._tracks = [tr for tr in self._tracks if tr.misses <= 6]

    def step(
        self,
        t_s: float,
        model: mj.MjModel,
        data: mj.MjData,
        sensor: AvionicsSensorFrame,
    ) -> PerceptionPacket:
        """Sample physical LiDAR rays inside physics boundary and deliver delayed tracker packet."""
        if (t_s - self._last_scan_t) < (self.period_s - 1e-9):
            return PerceptionPacket(
                t_s=self._latest_pkt.t_s,
                seq=self._latest_pkt.seq,
                fresh=False,
                latency_ms=self._latest_pkt.latency_ms,
                fov_deg=self.fov_deg,
                range_max_m=self.range_max_m,
                num_beams=self.n_beams,
                num_valid_beams=self._latest_pkt.num_valid_beams,
                num_cluster_points=self._latest_pkt.num_cluster_points,
                tracks=self._latest_pkt.tracks,
                min_front_range_m=self._latest_pkt.min_front_range_m,
                min_raw_range_m=self._latest_pkt.min_raw_range_m,
            )

        self._last_scan_t = t_s
        # Physical ray origin sits atop R9 lidar mast (high enough to clear wheels/arms)
        base_id = model.body("base").id
        R_true = data.xmat[base_id].reshape(3, 3)
        yaw_true = math.atan2(R_true[1, 0], R_true[0, 0])
        pnt = np.array([data.qpos[0], data.qpos[1], max(0.72, float(data.qpos[2]) + 0.30)], dtype=np.float64)

        ang_w_true = yaw_true + self.angles_b
        self._ray_vecs[:, 0] = np.cos(ang_w_true)
        self._ray_vecs[:, 1] = np.sin(ang_w_true)
        self._ray_vecs[:, 2] = 0.0

        # Pure ray-distance query — hit geomid is deliberately NEVER inspected!
        mj.mj_multiRay(
            model,
            data,
            pnt,
            self._ray_vecs.ravel(),
            self.geomgroup,
            1,
            base_id,
            self._geomid_buf,
            self._dist_buf,
            None,
            self.n_beams,
            self.range_max_m,
        )

        # Copy ONLY ranges and inject sensor noise + random dropouts
        ranges = self._dist_buf.copy()
        hit = ranges >= 0.0
        if np.any(hit):
            ranges[hit] += self.rng.normal(0.0, self.range_noise_m, size=int(np.sum(hit)))
            drops = self.rng.random(size=self.n_beams) < self.drop_prob
            ranges[drops] = -1.0
        ranges[~hit] = -1.0

        # Use ONLY noisy onboard odometry & noisy IMU yaw for world projection (ZERO TRUTH LEAK!)
        ox = float(sensor.odom_pos_m[0])
        oy = float(sensor.odom_pos_m[1])
        oyaw = float(sensor.imu_rpy_rad[2])
        self._delay_q.append((t_s, ranges, ox, oy, oyaw))

        # Deliver delayed frame
        if len(self._delay_q) <= self.latency_frames:
            return self._latest_pkt

        t_meas, r_del, ox_del, oy_del, oyaw_del = self._delay_q.popleft()
        dets, n_valid, n_cl_pts, min_front, min_raw = self._cluster_detections(
            t_meas, r_del, ox_del, oy_del, oyaw_del
        )
        self._update_tracker(t_meas, dets)
        self._seq += 1
        # Expose tracks with >= 2 hits (or very close single-hit for emergency TTC response)
        pub_tracks = tuple(
            tr.to_msg(t_s)
            for tr in self._tracks
            if tr.hits >= 2 or math.hypot(float(tr.x[0]) - ox_del, float(tr.x[1]) - oy_del) < 2.2
        )
        pkt = PerceptionPacket(
            t_s=float(t_meas),
            seq=self._seq,
            fresh=True,
            latency_ms=float((t_s - t_meas) * 1000.0),
            fov_deg=self.fov_deg,
            range_max_m=self.range_max_m,
            num_beams=self.n_beams,
            num_valid_beams=n_valid,
            num_cluster_points=n_cl_pts,
            tracks=pub_tracks,
            min_front_range_m=min_front,
            min_raw_range_m=min_raw,
        )
        assert_no_truth_leak(pkt)
        self._latest_pkt = pkt
        return pkt
