"""Plan E physics & mechanics boundary analyzer (pure NumPy/SciPy, zero MuJoCo simulation).

Vectorized exact version:
  - Exact R9 kinematics, mass reweighting, 23 non-wheel STL convex-hull clearances (1215_R9_1170-3.zip).
  - Exact dual-4S electrical coupling (HW2.json, matching atmo_r34/plant.py).
  - Exploits rotational invariance around wall normal +N (pose solved at psi=0 once).
  - Vectorized closed-form 1-DOF redundant 4-wheel normal load interval solver.
  - Exact 16-gon LP for 6-DOF static hold (v=0) + exact Coulomb scrub law for steady climb (v_T>0).
  - Full Task A (theta sweep + theta_max brackets), Task B (90° wall anatomy + eta_rev threshold),
    Task C (dynamic / momentum / impulse bounds over 0.5-3.0 s).

Outputs:
  - deliverables/r35_plan_e/physics/bounds.json
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "deliverables/r9/props/1215_R9_1170-3.zip"
HW_PATH = ROOT / "deliverables/r11/hw2/physics/HW2.json"
OUT_JSON = Path(__file__).resolve().parent / "bounds.json"

EXPECTED_ARCHIVE_SHA = "bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537"
STATIONS = ("14", "136", "245", "354")  # FL, FR, RR, RL
SIDE = np.array([1.0, -1.0, -1.0, 1.0])
FRONT = np.array([1.0, 1.0, -1.0, -1.0])
SPIN = np.array([1.0, -1.0, 1.0, -1.0])

G = 9.81
R_WHEEL = 0.159
W_HALF = 0.019
MU = 1.0
GEAR = 208.0 / 24.0
ETA_W = 0.82
TAU_W_MAX = 0.0392 * GEAR * ETA_W
F_W_MAX = TAU_W_MAX / R_WHEEL
OMEGA_W_MAX = 6.042
OMEGA_W_KNEE = (1.0 - 0.0392 / 0.147) * 52.36 / GEAR
OMEGA_P_MAX = 1600.0
TAU_TILT_MAX = 6.0
TAU_SWING_MAX = 1.569

THETAS_DEG = [6.4, 8.6, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 45.0, 60.0, 75.0, 90.0]

_NSIDES = 16
_C_INS = math.cos(math.pi / _NSIDES)
_ANGS = np.linspace(0.0, 2.0 * math.pi, _NSIDES, endpoint=False)
_CA = np.cos(_ANGS)
_SA = np.sin(_ANGS)


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def vec_attr(elem: ET.Element, key: str, default=None) -> np.ndarray:
    val = elem.get(key)
    return np.array(default if val is None else [float(x) for x in val.split()], dtype=float)


def parse_binary_stl_verts(data: bytes) -> np.ndarray:
    ntri = struct.unpack("<I", data[80:84])[0]
    if len(data) != 84 + 50 * ntri:
        raise ValueError("unexpected STL size")
    dtype = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=dtype, offset=84, count=ntri)
    return np.unique(np.round(arr["v"].reshape(-1, 3).astype(np.float64), 6), axis=0)


def hull_verts(pts: np.ndarray) -> np.ndarray:
    return pts if len(pts) <= 12 else pts[ConvexHull(pts).vertices]


def swept_z_hull(pts: np.ndarray, n_ang: int = 36) -> np.ndarray:
    r = np.hypot(pts[:, 0], pts[:, 1])
    z = pts[:, 2]
    rz = np.unique(np.round(np.column_stack([r, z]), 5), axis=0)
    if len(rz) > 4:
        rz = rz[ConvexHull(rz).vertices]
    angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    ca, sa = np.cos(angs), np.sin(angs)
    out = []
    for ri, zi in rz:
        out.append([[0.0, 0.0, zi]] if ri < 1e-6 else np.column_stack([ri * ca, ri * sa, np.full(n_ang, zi)]))
    return np.vstack(out)


def batch_4load_solve(p_c: np.ndarray, b_mat: np.ndarray, min_N: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized closed-form 1-DOF redundant 4-wheel normal load solver.

    p_c: (4, 3) wheel contact points on wall
    b_mat: (M, 3) RHS rows [-F_ext_z, -M_ext_x, -M_ext_y]
    Returns (feasible (M,), max_min_N (M,), N_best (M, 4)).
    """
    A = np.vstack([np.ones(4), p_c[:, 1], -p_c[:, 0]])
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    M = b_mat.shape[0]
    if s[2] < 1e-9:
        return np.zeros(M, dtype=bool), np.full(M, -1.0), np.zeros((M, 4))
    # N_p = (M, 4)
    N_p = ((b_mat @ U) / s[None, :]) @ Vt[:3]
    v = Vt[3]  # (4,)

    t_lo = np.full(M, -1e18)
    t_hi = np.full(M, 1e18)
    ok = np.ones(M, dtype=bool)
    for i in range(4):
        vi = v[i]
        if abs(vi) < 1e-12:
            ok &= N_p[:, i] >= min_N - 1e-9
        elif vi > 0:
            t_lo = np.maximum(t_lo, (min_N - N_p[:, i]) / vi)
        else:
            t_hi = np.minimum(t_hi, (min_N - N_p[:, i]) / vi)
    ok &= t_lo <= t_hi + 1e-9

    # Candidate t values: endpoints + 6 pairwise intersections
    cand_t = [t_lo, t_hi]
    for i in range(4):
        for j in range(i + 1, 4):
            dv = v[i] - v[j]
            if abs(dv) > 1e-12:
                tij = (N_p[:, j] - N_p[:, i]) / dv
                tij = np.clip(tij, t_lo, t_hi)
                cand_t.append(tij)
    T_all = np.column_stack(cand_t)  # (M, K)
    # N_all: (M, K, 4)
    N_all = N_p[:, None, :] + T_all[:, :, None] * v[None, None, :]
    mins = N_all.min(axis=2)  # (M, K)
    best_k = np.argmax(mins, axis=1)
    idx = np.arange(M)
    best_min = mins[idx, best_k]
    best_N = N_all[idx, best_k, :]
    ok &= best_min >= min_N - 1e-9
    return ok, best_min, best_N


def rotate_pose_psi(pose0: dict, psi_deg: float) -> dict:
    if abs(psi_deg) < 1e-12:
        return pose0
    psi = math.radians(psi_deg)
    c, s = math.cos(psi), math.sin(psi)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    RzT = Rz.T
    R_new = Rz @ pose0["R"]
    return dict(
        orientation=pose0["orientation"],
        psi_deg=float(psi_deg),
        alpha_deg=pose0["alpha_deg"],
        beta_deg=pose0["beta_deg"],
        R=R_new, d_N=pose0["d_N"],
        roll_b_deg=pose0["roll_b_deg"], pitch_b_deg=pose0["pitch_b_deg"],
        delta_deg=pose0["delta_deg"], zn_deg=pose0["zn_deg"],
        max_gap_m=pose0["max_gap_m"],
        w_w=pose0["w_w"] @ RzT, p_w=pose0["p_w"] @ RzT,
        t_w=pose0["t_w"] @ RzT, s_w=pose0["s_w"] @ RzT,
        a_w=pose0["a_w"] @ RzT, p_c=pose0["p_c"] @ RzT,
        e_roll=pose0["e_roll"] @ RzT, e_lat=pose0["e_lat"] @ RzT,
        com_w=Rz @ pose0["com_w"],
        st_coms_w=pose0["st_coms_w"] @ RzT, st_masses=pose0["st_masses"],
        sw_coms_w=pose0["sw_coms_w"] @ RzT, sw_masses=pose0["sw_masses"],
        clr_min_m=pose0["clr_min_m"], clr_part=pose0["clr_part"],
    )


class R9HW2Model:
    def __init__(self) -> None:
        raw_zip = ARCHIVE.read_bytes()
        assert sha256(raw_zip).hexdigest() == EXPECTED_ARCHIVE_SHA
        self.hw = json.loads(HW_PATH.read_bytes())
        self.KF = float(self.hw["H"]["N_per_rad_s_sq"])
        self.KQ = float(self.hw["H"]["reaction_m"])
        self.KV = float(self.hw["motor"]["KV"])
        self.KT = 30.0 / (math.pi * self.KV)
        self.RM = float(self.hw["motor"]["R_ohm"])
        self.ESC_EFF = float(self.hw["H"]["esc_efficiency"])
        self.R_FLIGHT = float(self.hw["variables"]["flight_r_ohm"])
        self.ESC_A_LIMIT = float(self.hw["motor"]["ESC_A"])

        with ZipFile(ARCHIVE) as z:
            xml = ET.fromstring(z.read("model.xml"))
            mesh_files = {m.get("name"): m.get("file") for m in xml.findall("asset/mesh")}
            raw_meshes = {name: z.read(f) for name, f in mesh_files.items()}

        base_el = xml.find("worldbody/body[@name='base']")
        self.base_mass, self.base_com = self._reweight(
            base_el.find("inertial"),
            [
                (-0.60, [0.04, 0.0, -0.01]),
                (-0.20, [-0.09, 0.0, -0.01]),
                (0.75, self.hw["variables"]["flight_pos_m"]),
                (float(self.hw["variables"]["ground_mass_kg"]), self.hw["variables"]["ground_pos_m"]),
                (float(self.hw["variables"]["payload_kg"]), [0.0, 0.0, 0.04]),
            ],
        )
        base_pts = [
            hull_verts(parse_binary_stl_verts(raw_meshes[g.get("mesh")]))
            for g in base_el.findall("geom")
            if g.get("type") == "mesh" and not g.get("name", "").startswith("wheel_")
        ]
        self._base_pts_all = np.vstack(base_pts)

        self.st = []
        total_m = self.base_mass
        for i, s in enumerate(STATIONS):
            tilt_el = base_el.find(f"body[@name='tilt_{s}']")
            swing_el = tilt_el.find(f"body[@name='swing_{s}']")
            wheel_el = swing_el.find(f"body[@name='wheel_{s}']")
            prop_el = swing_el.find(f"body[@name='prop_{s}']")
            drive_el = swing_el.find(f"body[@name='drive_{s}']")

            t_pos = vec_attr(tilt_el, "pos")
            t_R0 = quat_to_mat(vec_attr(tilt_el, "quat", [1, 0, 0, 0]))
            t_axis = vec_attr(tilt_el.find("joint"), "axis")
            assert np.allclose(t_R0 @ t_axis, [1.0, 0.0, 0.0], atol=1e-8)

            t_m = float(tilt_el.find("inertial").get("mass"))
            t_c = vec_attr(tilt_el.find("inertial"), "pos")
            s_pos = vec_attr(swing_el, "pos")
            s_axis = vec_attr(swing_el.find("joint"), "axis")
            p_pos = vec_attr(prop_el, "pos")
            s_m, s_c = self._reweight(swing_el.find("inertial"), [(0.020, p_pos.tolist())])
            w_pos = vec_attr(wheel_el, "pos")
            w_m = float(wheel_el.find("inertial").get("mass"))
            w_c = vec_attr(wheel_el.find("inertial"), "pos")
            p_m = float(prop_el.find("inertial").get("mass"))
            p_c = vec_attr(prop_el.find("inertial"), "pos")
            d_pos = vec_attr(drive_el, "pos")
            d_m = float(drive_el.find("inertial").get("mass"))
            d_c = vec_attr(drive_el.find("inertial"), "pos")

            hulls = {}
            for tag, bel in [("tilt", tilt_el), ("swing", swing_el), ("prop", prop_el), ("drive", drive_el)]:
                for g in bel.findall("geom"):
                    if g.get("type") == "mesh" and not g.get("name", "").startswith("wheel_"):
                        pts = parse_binary_stl_verts(raw_meshes[g.get("mesh")])
                        if tag == "prop":
                            hulls[g.get("name")] = swept_z_hull(pts, 36)
                        elif tag == "drive":
                            hulls[g.get("name")] = swept_z_hull(pts, 24)
                        else:
                            hulls[g.get("name")] = hull_verts(pts)

            total_m += t_m + s_m + w_m + p_m + d_m
            self.st.append(dict(
                name=s, side=SIDE[i], front=FRONT[i], spin=SPIN[i],
                t_pos=t_pos, t_R0=t_R0, t_axis=t_axis, t_m=t_m, t_c=t_c,
                s_pos=s_pos, s_axis=s_axis, s_m=s_m, s_c=s_c,
                w_pos=w_pos, w_m=w_m, w_c=w_c,
                p_pos=p_pos, p_m=p_m, p_c=p_c,
                d_pos=d_pos, d_m=d_m, d_c=d_c,
                hulls=hulls,
            ))

        self.total_mass = total_m
        self.weight_N = total_m * G
        assert abs(self.total_mass - 6.2808) < 1e-6

    @staticmethod
    def _reweight(iner_el: ET.Element, points: list[tuple[float, list[float]]]) -> tuple[float, np.ndarray]:
        m = float(iner_el.get("mass"))
        c = vec_attr(iner_el, "pos")
        mc = m * c
        for dm, pos in points:
            mc = mc + dm * np.array(pos, dtype=float)
            m += dm
        return m, mc / m

    def fk_base(self, alpha_deg: np.ndarray, beta_deg: np.ndarray) -> dict:
        alpha = np.deg2rad(alpha_deg)
        beta = np.deg2rad(beta_deg)
        w_pos, p_pos, t_pos, s_pos, axes = [np.empty((4, 3)) for _ in range(5)]
        mc = self.base_mass * self.base_com.copy()
        st_masses, sw_masses = np.empty(4), np.empty(4)
        st_coms, sw_coms = np.empty((4, 3)), np.empty((4, 3))
        R_tilts, R_swings = [], []

        for i, st in enumerate(self.st):
            R_t = st["t_R0"] @ rot_axis_angle(st["t_axis"], -st["side"] * alpha[i])
            p_t = st["t_pos"]
            p_s = p_t + R_t @ st["s_pos"]
            R_s = R_t @ rot_axis_angle(st["s_axis"], beta[i])
            p_w = p_s + R_s @ st["w_pos"]
            p_p = p_s + R_s @ st["p_pos"]
            p_d = p_s + R_s @ st["d_pos"]
            ax = R_s[:, 2]
            c_t = p_t + R_t @ st["t_c"]
            c_s = p_s + R_s @ st["s_c"]
            c_w = p_w + R_s @ st["w_c"]
            c_p = p_p + R_s @ st["p_c"]
            c_d = p_d + R_s @ st["d_c"]
            m_sw = st["s_m"] + st["w_m"] + st["p_m"] + st["d_m"]
            c_sw = (st["s_m"] * c_s + st["w_m"] * c_w + st["p_m"] * c_p + st["d_m"] * c_d) / m_sw
            m_st = st["t_m"] + m_sw
            c_st = (st["t_m"] * c_t + m_sw * c_sw) / m_st
            mc += m_st * c_st
            w_pos[i], p_pos[i], t_pos[i], s_pos[i], axes[i] = p_w, p_p, p_t, p_s, ax
            st_masses[i], st_coms[i], sw_masses[i], sw_coms[i] = m_st, c_st, m_sw, c_sw
            R_tilts.append(R_t)
            R_swings.append(R_s)

        return dict(
            w_pos=w_pos, p_pos=p_pos, t_pos=t_pos, s_pos=s_pos, axes=axes,
            com=mc / self.total_mass,
            st_masses=st_masses, st_coms=st_coms,
            sw_masses=sw_masses, sw_coms=sw_coms,
            R_tilts=R_tilts, R_swings=R_swings,
        )

    def nonwheel_clearance(self, fk: dict, R_b2w: np.ndarray, d_N: float) -> tuple[float, str]:
        n_b = R_b2w[2, :]
        part_min = {"base": float(np.min(self._base_pts_all @ n_b) + d_N)}
        for i, st in enumerate(self.st):
            R_t, R_s = fk["R_tilts"][i], fk["R_swings"][i]
            for name, pts in st["hulls"].items():
                if name.startswith("tilt_"):
                    o, n_loc = fk["t_pos"][i], R_t.T @ n_b
                elif name.startswith("swing_"):
                    o, n_loc = fk["s_pos"][i], R_s.T @ n_b
                elif name.startswith("prop_"):
                    o, n_loc = fk["p_pos"][i], R_s.T @ n_b
                else:
                    o, n_loc = fk["s_pos"][i] + R_s @ st["d_pos"], R_s.T @ n_b
                dmin = float(np.dot(o, n_b) + d_N + np.min(pts @ n_loc))
                tag = name.split("_")[0]
                if tag not in part_min or dmin < part_min[tag]:
                    part_min[tag] = dmin
        worst = min(part_min, key=part_min.get)
        return part_min[worst], worst

    def solve_4wheel_pose0(self, orientation: str, alpha_deg: np.ndarray, beta_deg: np.ndarray | None = None) -> dict:
        if beta_deg is None:
            beta_deg = np.zeros(4)
        fk = self.fk_base(alpha_deg, beta_deg)
        wp, ax = fk["w_pos"], fk["axes"]
        R0 = np.eye(3) if orientation == "belly" else np.diag([1.0, -1.0, -1.0])

        def eval_h(roll_d: float, pitch_d: float):
            rr, pp = math.radians(roll_d), math.radians(pitch_d)
            cr, sr = math.cos(rr), math.sin(rr)
            cp, sp = math.cos(pp), math.sin(pp)
            R = R0 @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]]) @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
            n_b = R[2, :]
            an = ax @ n_b
            ext = R_WHEEL * np.sqrt(np.maximum(0.0, 1.0 - an * an)) + W_HALF * np.abs(an)
            return wp @ n_b - ext, R

        r_d, p_d = 0.0, 0.0
        for _ in range(10):
            h, R = eval_h(r_d, p_d)
            hm = h - np.mean(h)
            if float(np.max(np.abs(hm))) < 1e-6:
                break
            eps = 0.05
            hr, _ = eval_h(r_d + eps, p_d)
            hp, _ = eval_h(r_d, p_d + eps)
            J = np.column_stack([(hr - h - np.mean(hr - h)) / eps, (hp - h - np.mean(hp - h)) / eps])
            step, _, _, _ = np.linalg.lstsq(J, -hm, rcond=None)
            step = np.clip(step, -15.0, 15.0)
            r_d = float(np.clip(r_d + step[0], -45.0, 45.0))
            p_d = float(np.clip(p_d + step[1], -45.0, 45.0))
            if float(np.max(np.abs(step))) < 1e-4:
                break

        h, R = eval_h(r_d, p_d)
        d_N = -float(np.min(h))
        gaps = h + d_N

        w_w = wp @ R.T; w_w[:, 2] += d_N
        p_w = fk["p_pos"] @ R.T; p_w[:, 2] += d_N
        t_w = fk["t_pos"] @ R.T; t_w[:, 2] += d_N
        s_w = fk["s_pos"] @ R.T; s_w[:, 2] += d_N
        a_w = ax @ R.T
        com_w = R @ fk["com"] + np.array([0.0, 0.0, d_N])
        st_coms_w = fk["st_coms"] @ R.T; st_coms_w[:, 2] += d_N
        sw_coms_w = fk["sw_coms"] @ R.T; sw_coms_w[:, 2] += d_N

        p_c, e_roll, e_lat = [np.empty((4, 3)) for _ in range(3)]
        for i in range(4):
            a = a_w[i]
            an = a[2]
            denom = math.sqrt(max(1e-12, 1.0 - an * an))
            n_perp = np.array([an * a[0], an * a[1], an * a[2] - 1.0]) / denom
            sgn_an = 1.0 if an > 1e-12 else (-1.0 if an < -1e-12 else 0.0)
            p_c[i] = w_w[i] + R_WHEEL * n_perp - W_HALF * sgn_an * a
            p_c[i, 2] = 0.0
            rn = math.hypot(-a[1], a[0])
            r_dir = np.array([1.0, 0.0, 0.0]) if rn < 1e-9 else np.array([-a[1] / rn, a[0] / rn, 0.0])
            e_roll[i] = r_dir
            e_lat[i] = np.array([-r_dir[1], r_dir[0], 0.0])

        clr_min, clr_part = self.nonwheel_clearance(fk, R, d_N)
        delta_deg = math.degrees(math.asin(float(np.clip(-R[2, 0], -1.0, 1.0))))
        zn_deg = math.degrees(math.acos(float(np.clip(abs(R[2, 2]), -1.0, 1.0))))
        return dict(
            orientation=orientation, psi_deg=0.0,
            alpha_deg=np.array(alpha_deg, dtype=float), beta_deg=np.array(beta_deg, dtype=float),
            R=R, d_N=d_N, roll_b_deg=r_d, pitch_b_deg=p_d,
            delta_deg=delta_deg, zn_deg=zn_deg, max_gap_m=float(np.max(gaps)),
            w_w=w_w, p_w=p_w, t_w=t_w, s_w=s_w, a_w=a_w, p_c=p_c,
            e_roll=e_roll, e_lat=e_lat,
            com_w=com_w, st_coms_w=st_coms_w, st_masses=fk["st_masses"],
            sw_coms_w=sw_coms_w, sw_masses=fk["sw_masses"],
            clr_min_m=clr_min, clr_part=clr_part,
        )

    def check_electrical(self, forces: np.ndarray, eta_rev: float, soc: float = 1.0, motor_I_cap: float = 65.0, enforce_bus: bool = True) -> dict:
        forces = np.asarray(forces, dtype=float)
        if eta_rev <= 0.0 and np.any(forces < -1e-9):
            return dict(ok=False, reason="neg_thrust")
        eta = np.where(forces < 0.0, max(1e-9, eta_rev), 1.0)
        af = np.abs(forces)
        w = np.sqrt(af / (self.KF * eta))
        I_idle = np.minimum(2.0, w / 460.0)
        I_m = self.KQ * af / self.KT + I_idle
        P_j = (self.KT * w * I_m + self.RM * I_m * I_m) / self.ESC_EFF
        P_tot = float(np.sum(P_j))
        ocv = 12.8 + 4.0 * soc
        rpm_ok = bool(np.all(w <= OMEGA_P_MAX + 1e-6))
        motor_ok = bool(np.all(I_m <= motor_I_cap + 1e-6))
        if enforce_bus:
            disc = ocv * ocv - 4.0 * self.R_FLIGHT * P_tot
            bus_ok = disc >= 0.0
            V_bus = 0.5 * (ocv + math.sqrt(max(0.0, disc))) if bus_ok else 0.0
            emf_ok = bus_ok and bool(np.all(self.KT * w + self.RM * I_m <= self.ESC_EFF * V_bus + 1e-6))
            I_esc = P_j / V_bus if V_bus > 1e-9 else np.full(4, 1e9)
            esc_ok = bus_ok and bool(np.all(I_esc <= self.ESC_A_LIMIT + 1e-6))
        else:
            bus_ok = emf_ok = esc_ok = True
            V_bus = ocv
            I_esc = P_j / V_bus
        ok = rpm_ok and motor_ok and bus_ok and emf_ok and esc_ok
        reason = "ok"
        if not ok:
            parts = []
            if not rpm_ok: parts.append(f"rpm>{OMEGA_P_MAX:.0f}")
            if not motor_ok: parts.append(f"I_m>{motor_I_cap:.0f}({np.max(I_m):.1f}A)")
            if not bus_ok: parts.append("bus_collapse")
            elif not emf_ok: parts.append(f"bemf_sag(V={V_bus:.2f}V)")
            if not esc_ok: parts.append(f"I_esc>80({np.max(I_esc):.1f}A)")
            reason = ",".join(parts)
        return dict(ok=ok, w=w, I_m=I_m, I_esc=I_esc, V_bus=V_bus, P_tot=P_tot,
                    max_I_m=float(np.max(I_m)), max_I_esc=float(np.max(I_esc)), reason=reason)

    def max_thrust_envelope(self, signs: np.ndarray, eta_rev: float, soc: float = 1.0, motor_I_cap: float = 65.0, enforce_bus: bool = True) -> dict:
        signs = np.asarray(signs, dtype=float)
        lo, hi = 0.0, 55.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if self.check_electrical(signs * mid, eta_rev, soc, motor_I_cap, enforce_bus)["ok"]:
                lo = mid
            else:
                hi = mid
        res = self.check_electrical(signs * lo, eta_rev, soc, motor_I_cap, enforce_bus)
        fail = self.check_electrical(signs * (lo + 1e-3), eta_rev, soc, motor_I_cap, enforce_bus)
        res["f_each_max"] = lo
        res["f_sum_max"] = float(lo * np.sum(np.abs(signs) > 0.5))
        res["binding"] = fail["reason"]
        return res

    def eval_single_exact(self, pose: dict, forces: np.ndarray, theta_deg: float, eta_rev: float, min_N: float = 0.05, motor_I_cap: float = 65.0, enforce_bus: bool = True, need_static_lp: bool = True) -> dict | None:
        elec = self.check_electrical(forces, eta_rev, 1.0, motor_I_cap, enforce_bus)
        if not elec["ok"]:
            return None
        th = math.radians(theta_deg)
        g_vec = np.array([-G * math.sin(th), 0.0, -G * math.cos(th)])
        W_vec = self.total_mass * g_vec
        p_c, p_p, a_w = pose["p_c"], pose["p_w"], pose["a_w"]
        fvec = forces[:, None] * a_w
        tau_aero = (-SPIN * self.KQ * forces)[:, None] * a_w
        F_prop = fvec.sum(axis=0)
        M_prop = np.cross(p_p, fvec).sum(axis=0) + tau_aero.sum(axis=0)
        F_ext = W_vec + F_prop
        M_g = np.cross(pose["com_w"], W_vec)
        M_ext = M_g + M_prop

        b_mat = np.array([[-F_ext[2], -M_ext[0], -M_ext[1]]])
        ok_n, min_n_arr, N_arr = batch_4load_solve(p_c, b_mat, min_N=min_N)
        if not ok_n[0]:
            return None
        N_use = N_arr[0].copy()
        fr_use = np.zeros(4)
        fl_use = np.zeros(4)
        margin_stat = -1e9
        margin_stat_braked = -1e9
        stat_ok = False
        stat_brk_ok = False

        if need_static_lp:
            er, el = pose["e_roll"], pose["e_lat"]
            rows_eq = np.zeros((6, 13))
            rhs_eq = np.zeros(6)
            rows_eq[0, :4] = 1.0
            rows_eq[1, :4] = p_c[:, 1]
            rows_eq[2, :4] = -p_c[:, 0]
            rhs_eq[:3] = b_mat[0]
            rows_eq[3, 4:8], rows_eq[3, 8:12], rows_eq[3, 12] = er[:, 0], el[:, 0], -1.0
            rhs_eq[3] = -F_ext[0]
            rows_eq[4, 4:8], rows_eq[4, 8:12] = er[:, 1], el[:, 1]
            rhs_eq[4] = -F_ext[1]
            rows_eq[5, 4:8] = p_c[:, 0] * er[:, 1] - p_c[:, 1] * er[:, 0]
            rows_eq[5, 8:12] = p_c[:, 0] * el[:, 1] - p_c[:, 1] * el[:, 0]
            rhs_eq[5] = -M_ext[2]
            ub = np.zeros((4 * _NSIDES, 13))
            for i in range(4):
                r0 = i * _NSIDES
                ub[r0:r0 + _NSIDES, i] = -MU * _C_INS
                ub[r0:r0 + _NSIDES, 4 + i] = _CA
                ub[r0:r0 + _NSIDES, 8 + i] = _SA
            b_ub = np.zeros(4 * _NSIDES)
            c_obj = np.zeros(13); c_obj[12] = -1.0
            res_m = linprog(c_obj, A_ub=ub, b_ub=b_ub, A_eq=rows_eq, b_eq=rhs_eq,
                            bounds=[(min_N, None)] * 4 + [(-F_W_MAX, F_W_MAX)] * 4 + [(None, None)] * 5, method="highs")
            if res_m.success:
                margin_stat = float(res_m.x[12])
                stat_ok = margin_stat >= -1e-6
                N_use, fr_use, fl_use = res_m.x[:4], res_m.x[4:8], res_m.x[8:12]
            res_b = linprog(c_obj, A_ub=ub, b_ub=b_ub, A_eq=rows_eq, b_eq=rhs_eq,
                            bounds=[(min_N, None)] * 4 + [(None, None)] * 9, method="highs")
            if res_b.success:
                margin_stat_braked = float(res_b.x[12])
                stat_brk_ok = margin_stat_braked >= -1e-6

        ft_s, ft_ns = 0.0, 0.0
        gs = []
        for i in range(4):
            mu_n = MU * float(N_use[i])
            cg = abs(float(pose["e_roll"][i, 0]))
            sg = abs(float(pose["e_lat"][i, 0]))
            gs.append(math.degrees(math.atan2(sg, cg)))
            if sg < 1e-4:
                fi = min(mu_n, F_W_MAX)
                fni = fi
            else:
                fi = mu_n * cg if mu_n <= F_W_MAX else F_W_MAX * cg - math.sqrt(max(0.0, mu_n * mu_n - F_W_MAX * F_W_MAX)) * sg
                fni = min(mu_n, F_W_MAX) * cg
            ft_s += fi
            ft_ns += fni
        margin_scrub = float(F_prop[0] + ft_s - self.weight_N * math.sin(th))
        margin_noscrub = float(F_prop[0] + ft_ns - self.weight_N * math.sin(th))

        # Servo torques
        x_b_w = pose["R"][:, 0]
        tau_tilt, tau_swing = np.empty(4), np.empty(4)
        for i in range(4):
            fc = N_use[i] * np.array([0.0, 0.0, 1.0]) + fr_use[i] * pose["e_roll"][i] + fl_use[i] * pose["e_lat"][i]
            fp = float(forces[i]) * a_w[i]
            ta = (-SPIN[i] * self.KQ * float(forces[i])) * a_w[i]
            tau_tilt[i] = float(np.dot(np.cross(p_c[i] - pose["t_w"][i], fc) + np.cross(p_p[i] - pose["t_w"][i], fp) + np.cross(pose["st_coms_w"][i] - pose["t_w"][i], pose["st_masses"][i] * g_vec) + ta, x_b_w))
            tau_swing[i] = float(np.dot(np.cross(p_c[i] - pose["s_w"][i], fc) + np.cross(p_p[i] - pose["s_w"][i], fp) + np.cross(pose["sw_coms_w"][i] - pose["s_w"][i], pose["sw_masses"][i] * g_vec) + ta, a_w[i]))
        srv_ok = bool(np.all(np.abs(tau_tilt) <= TAU_TILT_MAX) and np.all(np.abs(tau_swing) <= TAU_SWING_MAX))

        return dict(
            theta_deg=round(theta_deg, 3),
            orientation=pose["orientation"],
            psi_deg=round(float(pose["psi_deg"]), 2),
            delta_deg=round(float(pose["delta_deg"]), 2),
            roll_b_deg=round(float(pose["roll_b_deg"]), 2),
            pitch_b_deg=round(float(pose["pitch_b_deg"]), 2),
            alpha_deg=[round(float(x), 2) for x in pose["alpha_deg"]],
            beta_deg=[round(float(x), 2) for x in pose["beta_deg"]],
            forces_N=[round(float(x), 3) for x in forces],
            omega_p_rad_s=[round(float(x), 1) for x in elec["w"]],
            I_m_A=[round(float(x), 2) for x in elec["I_m"]],
            I_esc_A=[round(float(x), 2) for x in elec["I_esc"]],
            V_bus_V=round(float(elec["V_bus"]), 3),
            P_tot_W=round(float(elec["P_tot"]), 1),
            N_loads_N=[round(float(x), 3) for x in N_use],
            min_N_N=round(float(np.min(N_use)), 3),
            max_gap_mm=round(float(pose["max_gap_m"] * 1000.0), 3),
            clr_min_mm=round(float(pose["clr_min_m"] * 1000.0), 2),
            clr_part=pose["clr_part"],
            d_N_m=round(float(pose["d_N"]), 4),
            h_cg_m=round(float(pose["com_w"][2]), 4),
            h_p_mean_m=round(float(np.mean(p_p[:, 2])), 4),
            F_prop_T_N=round(float(F_prop[0]), 3),
            F_prop_S_N=round(float(F_prop[1]), 3),
            F_prop_N_N=round(float(F_prop[2]), 3),
            M_prop_S_Nm=round(float(M_prop[1]), 3),
            M_g_S_Nm=round(float(M_g[1]), 3),
            M_prop_T_Nm=round(float(M_prop[0]), 3),
            M_g_T_Nm=round(float(M_g[0]), 3),
            ft_scrub_max_N=round(ft_s, 3),
            ft_noscrub_max_N=round(ft_ns, 3),
            margin_T_static_N=round(margin_stat, 3),
            margin_T_static_braked_N=round(margin_stat_braked, 3),
            margin_T_scrub_N=round(margin_scrub, 3),
            margin_T_noscrub_N=round(margin_noscrub, 3),
            static_ok=bool(stat_ok),
            static_braked_ok=bool(stat_brk_ok),
            climb_scrub_ok=bool(margin_scrub >= 0.0 and srv_ok),
            climb_scrub_ok_noservo=bool(margin_scrub >= 0.0),
            gammas_deg=[round(x, 2) for x in gs],
            tau_tilt_Nm=[round(float(x), 2) for x in tau_tilt],
            tau_swing_Nm=[round(float(x), 2) for x in tau_swing],
            servo_ok=srv_ok,
        )

    def batch_search(
        self,
        pose_list: list[dict],
        fmat: np.ndarray,
        theta_deg: float,
        eta_rev: float,
        objective: str = "scrub",
        min_N: float = 0.05,
        motor_I_cap: float = 65.0,
        enforce_bus: bool = True,
        enforce_servo: bool = False,
    ) -> dict | None:
        """Ultra-fast vectorized scan over (poses x force_matrix)."""
        th = math.radians(theta_deg)
        g_vec = np.array([-G * math.sin(th), 0.0, -G * math.cos(th)])
        W_vec = self.total_mass * g_vec
        W_sin, W_cos = self.weight_N * math.sin(th), self.weight_N * math.cos(th)
        M = fmat.shape[0]

        best_sc = -1e18
        top_cands = []  # (score, pose, fvec)

        for pose in pose_list:
            a_w = pose["a_w"]  # (4, 3)
            p_p = pose["p_w"]  # (4, 3)
            p_c = pose["p_c"]  # (4, 3)
            # Linear force/moment maps from f (4,) -> F_prop (3,) and M_prop (3,)
            # F_prop = fmat @ a_w
            F_prop = fmat @ a_w  # (M, 3)
            # m_i = p_p[i] x a_w[i] - SPIN[i]*KQ*a_w[i]
            m_cols = np.cross(p_p, a_w) - (SPIN * self.KQ)[:, None] * a_w  # (4, 3)
            M_prop = fmat @ m_cols  # (M, 3)

            M_g = np.cross(pose["com_w"], W_vec)
            F_ext_z = W_vec[2] + F_prop[:, 2]
            M_ext_x = M_g[0] + M_prop[:, 0]
            M_ext_y = M_g[1] + M_prop[:, 1]
            b_mat = np.column_stack([-F_ext_z, -M_ext_x, -M_ext_y])
            ok_n, _, N_arr = batch_4load_solve(p_c, b_mat, min_N=min_N)
            if not np.any(ok_n):
                continue

            if objective == "static":
                N_tot = np.maximum(0.0, W_cos - F_prop[:, 2])
                sc = F_prop[:, 0] + MU * N_tot - W_sin
            elif objective == "noscrub":
                cg = np.abs(pose["e_roll"][:, 0])
                mu_n = MU * N_arr
                ft_ns = (np.minimum(mu_n, F_W_MAX) * cg[None, :]).sum(axis=1)
                sc = F_prop[:, 0] + ft_ns - W_sin
            else:  # scrub
                cg = np.abs(pose["e_roll"][:, 0])
                sg = np.abs(pose["e_lat"][:, 0])
                mu_n = MU * N_arr
                is_zero = sg < 1e-4
                ft_each = np.where(
                    is_zero[None, :],
                    np.minimum(mu_n, F_W_MAX),
                    np.where(
                        mu_n <= F_W_MAX,
                        mu_n * cg[None, :],
                        F_W_MAX * cg[None, :] - np.sqrt(np.maximum(0.0, mu_n * mu_n - F_W_MAX * F_W_MAX)) * sg[None, :],
                    ),
                )
                sc = F_prop[:, 0] + ft_each.sum(axis=1) - W_sin

            sc = np.where(ok_n, sc, -1e18)
            idx_max = int(np.argmax(sc))
            val_max = float(sc[idx_max])
            if val_max > best_sc - 25.0 and val_max > -1e17:
                if val_max > best_sc:
                    best_sc = val_max
                top_cands.append((val_max, pose, fmat[idx_max]))
                if len(top_cands) > 40:
                    top_cands.sort(key=lambda x: -x[0])
                    top_cands = top_cands[:40]

        if not top_cands:
            return None
        top_cands.sort(key=lambda x: -x[0])

        best_res = None
        best_final_sc = -1e18
        for _, pose, fvec in top_cands:
            res = self.eval_single_exact(
                pose, fvec, theta_deg, eta_rev, min_N=min_N,
                motor_I_cap=motor_I_cap, enforce_bus=enforce_bus,
                need_static_lp=(objective == "static" or theta_deg == 90.0),
            )
            if res is None:
                continue
            if enforce_servo and not res["servo_ok"]:
                continue
            sc = res["margin_T_static_N"] if objective == "static" else (res["margin_T_noscrub_N"] if objective == "noscrub" else res["margin_T_scrub_N"])
            if sc > best_final_sc:
                best_final_sc = sc
                best_res = res
        return best_res


def build_tilt_grid(orientation: str, nocol: bool) -> list[np.ndarray]:
    if orientation == "belly":
        a_vals = [25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 82.0, 85.0, 88.0, 90.0] if nocol else [0.0, 20.0, 40.0, 60.0, 75.0, 88.0]
    else:
        a_vals = [0.0, 6.0, 12.0, 18.0, 22.0, 24.0, 24.7] if nocol else [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0, 89.0]
    seen, out = set(), []
    for a1 in a_vals:
        for a2 in a_vals:
            for arr in ([a1, a1, a2, a2], [a1, a2, a2, a1]):
                k = tuple(arr)
                if k not in seen:
                    seen.add(k)
                    out.append(np.array(arr, dtype=float))
    return out


def build_force_matrix(model: R9HW2Model, eta_rev: float, motor_I_cap: float = 65.0, enforce_bus: bool = True, wheel_only: bool = False) -> np.ndarray:
    if wheel_only:
        return np.zeros((1, 4))
    if eta_rev <= 0.0:
        tmpls = [
            [0, 0, 0, 0], [1, 1, 1, 1],
            [0.5, 0.5, 1, 1], [1, 1, 0.5, 0.5],
            [0.7, 0.7, 1, 1], [1, 1, 0.7, 0.7],
            [1, 0, 0, 1], [0, 1, 1, 0],
            [1, 1, 0, 0], [0, 0, 1, 1],
            [1, 0.3, 0.3, 1], [0.3, 1, 1, 0.3],
        ]
    else:
        tmpls = [
            [0, 0, 0, 0], [1, 1, 1, 1], [-1, -1, -1, -1],
            [1, -1, -1, 1], [-1, 1, 1, -1],
            [1, -0.8, -0.8, 1], [-0.8, 1, 1, -0.8],
            [0.8, -1, -1, 0.8], [-1, 0.8, 0.8, -1],
            [1, -0.5, -0.5, 1], [-0.5, 1, 1, -0.5],
            [0.5, -1, -1, 0.5], [-1, 0.5, 0.5, -1],
            [0, -1, -1, 0], [-1, 0, 0, -1],
            [0, 1, 1, 0], [1, 0, 0, 1],
            [0.5, 0.5, 1, 1], [1, 1, 0.5, 0.5],
            [-0.5, -0.5, -1, -1], [-1, -1, -0.5, -0.5],
        ]
    rows = []
    for t in tmpls:
        tv = np.array(t, dtype=float)
        if np.all(tv == 0):
            rows.append(np.zeros(4))
            continue
        lo, hi = 0.0, 55.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if model.check_electrical(tv * mid, eta_rev, 1.0, motor_I_cap, enforce_bus)["ok"]:
                lo = mid
            else:
                hi = mid
        for frac in (0.998, 0.85, 0.7, 0.5, 0.3):
            rows.append(tv * (lo * frac))
    return np.unique(np.round(np.array(rows), 4), axis=0)


def main() -> None:
    t0 = time.time()
    model = R9HW2Model()
    print(f"R9/HW2 loaded: m={model.total_mass:.6f} kg, W={model.weight_N:.6f} N, F_w_max={F_W_MAX:.6f} N/wheel")

    # 1. Precompute pose caches (psi=0 & rotated)
    pose0_map = {}
    for orient in ("belly", "back"):
        for nocol in (True, False):
            plist = []
            for a in build_tilt_grid(orient, nocol):
                p0 = model.solve_4wheel_pose0(orient, a)
                if p0["max_gap_m"] > 2.5e-3:
                    continue
                if nocol and p0["clr_min_m"] < -1e-4:
                    continue
                plist.append(p0)
            pose0_map[(orient, nocol)] = plist
            print(f"  pose0[{orient}, nocol={nocol}]: {len(plist)}")

    def expand_psi(p0_list: list[dict], psi_list: list[float]) -> list[dict]:
        return [rotate_pose_psi(p0, psi) for p0 in p0_list for psi in psi_list]

    psi_any = [0.0, 30.0, 45.0, 60.0, 90.0, -90.0, -60.0, -45.0, -30.0, 180.0]

    # 2. Precompute force matrices
    fmat_w = build_force_matrix(model, 0.0, 80.0, True, wheel_only=True)
    fmat_s80 = build_force_matrix(model, 0.0, 80.0, True)
    fmat_s80_nb = build_force_matrix(model, 0.0, 80.0, False)
    fmat_r70 = build_force_matrix(model, 0.70, 65.0, True)
    fmat_r100 = build_force_matrix(model, 1.00, 65.0, True)

    # 3. Anchors
    anchors_clr = {}
    for orient in ("belly", "back"):
        anchors_clr[orient] = [
            dict(alpha=a, clr_mm=round(p["clr_min_m"] * 1000.0, 2), part=p["clr_part"], d_N_m=round(p["d_N"], 4))
            for a in (0, 10, 18, 24, 24.8, 30, 45, 60, 75, 90)
            for p in [model.solve_4wheel_pose0(orient, np.full(4, float(a)))]
        ]

    elec_anchors = {}
    for label, eta_r, signs, soc, cap, enf in [
        ("4pos_soc1_80", 0.0, [1, 1, 1, 1], 1.0, 80.0, True),
        ("4pos_soc1_65", 0.0, [1, 1, 1, 1], 1.0, 65.0, True),
        ("4rev070_soc1_65", 0.70, [-1, -1, -1, -1], 1.0, 65.0, True),
        ("4rev100_soc1_65", 1.00, [-1, -1, -1, -1], 1.0, 65.0, True),
        ("2pos_2rev070_soc1_65", 0.70, [1, -1, -1, 1], 1.0, 65.0, True),
        ("2pos_2rev100_soc1_65", 1.00, [1, -1, -1, 1], 1.0, 65.0, True),
        ("2pos_only_soc1_80", 0.0, [0, 1, 1, 0], 1.0, 80.0, True),
        ("2rev070_only_soc1_65", 0.70, [0, -1, -1, 0], 1.0, 65.0, True),
        ("4pos_soc05_80", 0.0, [1, 1, 1, 1], 0.5, 80.0, True),
        ("4pos_nobus_80", 0.0, [1, 1, 1, 1], 1.0, 80.0, False),
        ("4pos_nobus_65", 0.0, [1, 1, 1, 1], 1.0, 65.0, False),
        ("2pos_nobus_80", 0.0, [0, 1, 1, 0], 1.0, 80.0, False),
    ]:
        env = model.max_thrust_envelope(np.array(signs), eta_r, soc, cap, enf)
        elec_anchors[label] = dict(
            f_each_N=round(env["f_each_max"], 3), f_sum_N=round(env["f_sum_max"], 3),
            omega_rad_s=round(float(np.max(env["w"])), 1), I_m_A=round(env["max_I_m"], 2),
            I_esc_A=round(env["max_I_esc"], 2), V_bus_V=round(env["V_bus"], 3),
            P_tot_W=round(env["P_tot"], 1), binding=env["binding"],
        )

    # 4. Task B: 90° Wall Anatomy (deep exact!)
    print("\n--- Task B: 90° Wall Anatomy ---")
    wall90 = {}
    p_b_nc = expand_psi(pose0_map[("belly", True)], psi_any)
    p_k_nc = expand_psi(pose0_map[("back", True)], psi_any)
    p_k_ig = expand_psi(pose0_map[("back", False)], psi_any)
    p_b_ig = expand_psi(pose0_map[("belly", False)], psi_any)

    for key, plist, fm, eta_r, obj, enfs, enfb, icap in [
        ("stock_belly_psiAny_scrub", p_b_nc, fmat_s80, 0.0, "scrub", False, True, 80.0),
        ("stock_belly_psiAny_static", p_b_nc, fmat_s80, 0.0, "static", False, True, 80.0),
        ("stock_belly_igCol_psiAny_scrub", p_b_ig, fmat_s80, 0.0, "scrub", False, True, 80.0),
        ("stock_back_psi0_scrub", pose0_map[("back", True)], fmat_s80, 0.0, "scrub", False, True, 80.0),
        ("stock_back_psiAny_scrub", p_k_nc, fmat_s80, 0.0, "scrub", False, True, 80.0),
        ("stock_back_psiAny_static", p_k_nc, fmat_s80, 0.0, "static", False, True, 80.0),
        ("stock_back_psiAny_static_servo", p_k_nc, fmat_s80, 0.0, "static", True, True, 80.0),
        ("stock_back_igCol_psiAny_scrub", p_k_ig, fmat_s80, 0.0, "scrub", False, True, 80.0),
        ("stock_back_igCol_noBus_psiAny_scrub", p_k_ig, fmat_s80_nb, 0.0, "scrub", False, False, 80.0),
        ("rev070_belly_psi0_scrub", pose0_map[("belly", True)], fmat_r70, 0.70, "scrub", False, True, 65.0),
        ("rev070_belly_psiAny_scrub", p_b_nc, fmat_r70, 0.70, "scrub", False, True, 65.0),
        ("rev070_belly_psiAny_scrub_servo", p_b_nc, fmat_r70, 0.70, "scrub", True, True, 65.0),
        ("rev070_belly_psiAny_static", p_b_nc, fmat_r70, 0.70, "static", False, True, 65.0),
        ("rev070_belly_psiAny_static_servo", p_b_nc, fmat_r70, 0.70, "static", True, True, 65.0),
        ("rev070_back_psiAny_scrub", p_k_nc, fmat_r70, 0.70, "scrub", False, True, 65.0),
        ("rev070_back_psiAny_static", p_k_nc, fmat_r70, 0.70, "static", False, True, 65.0),
        ("rev070_back_igCol_psiAny_scrub", p_k_ig, fmat_r70, 0.70, "scrub", False, True, 65.0),
        ("rev100_belly_psiAny_scrub", p_b_nc, fmat_r100, 1.00, "scrub", False, True, 65.0),
        ("rev100_belly_psiAny_scrub_servo", p_b_nc, fmat_r100, 1.00, "scrub", True, True, 65.0),
        ("rev100_belly_psiAny_static", p_b_nc, fmat_r100, 1.00, "static", False, True, 65.0),
        ("rev100_belly_psiAny_static_servo", p_b_nc, fmat_r100, 1.00, "static", True, True, 65.0),
        ("rev100_back_psiAny_scrub", p_k_nc, fmat_r100, 1.00, "scrub", False, True, 65.0),
        ("rev100_back_igCol_psiAny_scrub", p_k_ig, fmat_r100, 1.00, "scrub", False, True, 65.0),
    ]:
        res = model.batch_search(plist, fm, 90.0, eta_r, obj, min_N=0.05, motor_I_cap=icap, enforce_bus=enfb, enforce_servo=enfs)
        wall90[key] = res
        if res is None:
            print(f"  90° {key:38s}: INFEASIBLE")
        else:
            print(f"  90° {key:38s}: psi={res['psi_deg']:6.1f} α={res['alpha_deg']} F={res['forces_N']} clr={res['clr_min_mm']:6.2f}mm minN={res['min_N_N']:5.2f} mStat={res['margin_T_static_N']:7.2f} mScrub={res['margin_T_scrub_N']:7.2f} srv={res['servo_ok']} τt={res['tau_tilt_Nm']}")

    # 5. Deep sweep of eta_rev threshold on 90° wall (Belly-Down, psi=90°, asymmetric F_L/F_R & a_L/a_R!)
    print("\n--- Exact eta_rev threshold sweep on 90° wall (Belly-Down, psi=90°) ---")
    eta_sweep = []
    # Build fine pose list at psi=90 with aL in [70..90], aR in [70..90]
    fine_poses_90 = []
    for aL in (60.0, 70.0, 75.0, 80.0, 82.0, 84.0, 86.0, 88.0, 89.0, 90.0):
        for aR in (60.0, 70.0, 75.0, 80.0, 82.0, 84.0, 86.0, 88.0, 89.0, 90.0):
            p0 = model.solve_4wheel_pose0("belly", np.array([aL, aR, aR, aL]))
            if p0["max_gap_m"] <= 2.5e-3 and p0["clr_min_m"] >= 0.0:
                fine_poses_90.append(rotate_pose_psi(p0, 90.0))

    for eta_r in (0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96, 0.98, 1.00):
        # Build dense asymmetric (fL <= 0, fR >= 0) force matrix obeying dual-4S + 65A
        f_rows = []
        for fL in np.linspace(-30.0, -5.0, 26):
            for fR in np.linspace(5.0, 32.0, 28):
                fv = np.array([fL, fR, fR, fL])
                if model.check_electrical(fv, eta_r, 1.0, 65.0, True)["ok"]:
                    f_rows.append(fv)
        fm_eta = np.array(f_rows)
        r_ns = model.batch_search(fine_poses_90, fm_eta, 90.0, eta_r, "scrub", min_N=0.01, motor_I_cap=65.0, enforce_bus=True, enforce_servo=False)
        r_sv = model.batch_search(fine_poses_90, fm_eta, 90.0, eta_r, "scrub", min_N=0.01, motor_I_cap=65.0, enforce_bus=True, enforce_servo=True)
        # Also compute max achievable total upward force F_T and pitch moment M_S vs required M_g
        best_ft = float(np.max(np.abs(fm_eta).sum(axis=1))) if len(fm_eta) else 0.0
        eta_sweep.append(dict(eta_rev=eta_r, max_F_sum_2pos_2rev_N=round(best_ft, 2), best_noservo=r_ns, best_with_servo=r_sv))
        ns_str = "INFEAS" if r_ns is None else f"mScrub={r_ns['margin_T_scrub_N']:+.2f}N minN={r_ns['min_N_N']:.2f}N α={r_ns['alpha_deg']} F={r_ns['forces_N']} τt={r_ns['tau_tilt_Nm']} srv={r_ns['servo_ok']}"
        sv_str = "INFEAS" if r_sv is None else f"mScrub={r_sv['margin_T_scrub_N']:+.2f}N minN={r_sv['min_N_N']:.2f}N"
        print(f"  eta_rev={eta_r:.2f}: maxFsum={best_ft:6.2f}N | noSrv={ns_str} | withSrv={sv_str}")

    # 6. Task B extra: Compute exact static-hold solution for stock Back-Down WITH tau_tilt <= 6.0 Nm
    print("\n--- Fine check: stock Back-Down 90° static hold with servo <= 6.0 Nm ---")
    f_stock_fine = np.array([[f, f, f, f] for f in np.linspace(5.0, 28.45, 48)])
    r_stock_back_stat_srv = model.batch_search(
        expand_psi(pose0_map[("back", True)], [0.0, 90.0, -90.0]),
        f_stock_fine, 90.0, 0.0, "static", min_N=0.05, motor_I_cap=80.0, enforce_bus=True, enforce_servo=True
    )
    wall90["stock_back_psiAny_static_servo_fine"] = r_stock_back_stat_srv
    print("  stock_back_static_servo_fine:", None if r_stock_back_stat_srv is None else (
        r_stock_back_stat_srv["psi_deg"], r_stock_back_stat_srv["alpha_deg"],
        r_stock_back_stat_srv["forces_N"], r_stock_back_stat_srv["min_N_N"],
        r_stock_back_stat_srv["margin_T_static_N"], r_stock_back_stat_srv["tau_tilt_Nm"]
    ))

    # 7. Task A: Full Theta Sweep (compact psi set for speed: [0, 45, 90, -90])
    print("\n--- Task A: Full Theta Sweep ---")
    psi_sweep = [0.0, 45.0, 90.0, -90.0]
    p_b_sw = expand_psi(pose0_map[("belly", True)], psi_sweep)
    p_k_sw = expand_psi(pose0_map[("back", True)], psi_sweep)
    sweep = {}
    for mode, eta_r, fm, icap in [
        ("wheel_only", 0.0, fmat_w, 80.0),
        ("stock", 0.0, fmat_s80, 80.0),
        ("rev_070", 0.70, fmat_r70, 65.0),
        ("rev_100", 1.00, fmat_r100, 65.0),
    ]:
        sweep[mode] = {}
        for variant, plist, obj in [
            ("belly_psi0_scrub", pose0_map[("belly", True)], "scrub"),
            ("belly_psiAny_scrub", p_b_sw, "scrub"),
            ("belly_psiAny_static", p_b_sw, "static"),
            ("back_psi0_scrub", pose0_map[("back", True)], "scrub"),
            ("back_psiAny_scrub", p_k_sw, "scrub"),
            ("back_psiAny_static", p_k_sw, "static"),
        ]:
            rows = [model.batch_search(plist, fm, th, eta_r, obj, min_N=0.05, motor_I_cap=icap) for th in THETAS_DEG]
            sweep[mode][variant] = rows
            s_str = " ".join(
                f"{th:g}:{(r['margin_T_scrub_N'] if obj=='scrub' else r['margin_T_static_N']):+.1f}({r['psi_deg']:.0f})"
                if r else f"{th:g}:NONE"
                for th, r in zip(THETAS_DEG, rows)
            )
            print(f"  {mode:10s} | {variant:20s} => {s_str}")

    # 8. Exact theta_max brackets (0.1° resolution!)
    print("\n--- Exact theta_max brackets (clr>=0, min_N>=0.05) ---")
    theta_max = {}
    for label, plist, fm, eta_r, obj, enfs, icap in [
        ("wheel_only_belly_psi0", pose0_map[("belly", True)], fmat_w, 0.0, "scrub", False, 80.0),
        ("stock_belly_psi0_scrub_noServo", pose0_map[("belly", True)], fmat_s80, 0.0, "scrub", False, 80.0),
        ("stock_belly_psi0_scrub_servo", pose0_map[("belly", True)], fmat_s80, 0.0, "scrub", True, 80.0),
        ("stock_belly_psiAny_scrub_noServo", p_b_sw, fmat_s80, 0.0, "scrub", False, 80.0),
        ("stock_belly_psiAny_static_noServo", p_b_sw, fmat_s80, 0.0, "static", False, 80.0),
        ("stock_back_psi0_scrub_noServo", pose0_map[("back", True)], fmat_s80, 0.0, "scrub", False, 80.0),
        ("stock_back_psiAny_scrub_noServo", p_k_sw, fmat_s80, 0.0, "scrub", False, 80.0),
        ("stock_back_psiAny_static_noServo", p_k_sw, fmat_s80, 0.0, "static", False, 80.0),
        ("stock_back_psiAny_static_servo", expand_psi(pose0_map[("back", True)], [0.0, 90.0, -90.0]), f_stock_fine, 0.0, "static", True, 80.0),
        ("rev070_belly_psi0_scrub_noServo", pose0_map[("belly", True)], fmat_r70, 0.70, "scrub", False, 65.0),
        ("rev070_belly_psiAny_scrub_noServo", p_b_sw, fmat_r70, 0.70, "scrub", False, 65.0),
        ("rev070_belly_psiAny_static_noServo", p_b_sw, fmat_r70, 0.70, "static", False, 65.0),
        ("rev100_belly_psiAny_scrub_noServo", p_b_sw, fmat_r100, 1.00, "scrub", False, 65.0),
        ("rev100_belly_psiAny_scrub_servo", p_b_sw, fmat_r100, 1.00, "scrub", True, 65.0),
        ("rev100_belly_psiAny_static_servo", p_b_sw, fmat_r100, 1.00, "static", True, 65.0),
        ("rev070_back_psiAny_scrub_noServo", p_k_sw, fmat_r70, 0.70, "scrub", False, 65.0),
    ]:
        r90 = model.batch_search(plist, fm, 90.0, eta_r, obj, min_N=0.05, motor_I_cap=icap, enforce_servo=enfs)
        m90 = (r90["margin_T_scrub_N"] if obj == "scrub" else r90["margin_T_static_N"]) if r90 else -1e9
        if m90 >= 0.0:
            lo, best_r = 90.0, r90
        else:
            lo, hi, best_r = 5.0, 90.0, None
            for _ in range(11):
                mid = 0.5 * (lo + hi)
                r = model.batch_search(plist, fm, mid, eta_r, obj, min_N=0.05, motor_I_cap=icap, enforce_servo=enfs)
                mv = (r["margin_T_scrub_N"] if obj == "scrub" else r["margin_T_static_N"]) if r else -1e9
                if mv >= 0.0:
                    lo, best_r = mid, r
                else:
                    hi = mid
        theta_max[label] = dict(theta_max_deg=round(lo, 2), at_limit=best_r)
        print(f"  theta_max[{label:36s}] = {lo:6.2f}°")

    # 9. Task C: Dynamic / impulse / pulse bounds on 90° wall
    m = model.total_mass
    a_no_prop = G - 4 * F_W_MAX / m
    best_stock_90_m = max(
        [wall90[k]["margin_T_scrub_N"] for k in ("stock_belly_psiAny_scrub", "stock_back_psiAny_scrub") if wall90[k] is not None]
    )
    stock_gap_90 = max(0.0, -best_stock_90_m)
    a_best_stock = stock_gap_90 / m
    coast_rows = []
    for v0 in (0.96, 1.5, 2.0, 3.0, 5.0, 8.0):
        tn = v0 / a_no_prop
        tb = v0 / a_best_stock
        coast_rows.append(dict(
            v0_mps=v0, KE_J=round(0.5 * m * v0 * v0, 2),
            t_stop_no_prop_s=round(tn, 3), h_rise_no_prop_m=round(0.5 * v0 * v0 / a_no_prop, 3),
            t_stop_best_stock_s=round(tb, 3), h_rise_best_stock_m=round(0.5 * v0 * v0 / a_best_stock, 3),
            rise_at_T_stock_m={f"{T}s": round(float(v0 * min(T, tb) - 0.5 * a_best_stock * min(T, tb) ** 2), 3) for T in (0.5, 1.0, 2.0, 3.0)},
        ))
    # Also dynamic rise if rev_100 climbs vertically with its positive margin (ideal lower-bound drag ignored!)
    r100 = wall90["rev100_belly_psiAny_scrub_servo"]
    a_r100 = r100["margin_T_scrub_N"] / m if r100 else 0.0
    rev100_pulse = {f"{T}s": round(0.5 * a_r100 * T * T, 2) for T in (0.5, 1.0, 2.0, 3.0)}
    # And battery SOC drop over 3s at r100 power
    I_bus_r100 = r100["P_tot_W"] / r100["V_bus_V"] if r100 else 0.0
    dyn = dict(
        a_deficit_no_prop_mps2=round(a_no_prop, 3),
        stock_90_gap_N=round(stock_gap_90, 3),
        a_deficit_best_stock_mps2=round(a_best_stock, 3),
        wheel_max_ground_speed_mps=round(OMEGA_W_MAX * R_WHEEL, 3),
        wheel_rated_ground_speed_mps=round(OMEGA_W_KNEE * R_WHEEL, 3),
        stock_momentum_coast_cases=coast_rows,
        rev100_vertical_net_accel_no_aero_drag_mps2=round(a_r100, 3),
        rev100_rise_from_rest_no_drag_m=rev100_pulse,
        rev100_I_bus_A=round(I_bus_r100, 1),
        rev100_soc_drop_3s_pct=round(100.0 * I_bus_r100 * 3.0 / (10.0 * 3600.0), 2),
        # What about stock 20° sustained vs oblique run on 90° wall?
        # Diagonal slope on a vertical wall does NOT reduce gravity sin(90°)!
        oblique_crab_on_90_note="On a 90° vertical wall, moving diagonally at angle β from horizontal reduces climb component to sin(β)*v but gravity projection along the diagonal is STILL mg*sin(β)! So diagonal crabbing at ψ≠0 NEVER reduces the required force-to-weight ratio against gravity — its ONLY real benefit is rotating R9's +X_b tilt axis to align prop thrust with vertical +T!",
    )

    out = dict(
        meta=dict(
            archive=str(ARCHIVE.relative_to(ROOT)),
            archive_sha256=EXPECTED_ARCHIVE_SHA,
            hw_json=str(HW_PATH.relative_to(ROOT)),
            total_mass_kg=round(model.total_mass, 6),
            weight_N=round(model.weight_N, 6),
            base_mass_kg=round(model.base_mass, 6),
            base_com_m=[round(float(x), 6) for x in model.base_com],
            F_w_max_per_wheel_N=round(F_W_MAX, 6),
            F_w_max_total_N=round(4 * F_W_MAX, 6),
            tau_w_max_Nm=round(TAU_W_MAX, 6),
            omega_w_max_rad_s=OMEGA_W_MAX,
            omega_w_knee_rad_s=round(OMEGA_W_KNEE, 4),
            omega_p_max_rad_s=OMEGA_P_MAX,
            tau_tilt_max_Nm=TAU_TILT_MAX,
            tau_swing_max_Nm=TAU_SWING_MAX,
            mu=MU,
            KF=model.KF, KQ=model.KQ, KT=round(model.KT, 8), RM=model.RM,
            ESC_eff=model.ESC_EFF, R_flight_ohm=model.R_FLIGHT,
        ),
        anchors_clearance=anchors_clr,
        anchors_electrical=elec_anchors,
        wall90_anatomy=wall90,
        eta_rev_threshold_90=eta_sweep,
        theta_sweep=sweep,
        theta_max_brackets=theta_max,
        dynamic_90=dyn,
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nDone in {time.time() - t0:.2f}s. Saved {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
