"""Demo 4 (new behaviour): **split-mode coordinated slope climb**.

Behaviour (what the user asked for):
    car mode drive up the 25 deg ramp  ->  morph on the slope into *split mode*
    (front pair folds down, rear pair keeps pointing at the sky)  ->  coordinated climb.

Why split the arms?  With the official 2-arm ATMO geometry the front and rear
rotor/wheel pairs share one hinge, so on a slope the rear thrusters are dragged off
vertical.  With four independent arms the body pitch is absorbed by the arms:

    rear arm  = gamma       -> rear thrust axis vertical in the world
    front arm = gamma + 90  -> front thrust axis horizontal: it pushes uphill and its
                               reaction presses the front wheels into the ramp
    gamma     = measured body pitch on the ramp (auto-trim, ~33 deg on a 25 deg ramp)

so the front/rear thrust axes stay exactly 90 deg apart even though the body is
pitched 33 deg.  (The body pitch is set by the geometry: once the front arm is folded
the front wheels sit 34 mm below the rear ones.)

The paper's NMPC has no meaning here (it assumes one common tilt angle phi), so the
controller is hierarchical:
    * rear rotors : feed-forward lift + pitch-rate damping      (attitude / weight)
    * front rotors: feed-forward push along the slope            (traction assist)
    * wheels      : velocity servos (differential drive)         (speed)
    * arms        : position servos, angles scheduled from the measured pitch

Usage: ~/项目/机器人/atmo_simv/bin/python demo_split.py [--verbose] [--slope 25]
"""
import os
import sys
import argparse
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_split as B

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

KT, G = 28.15, 9.81                 # paper thrust coefficient [N/unit], gravity
DT, SUB = 0.02, 20                  # control 50 Hz, physics 1 kHz
NAMES = [s[0] for s in B.STATIONS]  # FL, FR, RL, RR
LEFT, RIGHT = (0, 2), (1, 3)
FRONT, REAR = (0, 1), (2, 3)
R_W = B.R_WHEEL
R_ROT = 0.055                     # rotor disc radius [m] (from m4.sdf)

# ---- mission ---------------------------------------------------------------
X_MORPH = 1.00        # begin the flat->ramp approach here (car mode)
X_SPLIT = 1.55        # morph into split mode here (all four wheels already on the ramp)
X_GOAL = 5.30         # end of the climb (ramp surface 1.20 -> 6.09)
V_DRIVE, V_CLIMB, V_MORPH = 0.80, 0.50, 0.20   # slow down while the legs fold
T_MORPH, T_TRIM, T_RAMP_U = 4.00, 1.50, 1.50

# ---- thrust / control tuning ----------------------------------------------
U_REAR_MORPH = 0.10   # per rear rotor while morphing (offloads the legs during the fold)
U_REAR_CLIMB = 0.45   # feedforward: rear rotors carry most of the weight
U_FRONT_CLIMB = 0.28  # feedforward: front rotors push along the slope
N_REAR_REF = 0.5      # target rear-pair normal load [N]: 5-10 N = rear wheels skim
KP_LOAD = 0.012       # [thrust per N] rear-load loop -> rear thrust
KI_LOAD = 0.030       # [thrust per (N.s)] integral of the rear-load loop (kills the 4 N offset)
LOAD_I_MAX = 0.15     # anti-windup clamp on the load integrator
KP_VF = 0.9           # [thrust per m/s] along-slope speed loop -> front thrust
KP_PITCH = 1.20       # [thrust / rad] damping of the pitch error
KD_PITCH = 0.03       # [thrust / (rad/s)] pitch-rate damping
PITCH_DEADBAND = 4.0  # [deg]
KP_ROLL, KD_ROLL = 0.30, 0.04   # roll: weak disturbance, slow drift -> needs gain
KP_TAU = 2.0          # wheels are trim only (the thrusters climb)
KI_TAU = 0.8
TAU_MAX = 1.6         # wheel torque limit [N.m] - anti-slip trim, not propulsion
TAU_I_MAX = 0.3
GAMMA_TAU = 0.5       # auto-trim time constant during the approach [s]
GAMMA_TAU_CLIMB = 1.0e9 # slow auto-trim while climbing [s]


FF_FRONT_SLOPE = 0.006   # front thrust feedforward per extra degree of pitch past 33 deg
FF_GAMMA_REF = 33.0      # body pitch on the 25 deg reference slope

# ---- climb: pitch-attitude controller (rear pair airborne) -------------------
# Measured pitch-moment arms at the 25 deg trim pose (probe_pitch.py), per unit
# thrust on BOTH rotors of a pair, nose-DOWN positive:
#     rear pair  dM_y/du = +8.86 N.m      front pair dM_y/du = +6.29 N.m
#     wheel torque reaction   dM_y/dtau = -4.0 N.m per N.m  (nose up)
# While all four wheels touch the ramp the pitch is locked by the wheel geometry.
# Once the rear pair lifts, pitch is a free (slightly unstable) DOF and the rear
# thrust is the only fast bi-directional actuator: more uR -> nose down, less uR
# -> the tail falls / nose rises.  So: PD(+I) on pitch -> rear thrust, with the
# reference FROZEN at the end of the trim phase (never re-read from the plant).
ATT_MODE = True          # False = previous load-allocation climb (A/B only)
TH_FILT_TAU = 0.20       # [s] pitch filter that defines the trim-end reference
# The trimmed (all four wheels on the ramp) pitch is a GEOMETRIC lock.  Holding the
# nose exactly there leaves the rear pair with ~0.2 deg * 0.35 m = 1 mm of clearance,
# so it keeps clipping the ramp (measured spikes of 30 N at 35 deg).  Aiming the
# reference this far below the trimmed pitch buys real clearance without leaving the
# +-3 deg band: 1.5 deg * 0.35 m = 9 mm of rear-wheel daylight.
TH_LIFT = 1.50           # [deg] reference offset below the trimmed pitch
U_R_ENTRY0 = 0.40        # rear thrust per rotor when the rear pair lifts off
U_R_ENTRY1 = 0.55        # end of the controlled-entry ramp
T_ENTRY_A = 0.70         # [s] U_REAR_MORPH -> U_R_ENTRY0 (rear pair still loaded)
T_ENTRY_B = 1.00         # [s] U_R_ENTRY0 -> U_R_ENTRY1 (starts at rear lift-off)
N_REAR_OFF = 3.0         # [N] rear-pair load counted as "rear pair left the ground"
U_R_PUSH = 0.15          # [thrust/s] slow push after T_ENTRY_A until the rear pair lifts
U_R_ENTRY_DELTA = 0.03   # cap the entry ramp this far above the measured lift-off thrust
# Plant identification (exp_pitch.py, uR step +0.05 at the 25 deg trim pose):
#   d(pitch)/d(uR) ~ -200 deg/unit (=-3.5 rad/unit), lightly damped ~2.6 rad/s
#   pendulum mode, front-thrust channel is ~10x weaker and slow, wheel torque
#   reaction is negligible.  Loop gain KP_ATT*3.5 ~ 1.75, D adds the damping.
KP_ATT = 0.55            # [thrust per rad]      pitch-attitude P
KD_ATT = 0.22            # [thrust per rad/s]    pitch-rate damping
KI_ATT = 0.90            # [thrust per (rad.s)]  attitude integral (trims the offset)
ATT_I_MAX = 0.16         # integrator clamp [thrust]
DU_ATT_MAX = 0.35        # +/- authority of the feedback around the entry schedule
U_R_MIN, U_R_MAX = 0.04, 0.90
# front thrust: speed actuator, hard-capped by the front-pair normal load
UF_CAP0 = 0.34           # [thrust] front cap when the front load is nominal
K_UF_LOAD = 0.030        # [thrust per N] cap reduction per N of front-load excess
N_FRONT_MAX = 33.0       # [N] front-pair load above which the cap starts closing
UF_MIN, UF_MAX = 0.02, 0.34


def smoothstep(a):
    a = np.clip(a, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def ge_gain(tilt_from_vertical, h):
    """Per-rotor ground effect (paper Fig.3c fit, extended to a horizontal rotor)."""
    deg = np.rad2deg(abs(tilt_from_vertical))
    A = np.interp(deg, [0, 30, 40, 50, 60, 70, 85, 90], [0.0, 0.02, 0.12, 0.20, 0.10, -0.15, -0.15, 0.0])
    return float(1.0 + A * np.exp(-max(h, -0.05) / 0.15))


class SplitSim:
    """MuJoCo plant for the 4-arm split ATMO."""

    def __init__(self, slope_deg=25.0):
        self.deg = slope_deg
        fn = "atmo_split_slope.xml" if abs(slope_deg - 25.0) < 1e-6 else "atmo_split_slope%d.xml" % round(slope_deg)
        if not os.path.exists(os.path.join(HERE, fn)):
            raise SystemExit("missing %s - run build_split.py --slopes %d" % (fn, slope_deg))
        self.M = mujoco.MjModel.from_xml_path(os.path.join(HERE, fn))
        self.D = mujoco.MjData(self.M)
        self.Mtot = float(self.M.body_mass.sum())
        if slope_deg > 0:
            self.surface = lambda xx: B.ramp_surface(xx, slope_deg)
        else:
            self.surface = lambda xx: np.zeros_like(np.asarray(xx, float))
        b = lambda n: mujoco.mj_name2id(self.M, mujoco.mjtObj.mjOBJ_BODY, n)
        j = lambda n: mujoco.mj_name2id(self.M, mujoco.mjtObj.mjOBJ_JOINT, n)
        a = lambda n: mujoco.mj_name2id(self.M, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.rot = [b("rotor" + n) for n in NAMES]
        self.whl = [b("wheel" + n) for n in NAMES]
        self.armb = [b("arm" + n) for n in NAMES]
        self.base = b("base")
        self.qadr_arm = [self.M.jnt_qposadr[j("arm" + n)] for n in NAMES]
        self.dadr_whl = [self.M.jnt_dofadr[j("wheel" + n)] for n in NAMES]
        self.act_arm = [a("servo" + n) for n in NAMES]
        self.act_whl = [a("drive" + n) for n in NAMES]
        self.wheel_gid = [mujoco.mj_name2id(self.M, mujoco.mjtObj.mjOBJ_GEOM, "wheel%s_geom" % n)
                          for n in NAMES]

    # ------------------------------------------------------------------ primitives
    def reset(self, x, z=None, pitch_deg=0.0):
        mujoco.mj_resetData(self.M, self.D)
        self.D.qpos[0] = x
        self.D.qpos[2] = (float(self.surface(x)) + 0.02) if z is None else z
        c, s = np.cos(np.radians(-pitch_deg) / 2), np.sin(np.radians(-pitch_deg) / 2)
        self.D.qpos[3:7] = (c, 0.0, s, 0.0)
        for i in range(4):
            self.D.qpos[self.qadr_arm[i]] = 0.0
            self.D.ctrl[self.act_arm[i]] = 0.0
            self.D.ctrl[self.act_whl[i]] = 0.0
        mujoco.mj_forward(self.M, self.D)

    def set_arms(self, front, rear):
        for i in FRONT:
            self.D.ctrl[self.act_arm[i]] = front
        for i in REAR:
            self.D.ctrl[self.act_arm[i]] = rear

    def set_wheels(self, tau):
        """torque command [N.m] on the four wheel motors."""
        for i in range(4):
            self.D.ctrl[self.act_whl[i]] = float(np.clip(tau, -6.0, 6.0))

    def apply_thrust(self, u, ge=True):
        surf = float(self.surface(self.D.qpos[0]))
        for i, bid in enumerate(self.rot):
            Rm = self.D.xmat[bid].reshape(3, 3)
            ax = Rm[:, 2]
            gain = 1.0
            if ge:
                gain = ge_gain(np.arccos(np.clip(ax[2], -1, 1)), self.D.xpos[bid][2] - surf)
            self.D.xfrc_applied[bid, 0:3] = ax * (KT * u[i] * gain)
            self.D.xfrc_applied[bid, 3:6] = 0.0

    def step(self, u, front, rear, tau, ge=True):
        self.set_arms(front, rear)
        self.set_wheels(tau)
        self.apply_thrust(u, ge)
        for _ in range(SUB):
            mujoco.mj_step(self.M, self.D)

    # ------------------------------------------------------------------ observation
    def state(self):
        d = self.D
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, d.qpos[3:7])
        Rm = Rm.reshape(3, 3)
        w = d.qvel[3:6]
        axes = np.array([d.xmat[b].reshape(3, 3)[:, 2] for b in self.rot])
        return dict(x=float(d.qpos[0]), y=float(d.qpos[1]), z=float(d.qpos[2]),
                    pitch=float(np.rad2deg(np.arcsin(np.clip(Rm[2, 0], -1, 1)))),
                    roll=float(np.rad2deg(np.arcsin(np.clip(Rm[2, 1], -1, 1)))),
                    pitch_rate=float(np.rad2deg(Rm[:, 1] @ w)),
                    roll_rate=float(np.rad2deg(Rm[:, 0] @ w)),
                    vx=float(d.qvel[0]), vz=float(d.qvel[2]),
                    wvel=np.array([d.qvel[a] for a in self.dadr_whl]),
                    arm=np.array([d.qpos[a] for a in self.qadr_arm]),
                    rot_pos=np.array([d.xpos[b] for b in self.rot]),
                    axes=axes, surf=float(self.surface(d.qpos[0])))

    def wheel_loads(self):
        out = np.zeros(4)
        f = np.zeros(6)
        for i in range(self.D.ncon):
            c = self.D.contact[i]
            for k, g in enumerate(self.wheel_gid):
                if g == c.geom1 or g == c.geom2:
                    mujoco.mj_contactForce(self.M, self.D, i, f)
                    out[k] += f[0]
        return out

    def snapshot(self):
        D = self.D
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, D.qpos[3:7])
        return dict(x=float(D.qpos[0]), z=float(D.qpos[2]), R=Rm.reshape(3, 3).copy(),
                    arm=np.array([D.xpos[b] for b in self.armb]),
                    rot=np.array([D.xpos[b] for b in self.rot]),
                    whl=np.array([D.xpos[b] for b in self.whl]),
                    axes=np.array([D.xmat[b].reshape(3, 3)[:, 2] for b in self.rot]))


# =========================================================================== run
def run(slope_deg=25.0, verbose=False, t_end=24.0, ge=True, ur=None, uf=None,
        front_drop=0.0):
    u_r_entry1 = U_R_ENTRY1 if ur is None else float(ur)
    u_r_entry0 = min(U_R_ENTRY0, u_r_entry1)
    ur = U_REAR_CLIMB if ur is None else ur
    uf = U_FRONT_CLIMB if uf is None else uf
    fd = np.deg2rad(front_drop)      # extra front-arm fold: lower rotor, thrust into the slope
    S = SplitSim(slope_deg)
    S.reset(-0.8)
    for _ in range(30):                      # settle on the floor
        S.step(np.zeros(4), 0.0, 0.0, 0.0)

    rows, snaps, frames = [], [], []
    u = np.zeros(4)
    front = rear = 0.0
    v_ref = 0.0
    tau = tau_i = 0.0
    ff_i = 0.0                     # rate-limited slope feedforward on the front thrust
    load_i = 0.0
    n_filt = 0.0
    gamma_hat = 0.0
    th_hat = 0.0                   # filtered body pitch -> frozen attitude reference
    th_ref = None                  # climb attitude reference, frozen at the end of trim
    att_i = 0.0                    # attitude integrator [thrust]
    ur_ff = 0.0                    # scheduled rear-pair thrust (controlled entry)
    ur_off = U_R_ENTRY0            # rear thrust at the instant the rear pair lifted
    t_off = None                   # climb time at which the rear pair left the ramp
    nf_filt = 0.0                  # filtered front-pair load
    du_att = 0.0                   # last attitude correction (logging)
    t = t_phase = 0.0
    phase = "drive"
    climb_i0 = None
    t_climb = None
    pitch_buf = []
    while t < t_end:
        st = S.state()
        loads = S.wheel_loads()

        # ---------------- phase machine -------------------------------------
        if phase == "drive":
            v_ref = V_DRIVE * smoothstep(t / 0.6)     # soft launch: no wheelie at t=0
            front = rear = 0.0
            if st["x"] > X_MORPH:
                phase, t_phase = "approach", 0.0
        if phase == "approach":
            front, rear = 0.0, 0.0
            v_ref = V_DRIVE
            if st["x"] > X_SPLIT:
                phase, t_phase = "morph", 0.0
                gamma_hat = 0.0
        if phase == "morph":
            # keep creeping: the folded legs are 34 mm lower at the front, and with the
            # wheels locked the position servos would fight the contact (100 N spikes)
            s = smoothstep(t_phase / T_MORPH)
            front, rear = s * np.pi / 2, 0.0
            v_ref = (1.0 - s) * V_DRIVE + s * V_MORPH
            if t_phase >= T_MORPH:
                phase, t_phase = "trim", 0.0
        if phase == "trim":
            gamma_hat += (st["pitch"] - gamma_hat) * min(DT / 0.35, 1.0)
            th_hat += (st["pitch"] - th_hat) * min(DT / TH_FILT_TAU, 1.0)
            g_new = np.deg2rad(max(gamma_hat, 0.0))
            s = smoothstep(t_phase / T_TRIM)
            front = (1 - s) * (np.pi / 2) + s * (g_new + np.pi / 2 + fd)
            rear = s * g_new
            v_ref = V_MORPH
            if t_phase >= T_TRIM:
                phase, t_phase = "climb", 0.0
                t_climb = t
                # FROZEN at the trim-end attitude (never re-read from the plant);
                # the fixed TH_LIFT offset gives the rear pair clearance (see above).
                th_ref = float(th_hat) - TH_LIFT
        if phase in ("climb", "hold"):
            if phase == "climb":
                gamma_hat += (st["pitch"] - gamma_hat) * min(DT / GAMMA_TAU_CLIMB, 1.0)
            gamma = np.deg2rad(max(gamma_hat, 0.0))
            front, rear = gamma + np.pi / 2 + fd, gamma
            v_ref = V_CLIMB
            if phase == "climb" and (st["x"] > X_GOAL or t_phase > 9.0):
                phase, t_phase = "hold", 0.0
                climb_i0 = len(rows)
            if phase == "hold":
                v_ref = 0.0
                if t_phase > 1.6:            # parked: stop the run
                    break

        # outer PI speed loop -> wheel torque (differential drive, all four wheels).
        # Without the integral the vehicle keeps creeping downhill in the hold phase
        # (P-only droop: ~0.12 m/s of steady-state error for the 0.74 N.m the slope needs).
        e_v = v_ref - st["vx"]
        tau_i = float(np.clip(tau_i + KI_TAU * e_v * DT, -TAU_I_MAX, TAU_I_MAX))
        tau = float(np.clip(KP_TAU * e_v + tau_i, -TAU_MAX, TAU_MAX))

        # ---- measured wheel loads (used by both climb controllers) ----------
        n_r = float(loads[list(REAR)].sum())
        n_f = float(loads[list(FRONT)].sum())
        nf_filt += (n_f - nf_filt) * min(DT / 0.12, 1.0)

        # ---------------- control allocation ---------------------------------
        u[:] = 0.0
        if phase == "morph":
            u[list(REAR)] = smoothstep((t_phase / T_MORPH - 0.5) / 0.5) * U_REAR_MORPH
        elif phase == "trim":
            u[list(REAR)] = U_REAR_MORPH
        elif phase in ("climb", "hold"):
            s = 1.0 if phase == "hold" else smoothstep(t_phase / T_RAMP_U)
            if not ATT_MODE:
                # ---------------- legacy climb: rear-load allocation loop ------
                e = st["pitch"] - gamma_hat                       # + = nose high
                if abs(e) < PITCH_DEADBAND:
                    e = 0.0
                else:
                    e -= np.sign(e) * PITCH_DEADBAND
                d_u = KP_PITCH * np.deg2rad(e) + KD_PITCH * np.deg2rad(st["pitch_rate"])
                d_u = float(np.clip(d_u, -0.15, 0.15))
                n_filt += (n_r - n_filt) * min(DT / 0.12, 1.0)
                d_u += KP_LOAD * (n_filt - N_REAR_REF)
                load_i = float(np.clip(load_i + KI_LOAD * (n_filt - N_REAR_REF) * DT,
                                       -LOAD_I_MAX, LOAD_I_MAX))
                d_u += load_i
                ur_ss = float(np.clip(ur + d_u, 0.05, 0.85))
                u[list(REAR)] = (1.0 - s) * U_REAR_MORPH + s * ur_ss
                ff_tgt = 0.006 * max(0.0, np.rad2deg(gamma_hat) - 33.0)
                ff_tgt = float(np.clip(ff_tgt, 0.0, 0.08))
                if n_r > 3.0:
                    ff_i += (ff_tgt - ff_i) * min(DT / 1.5, 1.0)
                else:
                    ff_i += (0.0 - ff_i) * min(DT / 0.3, 1.0)
                uf_ss = float(np.clip(uf + ff_i + KP_VF * (v_ref - st["vx"]), 0.02, 0.60))
                u[list(FRONT)] = s * uf_ss
            else:
                # ---------------- controlled entry: rear-pair thrust schedule --
                # 0.10 -> 0.40 while the rear pair still carries load, then
                # 0.40 -> 0.55 over T_ENTRY_B once the rear pair leaves the ramp.
                # The ramp replaces the old step (the step was the pitch shock).
                if phase == "climb":
                    if t_off is None:
                        # A) 0.10 -> U_R_ENTRY0 while the rear pair is still loaded,
                        #    then keep pushing slowly: while all four wheels touch,
                        #    the wheel geometry locks the pitch and the attitude loop
                        #    has no error to act on, so the schedule itself must cross
                        #    the rear-pair lift-off threshold.
                        ur_ff = (U_REAR_MORPH + (u_r_entry0 - U_REAR_MORPH)
                                 * smoothstep(t_phase / T_ENTRY_A))
                        if t_phase > T_ENTRY_A:
                            ur_ff += U_R_PUSH * (t_phase - T_ENTRY_A)
                        if n_r < N_REAR_OFF and t_phase > 0.15:
                            t_off, ur_off = t_phase, ur_ff
                    else:
                        # B) rear pair airborne: ramp towards U_R_ENTRY1 over 1 s, but
                        # never further than U_R_ENTRY_DELTA above the MEASURED lift-off
                        # thrust.  The pitch equilibrium at th_ref IS (by definition) the
                        # lift-off thrust, so thrust beyond it only buys a nose-down
                        # transient that the integrator then has to undo: a literal
                        # 0.55 (+0.07 over lift-off) cost a 3 deg dip at 25 deg.
                        ur_top = min(u_r_entry1, ur_off + U_R_ENTRY_DELTA)
                        ur_ff = (ur_off + (ur_top - ur_off)
                                 * smoothstep((t_phase - t_off) / T_ENTRY_B))
                # ---------------- pitch-attitude feedback on the rear pair -----
                # Reference frozen at the end of the trim.  + error = nose high;
                # more rear thrust gives a nose-DOWN moment (dM_y/duR = 8.86 N.m),
                # so the loop is negative feedback on the pitch.
                # NOTE the sign of the rate term: the state reports the rotation
                # about the body +y axis, and +y rotation is NOSE-DOWN, so
                # pitch_rate > 0 while the pitch is FALLING (measured).  The D term
                # therefore has to SUBTRACT it, otherwise it is positive feedback.
                e_att = st["pitch"] - th_ref
                att_i = float(np.clip(att_i + KI_ATT * np.deg2rad(e_att) * DT,
                                      -ATT_I_MAX, ATT_I_MAX))
                du_att = (KP_ATT * np.deg2rad(e_att)
                          - KD_ATT * np.deg2rad(st["pitch_rate"]) + att_i)
                du_att = float(np.clip(du_att, -DU_ATT_MAX, DU_ATT_MAX))
                u[list(REAR)] = float(np.clip(ur_ff + du_att, U_R_MIN, U_R_MAX))
                # ---------------- front pair: along-slope speed actuator ------
                # Hard cap from the FRONT-PAIR load: the front disc sits 0.115 m
                # above the CG, so front thrust also presses the nose down, which
                # overloads the front wheels and raises the hub torque again.
                dxs = 0.05
                sl = np.rad2deg(np.arctan((float(S.surface(st["x"] + dxs))
                                           - float(S.surface(st["x"] - dxs))) / (2.0 * dxs)))
                n_f_exp = ((S.Mtot * G - 2.0 * KT * float(np.mean(u[list(REAR)])))
                           / max(np.cos(np.deg2rad(sl)), 0.35))
                uf_cap = float(np.clip(UF_CAP0 - K_UF_LOAD * (nf_filt - n_f_exp),
                                       UF_MIN, UF_MAX))
                uf_cmd = float(np.clip(uf + KP_VF * (v_ref - st["vx"]), UF_MIN, uf_cap))
                u[list(FRONT)] = s * uf_cmd
            tw = KP_ROLL * st["roll"] + KD_ROLL * st["roll_rate"]
            tw = float(np.clip(tw, -0.06, 0.06))
            for i in LEFT:
                u[i] += tw
            for i in RIGHT:
                u[i] -= tw
            u[:] = np.clip(u, 0.0, 0.9)
            if len(snaps) < 6 and (not snaps or t - snaps[-1][0] > 1.3):
                snaps.append((t, S.snapshot()))

        # ---------------- logging --------------------------------------------
        a_f = st["axes"][list(FRONT)].mean(0)
        a_r = st["axes"][list(REAR)].mean(0)
        ang_fr = float(np.rad2deg(np.arccos(np.clip(a_f @ a_r, -1, 1))))
        # how close each rotor disc gets to the slope under it (ground-mode evidence)
        tilt_all = np.rad2deg(np.arccos(np.clip(st["axes"][:, 2], -1, 1)))
        clr_all = st["rot_pos"][:, 2] - np.array([float(S.surface(p[0])) for p in st["rot_pos"]])
        disc_all = clr_all - R_ROT * np.sin(np.deg2rad(tilt_all))
        rows.append(dict(
            qpos=S.D.qpos.copy(), qvel=S.D.qvel.copy(),
            t=t, phase=phase, x=st["x"], z=st["z"], surf=st["surf"],
            pitch=st["pitch"], roll=st["roll"], vx=st["vx"], vz=st["vz"],
            wheel_v=float(np.mean(st["wvel"])) * R_W, tau=tau, v_ref=v_ref,
            arm_d=st["arm"],
            arm_f=float(np.rad2deg(st["arm"][list(FRONT)].mean())),
            arm_r=float(np.rad2deg(st["arm"][list(REAR)].mean())),
            arm_diff=float(np.mean(np.rad2deg(st["arm"][list(FRONT)] - st["arm"][list(REAR)]))),
            u=u.copy(), u_r=float(u[list(REAR)].mean()), u_f=float(u[list(FRONT)].mean()),
            ang_fr=ang_fr,
            tilt_f=float(np.rad2deg(np.arccos(np.clip(a_f[2], -1, 1)))),
            tilt_r=float(np.rad2deg(np.arccos(np.clip(a_r[2], -1, 1)))),
            load=loads.copy(), n_load=int(np.sum(loads > 1.0)),
            clr_f=float(np.mean(clr_all[list(FRONT)])), clr_r=float(np.mean(clr_all[list(REAR)])),
            disc_f=float(np.min(disc_all[list(FRONT)])), disc_r=float(np.min(disc_all[list(REAR)])),
            gamma=gamma_hat, th_ref=-1.0 if th_ref is None else th_ref,
            du_att=du_att, ur_ff=ur_ff, n_r=n_r, n_f=n_f,
            t_off=-1.0 if t_off is None else float(t_off)))
        if verbose and len(rows) % 10 == 0:
            print("t=%6.2f %-8s x=%5.2f z=%5.2f pitch=%6.1f vx=%5.2f uR=%.2f uF=%.2f "
                  "armF=%6.1f d=%5.1f axis=%5.1f load=%s"
                  % (t, phase, st["x"], st["z"], st["pitch"], st["vx"],
                     u[list(REAR)].mean(), u[list(FRONT)].mean(),
                     np.rad2deg(st["arm"][0]), np.mean(np.rad2deg(st["arm"][list(FRONT)]
                                                               - st["arm"][list(REAR)])),
                     ang_fr, np.round(loads, 1)), flush=True)
        if (not np.isfinite(S.D.qpos).all()) or abs(st["pitch"]) > 75:
            print("!! diverged at t=%.2f pitch=%.1f x=%.2f" % (t, st["pitch"], st["x"]), flush=True)
            phase = "ABORT"
            break

        if len(rows) % 5 == 0:                     # 10 fps movie frames
            fr = S.snapshot()
            fr["u"] = u.copy()
            fr["phase"] = phase
            fr["pitch"] = st["pitch"]
            frames.append((t, fr))
        S.step(u, front, rear, tau, ge)
        t += DT
        t_phase += DT

    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    climb = d["phase"] == "climb"
    if climb.any():
        i0 = int(np.argmax(climb))
        i1 = i0 + int(np.sum(climb)) - 1
        dx = float(d["x"][i1] - d["x"][i0])
    else:
        i0 = i1 = 0
        dx = 0.0
    # steady-state window: last 1.5 s of the climb (thrust ramp finished)
    ss = climb & (d["t"] > (d["t"][climb][-1] - 1.5)) if climb.any() else climb
    msk = d["phase"] == "morph"
    summary = dict(
        slope_deg=slope_deg,
        t_climb=None if t_climb is None else round(t_climb, 2),
        climb_dx=round(dx, 3),
        x_final=round(float(d["x"][-1]), 3),
        z_final=round(float(d["z"][-1]), 3),
        pitch_mean=round(float(np.mean(d["pitch"][climb])), 2) if climb.any() else None,
        pitch_min=round(float(np.min(d["pitch"][climb])), 2) if climb.any() else None,
        pitch_max=round(float(np.max(d["pitch"][climb])), 2) if climb.any() else None,
        pitch_std=round(float(np.std(d["pitch"][climb])), 2) if climb.any() else None,
        pitch_dev_max=(round(float(np.max(np.abs(d["pitch"][climb] - d["th_ref"][climb]))), 2)
                       if climb.any() else None),
        th_ref=round(float(d["th_ref"][climb][0]), 2) if climb.any() else None,
        n_rear_mean=round(float(np.mean(d["n_r"][climb])), 2) if climb.any() else None,
        n_rear_max=round(float(np.max(d["n_r"][climb])), 2) if climb.any() else None,
        n_front_mean=round(float(np.mean(d["n_f"][climb])), 2) if climb.any() else None,
        u_rear_max=round(float(np.max(d["u_r"][climb])), 3) if climb.any() else None,
        du_att_max=round(float(np.max(np.abs(d["du_att"][climb]))), 3) if climb.any() else None,
        roll_max=round(float(np.max(np.abs(d["roll"]))), 2),
        axis_ang_mean=round(float(np.mean(d["ang_fr"][climb])), 2) if climb.any() else None,
        axis_ang_min=round(float(np.min(d["ang_fr"][climb])), 2) if climb.any() else None,
        axis_ang_max=round(float(np.max(d["ang_fr"][climb])), 2) if climb.any() else None,
        vx_mean=round(float(np.mean(d["vx"][climb])), 3) if climb.any() else None,
        vx_max=round(float(np.max(d["vx"][climb])), 3) if climb.any() else None,
        grounded_frac=round(float(np.mean(d["n_load"][climb] >= 3)), 3) if climb.any() else None,
        n_wheels_min=int(np.min(d["n_load"][climb])) if climb.any() else None,
        load_min=round(float(np.min(d["load"][climb])), 2) if climb.any() else None,
        tau_ss=round(float(np.mean(np.abs(d["tau"][ss]))), 3) if climb.any() else None,
        u_front_ss=round(float(np.mean(d["u_f"][ss])), 3) if climb.any() else None,
        u_rear_ss=round(float(np.mean(d["u_r"][ss])), 3) if climb.any() else None,
        vx_ss=round(float(np.mean(d["vx"][ss])), 3) if climb.any() else None,
        u_front=round(float(np.mean(d["u_f"][climb])), 3) if climb.any() else None,
        u_rear=round(float(np.mean(d["u_r"][climb])), 3) if climb.any() else None,
        load_front=round(float(np.mean(d["load"][climb][:, :2].sum(1))), 2) if climb.any() else None,
        load_rear=round(float(np.mean(d["load"][climb][:, 2:].sum(1))), 2) if climb.any() else None,
        morph_load_std=(round(float(np.std(d["load"][msk].sum(1))), 2) if msk.any() else None),
        tilt_front=round(float(np.mean(d["tilt_f"][climb])), 2) if climb.any() else None,
        tilt_rear=round(float(np.mean(d["tilt_r"][climb])), 2) if climb.any() else None,
        gamma_mean=round(float(np.mean(d["gamma"][climb])), 2) if climb.any() else None,
        front_drop=round(float(front_drop), 2),
        clr_front=round(float(np.mean(d["clr_f"][climb])), 3) if climb.any() else None,
        clr_rear=round(float(np.mean(d["clr_r"][climb])), 3) if climb.any() else None,
        disc_front_min=round(float(np.min(d["disc_f"][climb])), 3) if climb.any() else None,
        disc_rear_min=round(float(np.min(d["disc_r"][climb])), 3) if climb.any() else None,
        aborted=bool(np.any(d["phase"] == "ABORT")))
    np.savez(os.path.join(OUT, "demo_split.npz"), **d,
             summary=np.array([(k, -1.0 if v is None else float(v)) for k, v in summary.items()
                               if isinstance(v, (int, float))]))
    return d, summary, snaps, frames


# =========================================================================== plot
def _draw_robot(ax, s, tag=None, u=None):
    """Side-view (x-z) sketch of the robot from the actual body positions."""
    Rm = s["R"]
    us = np.linspace(-0.10, 0.10, 2)
    bx = s["x"] + us * Rm[0, 0] + 0.0
    bz = s["z"] + us * Rm[2, 0] + 0.0
    ax.fill(np.r_[bx, bx[::-1]], np.r_[bz - 0.012, bz[::-1] + 0.012], color="0.15", zorder=6)
    for k in range(4):
        ax.plot([s["arm"][k][0], s["whl"][k][0]], [s["arm"][k][2], s["whl"][k][2]],
                color="0.35", lw=2.2, zorder=5, solid_capstyle="round")
        ax.add_patch(Circle((s["whl"][k][0], s["whl"][k][2]), B.R_WHEEL, fill=False,
                            lw=1.4, color="0.05", zorder=5))
        ax.plot([s["rot"][k][0]], [s["rot"][k][2]], "o", ms=3.5, color="tab:red", zorder=6)
        L = 0.13 if u is None else 0.02 + 0.30 * float(u[k])
        ax.annotate("", xy=(s["rot"][k][0] + L * s["axes"][k][0],
                            s["rot"][k][2] + L * s["axes"][k][2]),
                    xytext=(s["rot"][k][0], s["rot"][k][2]),
                    arrowprops=dict(arrowstyle="-|>", color="tab:red", lw=1.4), zorder=7)
    if tag:
        ax.annotate(tag, (s["x"], s["z"] + 0.30), ha="center", fontsize=6.5, color="0.25")


def plot(d, summary, snaps, path):
    fig = plt.figure(figsize=(14.6, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.38, wspace=0.42)
    t = d["t"]
    climb = d["phase"] == "climb"

    # ---- side view --------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    xs = np.linspace(-1.0, 5.4, 500)
    ax.fill_between(xs, -0.4, B.ramp_surface(xs, summary["slope_deg"]), color="0.86", zorder=1)
    ax.plot(xs, B.ramp_surface(xs, summary["slope_deg"]), "k-", lw=1.5, label="ground")
    ax.plot(d["x"], d["z"], "-", color="0.6", lw=1.0, zorder=2)
    sc = ax.scatter(d["x"], d["z"], c=d["pitch"], s=9, cmap="viridis", zorder=3)
    for (tt, s) in snaps:
        _draw_robot(ax, s, tag="t=%.1f s" % tt)
    plt.colorbar(sc, ax=ax, label="pitch [deg]", pad=0.01)
    ax.set_xlim(-1.0, 5.6); ax.set_ylim(-0.4, 2.35)
    ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title("split-mode slope climb: side view (%.0f deg ramp), body pitch as colour"
                 % summary["slope_deg"])
    ax.legend(loc="upper left", fontsize=8)

    def shade(ax):
        if climb.any():
            ax.axvspan(t[climb][0], t[climb][-1], color="tab:green", alpha=0.07, lw=0)

    # ---- arm angles -------------------------------------------------------
    a = fig.add_subplot(gs[1, 0]); shade(a)
    a.plot(t, d["arm_f"], label="front arm")
    a.plot(t, d["arm_r"], label="rear arm")
    a.plot(t, d["arm_diff"], "--", label="front - rear")
    a.axhspan(80, 100, color="r", alpha=0.08)
    a.axhline(90, color="r", ls=":", lw=1)
    a.set_xlabel("t [s]"); a.set_ylabel("arm angle [deg]")
    a.legend(fontsize=7, loc="center right"); a.grid(alpha=0.25)
    a.set_title("arm angles (shaded: 90 +- 10 deg)")

    # ---- thrust + axis angle ---------------------------------------------
    a = fig.add_subplot(gs[1, 1]); shade(a)
    for i, n in enumerate(NAMES):
        a.plot(t, d["u"][:, i], lw=1.1, label=n)
    morph = (d["phase"] == "morph") | (d["phase"] == "trim") | (d["phase"] == "climb")
    a.plot(np.where(morph, t, np.nan), d["ang_fr"], "k--", lw=1.2,
           label="front/rear axis angle [deg]")
    a2 = a.twinx()
    a2.plot(t, d["tilt_f"], color="tab:purple", lw=0.9, ls=":", label="front tilt")
    a2.plot(t, d["tilt_r"], color="tab:green", lw=0.9, ls=":", label="rear tilt")
    a2.set_ylabel("tilt from vertical [deg]", labelpad=8); a2.set_ylim(-5, 125)
    a.set_ylim(-0.05, 0.55); a.set_xlabel("t [s]")
    a.set_ylabel("normalized thrust")
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=6.5, ncol=2, loc="upper left")
    a.grid(alpha=0.25); a.set_title("thrust commands / thrust-axis angles")

    # ---- wheel loads + speed ---------------------------------------------
    a = fig.add_subplot(gs[1, 2]); shade(a)
    k = np.ones(5) / 5.0
    for key, lab, col in ((0, "front pair", "C0"), (2, "rear pair", "C1")):
        y = d["load"][:, key:key + 2].sum(1)
        a.plot(t, y, ".", ms=2.0, color=col, alpha=0.45)
        a.plot(t, np.convolve(y, k, mode="same"), "-", lw=1.4, color=col, label=lab)
    a.axhline(0, color="k", lw=0.6)
    a.set_ylim(-4, 70)
    a.set_xlabel("t [s]"); a.set_ylabel("wheel normal force [N]")
    a.legend(fontsize=7, loc="upper left"); a.grid(alpha=0.25)
    a.set_title("wheel loads, %.0f%% of the climb with all 4 down"
                % (100.0 * (summary.get("grounded_frac") or 0.0)))
    a3 = a.twinx()
    a3.plot(t, d["vx"], color="k", lw=1.0, label="vx")
    a3.set_ylabel("vx [m/s]", labelpad=8); a3.set_ylim(-0.15, 1.0)
    fig.savefig(path, dpi=140)
    print("wrote", path)


def make_gif(frames, summary, path, fps=10):
    """Side-view animation (no GL needed - the scene is drawn with matplotlib)."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    xs = np.linspace(-1.2, 6.4, 500)
    surf = B.ramp_surface(xs, summary["slope_deg"])

    def draw(i):
        ax.clear()
        ax.fill_between(xs, -0.4, surf, color="0.87", zorder=1)
        ax.plot(xs, surf, "k-", lw=1.3, zorder=2)
        t, s = frames[i]
        _draw_robot(ax, s, u=s["u"])
        ax.plot([s["x"]], [s["z"]], "o", ms=2, color="0.4", zorder=4)
        af = s["axes"][list(FRONT)].mean(0)
        ar = s["axes"][list(REAR)].mean(0)
        ang = np.rad2deg(np.arccos(np.clip(af @ ar, -1, 1)))
        clr_f = float(np.mean([s["rot"][k][2] - B.ramp_surface(s["rot"][k][0], summary["slope_deg"])
                               for k in FRONT]))
        if s["phase"] in ("trim", "climb", "hold"):
            ax.text(0.015, 0.98,
                    "front pair: GROUND mode\n  thrust along slope, disc %.0f cm above\n"
                    "rear pair: AIR mode\n  thrust vertical (towards sky)\n"
                    "front/rear thrust-axis angle %.1f deg"
                    % (100.0 * (clr_f - R_ROT), ang),
                    transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                    bbox=dict(fc="white", ec="0.65", alpha=0.85, pad=3.0))
        ax.set_xlim(s["x"] - 1.7, s["x"] + 1.7)          # camera follows the robot
        ax.set_ylim(s["z"] - 1.0, s["z"] + 1.0)
        ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]"); ax.grid(alpha=0.2)
        ax.set_title("split-mode slope climb  t=%4.1f s  phase=%-8s pitch=%4.1f deg "
                     "u_front=%.2f u_rear=%.2f"
                     % (t, s["phase"], s["pitch"], s["u"][list(FRONT)].mean(),
                        s["u"][list(REAR)].mean()), fontsize=9)
        return []

    ani = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps, blit=False)
    ani.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slope", type=float, default=25.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--t-end", type=float, default=24.0)
    ap.add_argument("--no-ge", action="store_true")
    ap.add_argument("--ur", type=float, default=None, help="rear thrust per rotor")
    ap.add_argument("--uf", type=float, default=None, help="front thrust per rotor")
    ap.add_argument("--gif", action="store_true", help="also write out/demo_split.gif")
    ap.add_argument("--front-drop", type=float, default=0.0,
                    help="extra front-arm rotation [deg]: pushes the front disc closer to the "
                         "slope and tilts the front thrust into it (axis angle grows past 90)")
    args = ap.parse_args()
    d, summary, snaps, frames = run(args.slope, args.verbose, args.t_end, ge=not args.no_ge,
                                    ur=args.ur, uf=args.uf, front_drop=args.front_drop)
    print("split climb summary:", summary)
    if not args.no_plot:
        plot(d, summary, snaps, os.path.join(OUT, "demo_split.png"))
    if args.gif:
        make_gif(frames, summary, os.path.join(OUT, "demo_split.gif"))


if __name__ == "__main__":
    main()
