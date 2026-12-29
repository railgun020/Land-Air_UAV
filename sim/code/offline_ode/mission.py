"""Reference / state machine, mirroring atmo/mpc/MPCBase.py of the official repo."""
import numpy as np
from atmo_model import params_, wheel_height

P = params_
TS = 0.05                             # control period used in this offline sim
ZSTAR, ZG = P["z_star"], P["z_ground_base"]

def z_schedule(z, zstar=ZSTAR, zg=ZG):
    z, zstar, zg = abs(z), abs(zstar), abs(zg)
    if z >= zstar:  return 1.0
    if zg <= z <= zstar: return (z - zg) / (zstar - zg)
    return 0.0

class Mission:
    """Scripted 'pilot': velocity commands reproducing the dynamic wheel landing."""
    def __init__(self, t_climb=2.0, t_hover=3.0, v_down=0.45, v_fwd=0.4, v_down_low=0.45):
        self.t_climb, self.t_hover = t_climb, t_hover
        self.v_down, self.v_fwd, self.v_down_low = v_down, v_fwd, v_down_low
        self.takeoff = False
        self.near_ground = False
        self.in_transition = False
        self.mission_done = False
        self.grounded = False
        self.u_ref_star = None
        self.u_prev = np.zeros(4)
        self.hist = []

    def command(self, t, z):
        """(vx, vy, vz) in the paper's NED convention (vz>0 = descend)."""
        if t < self.t_climb:          return 0.0, 0.0, -0.5      # climb
        if t < self.t_climb + self.t_hover: return 0.0, 0.0, 0.0 # hover
        if abs(z) < abs(P["tilt_height"]):                     # morphing region: slow descent
            return self.v_fwd, 0.0, self.v_down_low
        return self.v_fwd, 0.0, self.v_down                     # approach + descend

    def update(self, x, phi, t, u_prev):
        self.u_prev = np.asarray(u_prev, float)
        h = wheel_height(x[2], phi)
        if abs(x[2]) > abs(P["takeoff_height"]):
            self.takeoff = True
        self.near_ground = abs(h) <= abs(ZSTAR)
        self.grounded = abs(h) < abs(P["land_tolerance"])
        if self.takeoff and self.grounded:
            self.mission_done = True
        if self.near_ground and self.takeoff and not self.in_transition:
            self.in_transition = True
            self.u_ref_star = float(np.mean(self.u_prev)) * np.ones(4)

        vx, vy, vz = self.command(t, x[2])
        x_ref = np.zeros(12)
        x_ref[0] = x[0] + vx * TS
        x_ref[1] = x[1] + vy * TS
        x_ref[2] = x[2] + vz * TS
        x_ref[6], x_ref[7], x_ref[8] = vx, vy, vz

        # ---- tilt velocity reference (paper, Eq. "phi_ref(z,c,lambda)")
        if not self.mission_done:
            if self.takeoff and abs(x[2]) < abs(P["tilt_height"]):
                tilt_vel = 1.0
            else:
                tilt_vel = -1.0 if (not self.near_ground or
                                    (self.grounded and abs(vz / P["max_dz"]) <= P["d2f_throttle_thresh"])) else 0.0
        else:
            tilt_vel = 1.0
        # ---- safety limiting (limit_tilt_vel)
        if not self.mission_done:
            if (not self.near_ground) and phi >= P["max_tilt_in_flight"] and tilt_vel > 0:
                tilt_vel = 0.0
        else:
            if phi >= P["max_tilt_on_land"] and tilt_vel > 0:
                tilt_vel = 0.0

        # ---- cost blending weight
        f_z = z_schedule(x[2]) if self.takeoff else 1.0
        alpha = f_z * np.cos(phi) if self.takeoff else np.cos(phi)
        if self.mission_done:
            alpha = 0.0

        # ---- reference thrust: ramp towards zero near the ground
        u_ref = np.full(4, P["m"] * P["g"] / (4 * P["kT"]))
        if self.in_transition:
            self.u_ref_star = np.clip(self.u_ref_star - TS * P["u_ramp_down_rate"], 0.0, 1.0)
            u_ref = self.u_ref_star * np.ones(4)
            x_ref[8] = 0.5
        drive = (vx / P["max_dx"], vy / P["max_dy"]) if self.near_ground else (0.0, 0.0)
        return dict(x_ref=x_ref, u_ref=u_ref, tilt_vel=tilt_vel, alpha=alpha,
                    drive=drive, h=h, near_ground=self.near_ground,
                    grounded=self.grounded, in_transition=self.in_transition,
                    mission_done=self.mission_done, takeoff=self.takeoff)
