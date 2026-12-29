"""ATMO plant: paper equations of motion + ground effect + wheel-ground contact."""
import numpy as np
import ge
from atmo_model import f_np, params_, wheel_height, pivot_drop

P = params_
M_ = P["m"]
VMAX_TILT = P["v_max_absolute"]        # tilt joint rate limit [rad/s]
MAX_TILT  = P["max_tilt_on_land"]      # 85 deg
K_GROUND, C_GROUND = 6000.0, 160.0     # contact spring-damper [N/m, Ns/m]
ZG = abs(P["z_ground_base"])

class Plant:
    def __init__(self, x0=None, phi0=0.0, ge_on=True):
        self.x = np.zeros(12) if x0 is None else np.array(x0, float)
        self.phi = float(phi0)
        self.ge_on = ge_on
        self.ge_now = 1.0
        self.u_eff = np.zeros(4)
        self.grounded = False
        self.mode = "flight"
        self.contact_N = 0.0

    # ------------------------------------------------------------------ geometry
    def h(self):
        """Wheel clearance above ground [m], positive when airborne."""
        return wheel_height(self.x[2], self.phi)

    def ground_ratio(self):
        """Thrust ratio from the ground effect (1.0 = free air)."""
        return 1.0 if not self.ge_on else float(ge.gain(self.phi, self.h()))

    # ------------------------------------------------------------------ dynamics
    def contact_force(self, x):
        h = wheel_height(x[2], self.phi)
        if h >= 0.0:
            return 0.0
        pen = -h
        hdot = -x[8]                       # clearance rate, positive when approaching
        return max(K_GROUND * pen + C_GROUND * max(hdot, 0.0), 0.0)

    def deriv(self, x, u):
        f = f_np(x, u, self.phi)
        N = self.contact_force(x)
        if N > 0.0:
            f[8] -= N / M_                                  # NED: normal force points up (-z)
            for i in (6, 7):                                # tyre friction
                f[i] -= (0.9 * N / M_) * np.tanh(x[i] / 0.05)
        return f

    def step(self, u, tilt_vel, dt=0.005):
        self.phi = float(np.clip(self.phi + tilt_vel * VMAX_TILT * dt, 0.0, MAX_TILT))
        self.ge_now = self.ground_ratio()
        self.u_eff = np.clip(np.asarray(u, float) * self.ge_now, 0.0, 1.3)
        x = self.x
        k1 = self.deriv(x, self.u_eff)
        k2 = self.deriv(x + 0.5 * dt * k1, self.u_eff)
        k3 = self.deriv(x + 0.5 * dt * k2, self.u_eff)
        k4 = self.deriv(x + dt * k3, self.u_eff)
        self.x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        z_contact = -(ZG + pivot_drop(self.phi))
        z_stop = z_contact + 0.06                            # emergency stop (6 cm sink)
        if self.x[2] > z_stop:
            self.x[2] = z_stop
            self.x[8] = min(self.x[8], 0.0)
        self.contact_N = self.contact_force(self.x)
        self.grounded = self.h() <= 0.01

    def drive_step(self, dt, v_cmd=0.8, w_cmd=0.0):
        """Ground / driving mode: unicycle model, thrusters off."""
        psi = self.x[3]
        self.x[0] += v_cmd * np.cos(psi) * dt
        self.x[1] += v_cmd * np.sin(psi) * dt
        self.x[3] += w_cmd * dt
        self.x[2] = -(ZG + pivot_drop(self.phi))
        self.x[6:9] = [v_cmd * np.cos(psi), v_cmd * np.sin(psi), 0.0]
        self.x[9:12] = 0.0
        self.x[4:6] = 0.0
        self.u_eff = np.zeros(4)
        self.grounded = True
