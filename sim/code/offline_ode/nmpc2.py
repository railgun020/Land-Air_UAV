"""NMPC built directly in SX (the repo's native form) + expand -> C codegen."""
import os, types, time
import numpy as np
import casadi as ca
import scipy.linalg
import atmo_model as A

P = A.params_
N_H, TF = P["N_horizon"], P["T_horizon"]
W1 = scipy.linalg.block_diag(P["Q_mat"], P["R_mat"])
W2 = scipy.linalg.block_diag(P["Q_mat_near_ground"], P["R_mat_near_ground"])
W1, W2 = ca.DM(W1), ca.DM(W2)
Q1T, Q2T = ca.DM(P["Q_mat_terminal"]), ca.DM(P["Q_mat_terminal_near_ground"])

# ---- SX version of the official dynamics (unpatched source)
_SRC = os.path.join(A.REPO, "atmo", "mpc", "dynamics.py")
_src = open(_SRC).read().replace("from acados_template import AcadosModel", "AcadosModel = object")
_d = types.ModuleType("dyn_sx"); exec(compile(_src, _SRC, "exec"), _d.__dict__)
_MS, _BS, _GS, _SS, _FS = _d.M_func(), _d.b_func(), _d.g_func(), _d.S_func(), _d.F_func()

def f_sx(X, U, phi):
    M = _MS(X, phi)
    rhs = _SS(X, phi).T @ U - _BS(X, phi) - _GS(X, phi)
    chi = _FS(X[5], X[4], X[3]) @ X[9:12]
    return ca.vertcat(X[6:9], chi, ca.inv(M) @ rhs)

class NMPC:
    def __init__(self, N=N_H, tf=TF, max_iter=80):
        self.N, self.dt = N, tf / N
        nw = 12 * (N + 1) + 4 * N
        w = ca.SX.sym("w", nw)
        p = ca.SX.sym("p", 30)
        x0, xr, ur, alpha, phi = p[:12], p[12:24], p[24:28], p[28], p[29]
        Xk = [w[12 * k:12 * (k + 1)] for k in range(N + 1)]
        Uk = [w[12 * (N + 1) + 4 * k: 12 * (N + 1) + 4 * (k + 1)] for k in range(N)]
        dt = self.dt
        g = [Xk[0] - x0]
        J = 0
        for k in range(N):
            x, u = Xk[k], Uk[k]
            k1 = f_sx(x, u, phi); k2 = f_sx(x + dt / 2 * k1, u, phi)
            k3 = f_sx(x + dt / 2 * k2, u, phi); k4 = f_sx(x + dt * k3, u, phi)
            g.append(Xk[k + 1] - (x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)))
            e = ca.vertcat(x - xr, u - ur)
            J += alpha * ca.mtimes([e.T, W1, e]) + (1 - alpha) * ca.mtimes([e.T, W2, e])
        eN = Xk[N] - xr
        J += alpha * ca.mtimes([eN.T, Q1T, eN]) + (1 - alpha) * ca.mtimes([eN.T, Q2T, eN])
        self.nw, self.nx, self.nu = nw, 12 * (N + 1), 4 * N
        self.nlp = {"x": w, "f": J, "g": ca.vertcat(*g), "p": p}
        opts = {"expand": True, "print_time": False,
                "ipopt.print_level": 0, "ipopt.max_iter": max_iter, "ipopt.tol": 1e-3,
                "ipopt.acceptable_tol": 5e-3, "ipopt.acceptable_iter": 8,
                "ipopt.hessian_approximation": "limited-memory",
                "ipopt.warm_start_init_point": "yes", "ipopt.mu_strategy": "adaptive"}
        self.solver = ca.nlpsol("mpc", "ipopt", self.nlp, opts)
        self.lbx = np.full(nw, -np.inf); self.ubx = np.full(nw, np.inf)
        self.lbx[self.nx:] = 0.0; self.ubx[self.nx:] = 1.0
        self.last = None

    def solve(self, x, phi, x_ref, u_ref, alpha):
        t0 = time.perf_counter()
        p = np.concatenate([np.ravel(x), np.ravel(x_ref), np.ravel(u_ref), [alpha, phi]])
        if self.last is None:
            w0 = np.zeros(self.nw)
            for k in range(self.N + 1):
                w0[12 * k:12 * (k + 1)] = np.ravel(x)
            w0[self.nx:] = float(np.mean(u_ref))
            kw = {}
        else:
            w0 = self.last["w"]
            kw = {"lam_x0": self.last["lam_x"], "lam_g0": self.last["lam_g"]}
        sol = self.solver(x0=w0, p=p, lbx=self.lbx, ubx=self.ubx, lbg=0, ubg=0, **kw)
        st = self.solver.stats()["return_status"]
        self.last = {"w": np.array(sol["x"]).ravel(), "lam_x": np.array(sol["lam_x"]).ravel(),
                     "lam_g": np.array(sol["lam_g"]).ravel()}
        u0 = np.clip(self.last["w"][self.nx:self.nx + 4], 0, 1)
        return u0, time.perf_counter() - t0, 0 if st == "Solve_Succeeded" else 1

def bench(N=10):
    P_ = A.params_; uh = P_["m"] * P_["g"] / (4 * P_["kT"])
    x = np.zeros(12); x[2] = -3.0
    t0 = time.perf_counter(); m = NMPC(N=N); print("build %.2fs  nw=%d" % (time.perf_counter() - t0, m.nw))
    for i in range(3):
        u, ct, st = m.solve(x, 0.0, x, np.full(4, uh), 1.0)
        print("solve%d %.3fs st=%d u=%s" % (i, ct, st, np.round(u, 3)))

if __name__ == "__main__":
    bench()
