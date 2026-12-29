"""SX (symbolic) edition of the official ATMO dynamics - used for codegen OCPs."""
import os
import types
import casadi as ca
import atmo_model as A

SRC = os.path.join(A.REPO, "atmo", "mpc", "dynamics.py")
_code = open(SRC).read().replace("from acados_template import AcadosModel", "AcadosModel = object")
_m = types.ModuleType("atmo_dyn_sx")
exec(compile(_code, SRC, "exec"), _m.__dict__)
MS, BS, GS, SS, FS = _m.M_func(), _m.b_func(), _m.g_func(), _m.S_func(), _m.F_func()

L_PIV = A.params_["l_pivot_wheel"]
H_BOT = A.params_["h_bot_pivot"]
PHI_G = A.params_["varphi_g"]
ZG = abs(A.params_["z_ground_base"])


def f_sx(X, U, phi):
    """xdot = f(x,u,phi) with SX symbols (same equations as the paper)."""
    M = MS(X, phi)
    rhs = SS(X, phi).T @ U - BS(X, phi) - GS(X, phi)
    chi = FS(X[5], X[4], X[3]) @ X[9:12]
    return ca.vertcat(X[6:9], chi, ca.inv(M) @ rhs)


def pivot_drop_sx(phi):
    return ca.if_else(phi >= PHI_G, L_PIV * ca.sin(phi) - H_BOT, 0.0)


def wheel_height_sx(z, phi):
    return ca.fabs(z) - (ZG + pivot_drop_sx(phi))


def ge_sx(phi, h):
    """Smooth approximation of the measured ground effect (paper Fig. 3c)."""
    phi_deg = phi * 180.0 / ca.pi
    A_phi = (0.20 * ca.exp(-((phi_deg - 50.0) / 16.0) ** 2)
             - 0.22 * ca.exp(-((phi_deg - 70.0) / 8.0) ** 2))
    return 1.0 + A_phi * ca.exp(-ca.fmax(h, 0.0) / 0.15)
