"""ATMO model loader: reuse the authors' official equations of motion.

Source: https://github.com/mandralis/ATMO  (atmo_ws/src/atmo/atmo/mpc/dynamics.py)
The official module builds its matrices with CasADi SX symbols.  We re-exec the same
source with a tiny SX stand-in that builds MX matrices instead, so that the identical
expressions can be used both numerically (plant) and inside the NLP (MPC).
"""
import os, sys, types
import numpy as np
import casadi as ca

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "ATMO", "atmo_ws", "src", "atmo")   # holds the python package
os.environ.setdefault("ATMO", os.path.join(ROOT, "ATMO"))
for _p in (os.path.join(HERE, "_stubs"), REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import atmo          # noqa: F401
import atmo.mpc      # noqa: F401

# ---------------------------------------------------------------- parameters
# The published parameters.py assigns T_max = 4*kT *before* kT is defined,
# so a plain import fails.  We drop just that line and add T_max afterwards.
_PSRC = os.path.join(REPO, "atmo", "mpc", "parameters.py")
_src = open(_PSRC).read()
_src = "\n".join(l for l in _src.splitlines()
                 if not l.strip().startswith("params_['T_max']"))
_pmod = types.ModuleType("atmo.mpc.parameters")
_pmod.__file__ = _PSRC
exec(compile(_src, _PSRC, "exec"), _pmod.__dict__)
_pmod.params_["T_max"] = 4.0 * _pmod.params_["kT"]
sys.modules["atmo.mpc.parameters"] = _pmod
params_ = _pmod.params_

# ---------------------------------------------------------------- patched dynamics
def _mk(arr):
    """numpy object array of CasADi MX -> MX matrix."""
    a = np.asarray(arr, dtype=object)
    if a.ndim == 1:
        return ca.vertcat(*[ca.MX(e) for e in a])
    return ca.vertcat(*[ca.horzcat(*[ca.MX(e) for e in row]) for row in a])

class _SXFactory:
    @staticmethod
    def sym(name, n):
        return ca.MX.sym(name, n)
    def __call__(self, arr):
        return _mk(arr)

_SRC = os.path.join(REPO, "atmo", "mpc", "dynamics.py")
_code = open(_SRC).read()
_code = _code.replace("from casadi import SX, vertcat, sin, cos, inv, Function, MX",
                      "from casadi import vertcat, sin, cos, inv, Function, MX")
_code = _code.replace("from acados_template import AcadosModel", "AcadosModel = object")
_dyn = types.ModuleType("atmo_dynamics_mx")
_dyn.__dict__["SX"] = _SXFactory()
exec(compile(_code, _SRC, "exec"), _dyn.__dict__)

M_func, b_func, g_func, S_func, F_func = (
    _dyn.M_func, _dyn.b_func, _dyn.g_func, _dyn.S_func, _dyn.F_func)

_P = params_
m, g, kT = _P["m"], _P["g"], _P["kT"]

def build_f():
    """xdot = f(x, u, phi): 12 states, 4 normalized thrusts, tilt angle as parameter."""
    X = ca.MX.sym("X", 12)
    U = ca.MX.sym("U", 4)
    phi = ca.MX.sym("phi")
    M = M_func()(X, phi)
    rhs = S_func()(X, phi).T @ U - b_func()(X, phi) - g_func()(X, phi)
    du = ca.solve(M, rhs)                      # kept as a linear-solve node
    chi = F_func()(X[5], X[4], X[3]) @ X[9:12] # euler rates <- body rates
    f = ca.vertcat(X[6:9], chi, du)
    return ca.Function("f_atmo", [X, U, phi], [f])

F_DYN = build_f()

def f_np(x, u, phi):
    return np.array(F_DYN(x, u, phi)).ravel()

# ---------------------------------------------------------------- geometry helpers
_L     = _P["l_pivot_wheel"]
_HB    = _P["h_bot_pivot"]
_PHI_G = _P["varphi_g"]
_ZG    = _P["z_ground_base"]        # z (NED) of the body when resting in drone config
_ZSTAR = _P["z_star"]               # |z| where the near-ground region starts (~0.40 m)

def pivot_drop(phi):
    """Vertical drop of the wheel contact point below the body reference, from tilt."""
    return _L * np.sin(phi) - _HB if phi >= _PHI_G else 0.0

def wheel_height(z, phi):
    """Positive = wheel clearance above ground [m] (NED: z negative up)."""
    return abs(z) - (abs(_ZG) + pivot_drop(phi))
