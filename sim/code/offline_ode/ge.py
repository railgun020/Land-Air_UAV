"""Ground-effect thrust model for ATMO.

Digitised/idealised from the paper (Fig. 3c, load-cell test):
  * phi = 40/50/60 deg -> thrust gain as the robot approaches the ground,
    maximum ~ +20% at phi = 50 deg,
  * phi = 70 deg -> aerodynamic suction, thrust can drop to ~85%,
  * effect decays within a few rotor diameters (~0.3-0.4 m).
We model  T_eff / T_inf = 1 + A(phi) * exp(-h / L_GE),  h = wheel clearance.
(A, L_GE) are approximations of the published measurement, not the raw data.
"""
import numpy as np

PHI_DEG = np.array([0.0, 30.0, 40.0, 50.0, 60.0, 70.0, 85.0])
A_PHI   = np.array([0.00, 0.02, 0.12, 0.20, 0.10, -0.15, -0.15])
L_GE    = 0.15  # decay length [m]

def gain(phi, h):
    """Thrust ratio T_eff/T_inf at tilt phi [rad] and wheel clearance h [m]."""
    A = np.interp(np.rad2deg(phi), PHI_DEG, A_PHI)
    return 1.0 + A * np.exp(-max(h, -0.05) / L_GE)
