"""Truth-free onboard sensor bridge for R38 (reuses R35 OnboardSensorSuite & DRConfig).

Strictly enforces the physics/avionics boundary:
  - `ClimbSensorBridge` runs INSIDE the physics side, reading MuJoCo state solely to
    synthesize noisy, biased, mounting-misaligned, quantized, delayed, packet-sampled
    `AvionicsSensorFrame` packets.
  - Controllers, estimators, and RL policies receive ONLY `AvionicsSensorFrame` and
    are statically & dynamically checked by `assert_no_truth_leak()`.
  - ZERO exposure of `qpos`, `qvel`, `xmat`, `wall_load`, `wheel_loads`, `floor_contact`,
    `ground_contact`, `nonwheel_contact`, `ncon`, or true thrust.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from atmo_r11.hw2.physics import SIDE, SPIN
from atmo_r35.avionics.sensors import (
    AvionicsSensorFrame,
    FORBIDDEN_TRUTH_KEYS,
    OnboardSensorSuite,
    assert_no_truth_leak,
)
from atmo_r35.dr.config import DRConfig, sample_dr_params
from atmo_r35.plant import ClimbPlant, DT_SUB

G_WORLD = np.array([0.0, 0.0, -9.81], dtype=float)


def make_r38_dr(
    level: str = "nominal",
    seed: int = 38000,
    *,
    theta_deg: float = 30.0,
    soc_override: float | None = None,
    mass_scale_override: float | None = None,
    friction_scale_override: float | None = None,
    thrust_scale_override: float | None = None,
    stm32_hz: int = 300,
    jetson_hz: int = 50,
) -> DRConfig:
    """Create a reproducible DRConfig for R38 broadside climb."""
    scene_tag = f"wall_b{int(round(theta_deg * 10)):03d}"
    base = sample_dr_params(level, seed=int(seed), scene=scene_tag, jetson_hz=jetson_hz, stm32_hz=stm32_hz)
    kwargs: dict[str, Any] = {}
    if soc_override is not None:
        kwargs["flight_soc"] = float(soc_override)
    if mass_scale_override is not None:
        kwargs["mass_scale"] = float(mass_scale_override)
    if friction_scale_override is not None:
        kwargs["mu_scale"] = float(friction_scale_override)
    if thrust_scale_override is not None:
        kwargs["thrust_scale"] = float(thrust_scale_override)
    if not kwargs:
        return base
    # Reconstruct immutable DRConfig with explicit overrides
    from dataclasses import replace
    return replace(base, **kwargs)


def dr_to_plant_params(dr: DRConfig) -> dict[str, Any]:
    """Translate DRConfig dynamics parameters to ClimbPlant params dict."""
    return {
        "mass_scale": float(dr.mass_scale),
        "inertia_scale": float(dr.inertia_scale),
        "thrust_scale": float(dr.thrust_scale),
        "friction_scale": float(dr.mu_scale),
        "flight_soc": float(dr.flight_soc),
        "ground_soc": float(dr.ground_soc),
        "flight_r_ohm": float(dr.flight_r_ohm),
        "ground_r_ohm": float(dr.ground_r_ohm),
    }


def apply_extra_dr_to_plant(plant: ClimbPlant, dr: DRConfig) -> None:
    """Apply subtle CoM offset & contact compliance DR when non-nominal.

    Note: mass_scale, inertia_scale, thrust_scale, friction_scale, and battery SOC/R
    are already applied via `dr_to_plant_params(dr)` in `ClimbPlant(...)`.
    """
    if dr.level == "nominal":
        return
    m = plant.model
    # Apply subtle CoM offset (clamped safely for R9 broadside stability margin)
    com_off = np.clip(np.asarray(dr.com_offset_m, dtype=float), -0.008, 0.008)
    if np.any(np.abs(com_off) > 1e-12):
        import mujoco as mj
        m.body_ipos[plant.base] = m.body_ipos[plant.base] + com_off
        mj.mj_resetData(m, plant.data)
        mj.mj_setConst(m, plant.data)
        plant.reset()


@dataclass
class SensorTickStats:
    n_frames: int = 0
    n_odom_updates: int = 0
    dropped_wheel_pulses: int = 0


class ClimbSensorBridge:
    """Bridges 1200 Hz ClimbPlant physics substeps -> 300 Hz / 50 Hz truth-free AvionicsSensorFrame."""

    def __init__(self, dr: DRConfig, seed_offset: int = 8001):
        self.dr = dr
        self.suite = OnboardSensorSuite(dr, seed_offset=seed_offset)
        self._sf_acc = np.zeros(3, dtype=float)
        self._sf_cnt = 0
        self._prev_vel_w: np.ndarray | None = None
        self.stats = SensorTickStats()

    def reset(self, plant: ClimbPlant) -> AvionicsSensorFrame:
        self.suite.reset(init_pos_world=plant.pos0.copy())
        self._sf_acc.fill(0.0)
        self._sf_cnt = 0
        self._prev_vel_w = plant.data.qvel[:3].copy()
        self.stats = SensorTickStats()
        # Initial resting specific force is -g_world (upward 9.81 m/s^2)
        return self._sample_now(plant, specific_force_w=-plant.model.opt.gravity.copy())

    def accumulate_substep(self, plant: ClimbPlant) -> None:
        """Called once per 1200 Hz MuJoCo substep (strictly inside physics side)."""
        vel_now = plant.data.qvel[:3]
        if self._prev_vel_w is None:
            a_w = np.zeros(3, dtype=float)
        else:
            a_w = (vel_now - self._prev_vel_w) / DT_SUB
        self._prev_vel_w = vel_now.copy()
        sf_w = a_w - plant.model.opt.gravity
        # Clamp extreme numerical contact impulses to realistic MEMS ±16 g envelope
        norm = float(np.linalg.norm(sf_w))
        max_sf = 16.0 * 9.81
        if norm > max_sf:
            sf_w = sf_w * (max_sf / norm)
        self._sf_acc += sf_w
        self._sf_cnt += 1

    def sample_frame(self, plant: ClimbPlant) -> AvionicsSensorFrame:
        """Pop averaged specific force over accumulated substeps and emit truth-free frame."""
        if self._sf_cnt > 0:
            sf_w = self._sf_acc / float(self._sf_cnt)
        else:
            sf_w = -plant.model.opt.gravity.copy()
        self._sf_acc.fill(0.0)
        self._sf_cnt = 0
        return self._sample_now(plant, specific_force_w=sf_w)

    def _sample_now(self, plant: ClimbPlant, specific_force_w: np.ndarray) -> AvionicsSensorFrame:
        d = plant.data
        R_wb = d.xmat[plant.base].reshape(3, 3).copy()
        frame = self.suite.sample(
            t_s=float(plant.steps * DT_SUB),
            R_wb=R_wb,
            specific_force_w=specific_force_w,
            gyro_b=d.qvel[3:6].copy(),
            wheel_pos_rad=(SIDE * d.qpos[plant.q[2]]).copy(),
            wheel_vel_rad_s=(SIDE * d.qvel[plant.v[2]]).copy(),
            tilt_deg=(-SIDE * np.rad2deg(d.qpos[plant.q[0]])).copy(),
            swing_deg=np.rad2deg(d.qpos[plant.q[1]]).copy(),
            prop_rad_s=(SPIN * d.qvel[plant.v[3]]).copy(),
            flight_V=float(plant.power["flight"]["V"]),
            flight_A=float(plant.power["flight"]["A"]),
            ground_V=float(plant.power["ground"]["V"]),
            ground_A=float(plant.power["ground"]["A"]),
            pos_w=d.qpos[:3].copy(),
            vel_w=d.qvel[:3].copy(),
        )
        assert_no_truth_leak(frame)
        self.stats.n_frames += 1
        if frame.odom_fresh:
            self.stats.n_odom_updates += 1
        self.stats.dropped_wheel_pulses = int(frame.dropped_wheel_pulses)
        return frame


__all__ = [
    "AvionicsSensorFrame",
    "ClimbSensorBridge",
    "FORBIDDEN_TRUTH_KEYS",
    "assert_no_truth_leak",
    "dr_to_plant_params",
    "apply_extra_dr_to_plant",
    "make_r38_dr",
]
