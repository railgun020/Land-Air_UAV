"""Jetson Orin Nano Super (25-50 Hz) truth-free mission planner & unified 9-scene FSM.

Strictly truth-free: consumes ONLY Stm32ToJetsonPacket (containing AvionicsSensorFrame
and STM32 observer estimates). Emits JetsonToStm32Packet over the async DelayDrop link.

Supports:
  - wall (on-wall steady climb & ground-to-wall transition) for wheel_only / pos_prop / rev_prop
  - All 8 complex terrains (ramp, hill, roll, ditch, stairs_20, stairs_40, rocks, mixed)
    with unified FSM: INIT_CALIB -> GROUND_CRUISE <-> SLOPE_ASSIST -> AIR_TAKEOFF -> AIR_CRUISE -> AIR_LAND -> GROUND_CRUISE

Provenance tags:
  [A-P] Exact terrain x-intervals from atmo_r11/scene/fields.py & wall constants
  [H]   FSM thresholds, cruise speeds, target heights, and wall feedforward schedules
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from atmo_r11.hw2.physics import KF
from atmo_r34.avionics.link import JetsonToStm32Packet, Stm32ToJetsonPacket
from atmo_r34.avionics.sensors import assert_no_truth_leak

GRAVITY_MPS2 = 9.81
MASS_NOM_KG = 6.2808
WHEEL_RADIUS_M = 0.159


def _smoothstep(u: float) -> float:
    x = max(0.0, min(1.0, u))
    return x * x * (3.0 - 2.0 * x)


# Terrain flight/slope corridor metadata [A-P geometry from fields.py; H flight heights/triggers]
TERRAIN_PLANS: dict[str, dict[str, Any]] = {
    "ramp": dict(
        # Up 14.04 deg x=[2,5], flat z=0.75 x=[5,7], down x=[7,10]
        # 14.04 deg exceeds pure-wheel 6.53 deg limit -> auto air_assist hop with clean landing
        strategy="air_assist",
        air_x_start=1.02,
        air_x_end=10.15,
        h_cruise_m=1.45,
        v_ground_mps=0.75,
        v_air_mps=1.10,
    ),
    "hill": dict(
        # Convex hill 19.29 deg x=[2,5], peak z~0.95..1.05, down x=[7,10]
        strategy="air_assist",
        air_x_start=1.02,  # [H] take off well before steep 19.3 deg foot
        air_x_end=10.15,
        h_cruise_m=1.65,
        v_ground_mps=0.72,
        v_air_mps=1.10,
    ),
    "roll": dict(
        # 3 gentle waves <=7.97 deg x=[2,8]: wheel cruise + gentle slope assist with hysteresis
        strategy="ground_slope",
        air_x_start=None,
        air_x_end=8.2,
        h_cruise_m=0.80,
        v_ground_mps=0.78,
        v_air_mps=0.95,
        slope_af_deg=66.0,
        slope_ar_deg=76.0,
        slope_f_f_N=5.5,
        slope_f_r_N=7.5,
    ),
    "ditch": dict(
        # Ramp up x=[2,4], flat x=[4,5] z=0.4, 1.2m GAP x=[5.0,6.2], flat x=[6.2,7.2], down x=[7.2,9.2]
        strategy="air_assist",
        air_x_start=1.55,  # [H] smooth full-envelope hop over ramp + 1.2m gap
        air_x_end=9.35,
        h_cruise_m=1.05,
        v_ground_mps=0.72,
        v_air_mps=1.10,
    ),
    "stairs_20": dict(
        # 8 steps 20mm rise x=[2,6], peak 0.08m
        strategy="ground_pulse_or_air",
        air_x_start=1.02,
        air_x_end=6.20,
        h_cruise_m=0.75,
        v_ground_mps=0.72,
        v_air_mps=0.95,
    ),
    "stairs_40": dict(
        # 8 steps 40mm rise x=[2,6], peak 0.16m
        strategy="air_assist",
        air_x_start=1.02,
        air_x_end=6.25,
        h_cruise_m=0.82,
        v_ground_mps=0.72,
        v_air_mps=0.95,
    ),
    "rocks": dict(
        # 6 staggered boulders r=0.12..0.23m x=[2.0, 5.2]
        strategy="air_assist",
        air_x_start=1.02,
        air_x_end=5.55,
        h_cruise_m=0.92,
        v_ground_mps=0.72,
        v_air_mps=0.95,
    ),
    "mixed": dict(
        # roll x=[2,8] (clean wheel drive, zero chatter) + morph & fly over two spheres at x=8.75, 9.5
        strategy="mixed",
        air_x_start=7.30,  # [H] wheel over roll, then morph & fly cleanly over boulders
        air_x_end=10.00,
        h_cruise_m=1.05,
        v_ground_mps=0.80,
        v_air_mps=0.95,
        slope_af_deg=70.0,
        slope_ar_deg=78.0,
        slope_f_f_N=4.0,
        slope_f_r_N=5.5,
    ),
}


def compute_wall_pos_ff(theta_deg: float, n_each_N: float = 3.0) -> tuple[float, float, float]:
    """Return recommended (alpha_f_deg, alpha_r_deg, fn_total_N) for belly-down pos_prop.

    Derived from theory_design.md §2.3 equilibrium table [A-P].
    """
    th = max(1.0, min(11.5, float(theta_deg)))
    # Smoothly pick alpha_f/alpha_r to generate ~delta=+4.8 deg near 9-10 deg and lower delta at gentler slopes
    if th <= 6.5:
        return 75.0, 78.0, max(0.0, MASS_NOM_KG * GRAVITY_MPS2 * math.cos(math.radians(th)) - 4.0 * max(n_each_N, 6.0))
    # Linear interpolation of delta* from 2.2 deg @ 6.5 -> 4.6 deg @ 10.0 (leave margin below 5.0 deg)
    delta_target = min(4.60, 2.0 + (th - 6.5) * 0.76)
    d_alpha = delta_target / 0.472
    alpha_mid = float(np.clip(58.5 - 0.3 * (th - 7.0), 54.0, 62.0))
    af = float(np.clip(alpha_mid - 0.5 * d_alpha, 48.0, 75.0))
    ar = float(np.clip(alpha_mid + 0.5 * d_alpha, 50.0, 82.0))
    w_n = MASS_NOM_KG * GRAVITY_MPS2 * math.cos(math.radians(th))
    fn_tot = float(np.clip(w_n - 4.0 * n_each_N, 8.0, 52.0))
    return af, ar, fn_tot


class JetsonOuterLoopNode:
    """Truth-free Jetson Orin Nano Super outer-loop planner (25 or 50 Hz)."""

    def __init__(
        self,
        *,
        scene: str,
        jetson_hz: int = 50,
        prop_mode: str = "wheel_only",
        orientation: str = "belly",
        eta_rev: float = 0.70,
        theta_wall_deg: float = 10.0,
        ground_start: bool = False,
        wall_params: dict[str, Any] | None = None,
        enable_terrain_air_fallback: bool = True,
        force_terrain_strategy: str | None = None,
    ):
        self.scene = scene
        self.jetson_hz = int(jetson_hz)
        self.dt = 1.0 / float(self.jetson_hz)
        self.prop_mode = prop_mode
        self.orientation = orientation
        self.eta_rev = float(eta_rev)
        self.theta_wall_deg = float(theta_wall_deg)
        self.ground_start = bool(ground_start)
        self.wall_params = dict(wall_params or {})
        self.enable_terrain_air_fallback = bool(enable_terrain_air_fallback)
        self.force_terrain_strategy = force_terrain_strategy
        self.reset()

    def reset(self) -> None:
        self._seq = 0
        self._z0_ref: float | None = None
        self._wall_s_wheel = 0.0
        self._wall_entered_t: float | None = None
        self._wall_align_streak = 0
        self._stall_t = 0.0
        self._steep_t = 0.0
        self._drop_t = 0.0
        self._air_state = "GROUND"  # GROUND | SLOPE | AIR_TAKEOFF | AIR_CRUISE | AIR_LAND | DONE
        self._air_takeoff_t = 0.0
        self._air_land_t = 0.0
        self._air_land_low_streak = 0
        self._mode_history: list[str] = []

    def make_init_packet(self) -> JetsonToStm32Packet:
        """Initial ZOH packet at t=0 before first Jetson tick."""
        self._seq += 1
        if self.scene == "wall" and not self.ground_start:
            mode, af, ar, fn_tot, f_rot, w_ref, head_cap, extra = self._wall_cfg()
            pkt = JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=0.0,
                mode=mode,
                phase="WALL_CLIMB",
                alpha_f_ref_deg=af,
                alpha_r_ref_deg=ar,
                fn_total_ref_N=fn_tot,
                f_per_rotor_ref_N=f_rot,
                wheel_rate_ref_rad_s=w_ref,
                head_cap_deg=head_cap,
                use_prop=(self.prop_mode != "wheel_only"),
                extra=extra,
            )
        else:
            pkt = JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=0.0,
                mode="ground",
                phase="GROUND_CRUISE",
                alpha_f_ref_deg=90.0,
                alpha_r_ref_deg=90.0,
                fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0),
                wheel_rate_ref_rad_s=0.0,
                head_cap_deg=4.8,
                use_prop=False,
                extra={"theta_wall_deg": self.theta_wall_deg},
            )
        assert_no_truth_leak(pkt)
        return pkt

    def _wall_cfg(self) -> tuple[str, float, float, float, tuple[float, float, float, float], float, float, dict[str, Any]]:
        wp = self.wall_params
        th = self.theta_wall_deg
        if self.prop_mode == "wheel_only":
            rate = float(wp.get("rate", 5.5))
            alpha = float(wp.get("alpha_deg", 90.0))
            return "wall_wheel_only", alpha, alpha, 0.0, (0.0, 0.0, 0.0, 0.0), rate, 4.9, {"theta_wall_deg": th}

        if self.prop_mode == "pos_prop":
            af_def, ar_def, fn_def = compute_wall_pos_ff(th, n_each_N=float(wp.get("n_each_N", 3.2)))
            af = float(wp.get("alpha_f_deg", af_def))
            ar = float(wp.get("alpha_r_deg", ar_def))
            fn_tot = float(wp.get("target_fn_N", fn_def))
            rate = float(wp.get("rate", 5.8))
            head_cap = float(wp.get("head_cap_deg", 4.65))
            cf = max(0.25, math.cos(math.radians(af)))
            cr = max(0.25, math.cos(math.radians(ar)))
            f_each = 0.25 * fn_tot
            f_rot = (f_each / cf, f_each / cf, f_each / cr, f_each / cr)
            # Moderate gravity pitch-back bias (~-2.2 N keeps front & rear equally loaded without unloading rear)
            bias_fn_def = float(wp.get("bias_fn_f_N", -2.2 if th > 7.0 else 0.0))
            extra = {
                "theta_wall_deg": th,
                "n_guard_N": float(wp.get("n_guard_N", max(8.5, 4.0 * float(wp.get("min_wheel_guard_N", 2.1))))),
                "bias_fn_f_N": bias_fn_def,
                "max_per_rotor_N": float(wp.get("max_per_rotor_N", 34.0)),
                "golden_trim": bool(wp.get("golden_trim", False)),
            }
            return "wall_pos_prop", af, ar, fn_tot, f_rot, rate, head_cap, extra

        # rev_prop: supports belly-down positive-unload (optimal per theory_design.md) or negative-press
        if self.orientation == "belly" and wp.get("rev_style", "pos_unload") == "pos_unload":
            af_def, ar_def, fn_def = compute_wall_pos_ff(th, n_each_N=float(wp.get("n_each_N", 3.0)))
            af = float(wp.get("alpha_f_deg", af_def))
            ar = float(wp.get("alpha_r_deg", ar_def))
            fn_tot = float(wp.get("target_fn_N", fn_def))
            cf = max(0.25, math.cos(math.radians(af)))
            cr = max(0.25, math.cos(math.radians(ar)))
            f_rot = (0.25 * fn_tot / cf, 0.25 * fn_tot / cf, 0.25 * fn_tot / cr, 0.25 * fn_tot / cr)
            extra = {
                "theta_wall_deg": th,
                "n_guard_N": float(wp.get("n_guard_N", 8.0)),
                "max_pos_N": 34.0,
                "max_neg_N": -50.0,
            }
        else:
            af = float(wp.get("alpha_f_deg", 72.0 if self.orientation == "belly" else 22.0))
            ar = float(wp.get("alpha_r_deg", 60.0 if self.orientation == "belly" else 8.0))
            ff = float(wp.get("f_f_N", -24.0 if self.orientation == "belly" else -13.0))
            fr = float(wp.get("f_r_N", -24.0 if self.orientation == "belly" else -13.0))
            f_rot = (ff, ff, fr, fr)
            fn_tot = 0.0
            extra = {
                "theta_wall_deg": th,
                "n_guard_N": float(wp.get("n_guard_N", 8.0)),
                "max_pos_N": 10.0,
                "max_neg_N": -50.0,
            }
        rate = float(wp.get("rate", 5.8))
        head_cap = float(wp.get("head_cap_deg", 4.72))
        return "wall_rev_prop", af, ar, fn_tot, f_rot, rate, head_cap, extra

    def step(self, t_s: float, telem: Stm32ToJetsonPacket | None) -> JetsonToStm32Packet:
        """Execute one 25-50 Hz Jetson outer-loop tick from truth-free telemetry."""
        self._seq += 1
        if telem is None:
            return self.make_init_packet()
        assert_no_truth_leak(telem)
        s = telem.sensor
        if self._z0_ref is None:
            self._z0_ref = float(s.odom_pos_m[2])

        if self.scene == "wall":
            pkt = self._step_wall(t_s, telem)
        else:
            pkt = self._step_terrain(t_s, telem)
        if not self._mode_history or self._mode_history[-1] != pkt.phase:
            self._mode_history.append(pkt.phase)
        assert_no_truth_leak(pkt)
        return pkt

    @property
    def mode_history(self) -> list[str]:
        return list(self._mode_history)

    def _step_wall(self, t_s: float, telem: Stm32ToJetsonPacket) -> JetsonToStm32Packet:
        s = telem.sensor
        mode, af, ar, fn_tot, f_rot, w_ref, head_cap, extra = self._wall_cfg()
        if not self.ground_start:
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode=mode,
                phase="WALL_CLIMB",
                alpha_f_ref_deg=af,
                alpha_r_ref_deg=ar,
                fn_total_ref_N=fn_tot,
                f_per_rotor_ref_N=f_rot,
                wheel_rate_ref_rad_s=w_ref,
                head_cap_deg=head_cap,
                use_prop=(self.prop_mode != "wheel_only"),
                extra=extra,
            )

        # Ground-to-wall truth-free transition detection [sil_dr_architecture.md §4.2]
        w_bar = float(np.mean(s.wheel_vel_rad_s)) * (1.0 if self.orientation == "belly" else -1.0)
        self._wall_s_wheel += max(0.0, w_bar * WHEEL_RADIUS_M * self.dt)
        pitch_deg = math.degrees(s.imu_rpy_rad[1])
        gyr_y = abs(float(s.imu_gyro_b[1]))
        aligned = abs(pitch_deg - (-self.theta_wall_deg)) < 2.2 and gyr_y < 0.20
        s_foot = max(0.5, 4.0 - 2.6)  # ground_x0 -> wall_origin (4.0 m)
        if self._wall_entered_t is None:
            if aligned and self._wall_s_wheel >= s_foot + 0.68:
                self._wall_align_streak += 1
                if self._wall_align_streak >= max(2, int(round(0.10 * self.jetson_hz))):
                    self._wall_entered_t = t_s
            else:
                self._wall_align_streak = 0
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="wall_wheel_only",
                phase="WALL_TRANS",
                alpha_f_ref_deg=90.0,
                alpha_r_ref_deg=90.0,
                fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0),
                wheel_rate_ref_rad_s=max(2.5, w_ref * 0.6),
                head_cap_deg=head_cap,
                use_prop=False,
                extra={"theta_wall_deg": self.theta_wall_deg},
            )

        u = _smoothstep((t_s - self._wall_entered_t) / 0.8)
        af_b = 90.0 + u * (af - 90.0)
        ar_b = 90.0 + u * (ar - 90.0)
        f_rot_b = tuple(float(u * x) for x in f_rot)
        return JetsonToStm32Packet(
            seq=self._seq,
            t_tx_s=t_s,
            mode=mode,
            phase="WALL_CLIMB",
            alpha_f_ref_deg=af_b,
            alpha_r_ref_deg=ar_b,
            fn_total_ref_N=u * fn_tot,
            f_per_rotor_ref_N=f_rot_b,
            wheel_rate_ref_rad_s=(1.0 - u) * 3.0 + u * w_ref,
            head_cap_deg=head_cap,
            use_prop=(self.prop_mode != "wheel_only"),
            extra=extra,
        )

    def _step_terrain(self, t_s: float, telem: Stm32ToJetsonPacket) -> JetsonToStm32Packet:
        s = telem.sensor
        plan = TERRAIN_PLANS[self.scene]
        strategy = self.force_terrain_strategy or plan["strategy"]

        x = float(s.odom_pos_m[0])
        z_rel = float(s.odom_pos_m[2] - self._z0_ref)
        vx = float(s.odom_vel_mps[0])
        pitch_deg = math.degrees(s.imu_rpy_rad[1])
        slope_deg = -pitch_deg  # positive pitch-up climb
        w_bar = float(np.mean(s.wheel_vel_rad_s))
        tilt_bar = float(np.mean(s.tilt_deg))
        v_gnd = float(plan.get("v_ground_mps", 0.75))
        v_air = float(plan.get("v_air_mps", 0.95))
        h_ref = float(plan.get("h_cruise_m", 0.90))
        air_x0 = plan.get("air_x_start")
        air_x1 = float(plan.get("air_x_end", 6.5))

        # Initial 0.15 s settle/calib [H]
        if t_s < 0.15:
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="ground",
                phase="INIT_CALIB",
                alpha_f_ref_deg=90.0,
                alpha_r_ref_deg=90.0,
                fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0),
                wheel_rate_ref_rad_s=0.0,
                head_cap_deg=4.8,
                use_prop=False,
                extra={"z0_ref_m": self._z0_ref},
            )

        # Stall / steep-slope / sudden-drop detection (strictly truth-free!)
        if self._air_state in ("GROUND", "SLOPE"):
            if abs(vx) < 0.08 and w_bar < 0.9 and t_s > 1.0:
                self._stall_t += self.dt
            else:
                self._stall_t = max(0.0, self._stall_t - 0.5 * self.dt)
            if slope_deg > 14.5:
                self._steep_t += self.dt
            else:
                self._steep_t = max(0.0, self._steep_t - 0.5 * self.dt)
            if telem.est_f_wall_N < 18.0 and abs(float(s.imu_gyro_b[1])) > 1.2:
                self._drop_t += self.dt
            else:
                self._drop_t = 0.0

        # FSM transitions
        if self._air_state in ("GROUND", "SLOPE"):
            need_air_zone = (
                strategy in ("air_assist", "mixed", "ground_pulse_or_air")
                and air_x0 is not None
                and air_x0 <= x < air_x1 - 0.2
                and (strategy != "ground_pulse_or_air" or self._stall_t > 0.25 or x >= air_x0)
            )
            if strategy == "ground_only":
                need_air_zone = False
            need_air_fb = self.enable_terrain_air_fallback and (
                (strategy != "ground_only") and (self._stall_t > 0.45 or self._steep_t > 0.35 or self._drop_t > 0.06)
            )
            if need_air_zone or need_air_fb:
                self._air_state = "AIR_TAKEOFF"
                self._air_takeoff_t = t_s
                self._stall_t = 0.0
                self._steep_t = 0.0
                self._drop_t = 0.0
            elif strategy in ("slope_assist_or_air", "ground_slope", "mixed") and x < (air_x0 if air_x0 else air_x1):
                # Hysteresis prevents GROUND <-> SLOPE chatter on undulating terrain
                if self._air_state == "SLOPE":
                    if slope_deg < 3.5:
                        self._air_state = "GROUND"
                else:
                    if slope_deg > 6.5 and abs(vx) < 0.35:
                        self._air_state = "SLOPE"
                    else:
                        self._air_state = "GROUND"
            else:
                self._air_state = "GROUND"
        elif self._air_state == "AIR_TAKEOFF":
            if (tilt_bar < 10.0 and z_rel > h_ref - 0.25) or (t_s - self._air_takeoff_t > 2.8 and tilt_bar < 15.0):
                self._air_state = "AIR_CRUISE"
        elif self._air_state == "AIR_CRUISE":
            if x >= air_x1:
                self._air_state = "AIR_LAND"
                self._air_land_t = t_s
                self._air_land_low_streak = 0
        elif self._air_state == "AIR_LAND":
            vz = float(s.odom_vel_mps[2])
            if t_s - self._air_land_t > 0.6 and abs(vz) < 0.08 and z_rel < 0.30:
                self._air_land_low_streak += 1
            else:
                self._air_land_low_streak = 0
            if self._air_land_low_streak >= max(3, int(round(0.25 * self.jetson_hz))) or (t_s - self._air_land_t > 4.5):
                self._air_state = "DONE"

        # Output packet per state
        if self._air_state == "SLOPE":
            af = float(plan.get("slope_af_deg", 55.0))
            ar = float(plan.get("slope_ar_deg", 68.0))
            ff = float(plan.get("slope_f_f_N", 12.0))
            fr = float(plan.get("slope_f_r_N", 18.0))
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="slope",
                phase="SLOPE_ASSIST",
                alpha_f_ref_deg=af,
                alpha_r_ref_deg=ar,
                fn_total_ref_N=2.0 * (ff + fr),
                f_per_rotor_ref_N=(ff, ff, fr, fr),
                wheel_rate_ref_rad_s=min(5.6, v_gnd / WHEEL_RADIUS_M),
                head_cap_deg=12.0,
                use_prop=True,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 60.0},
            )

        if self._air_state == "AIR_TAKEOFF":
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="air_takeoff",
                phase="AIR_TAKEOFF",
                alpha_f_ref_deg=0.0,
                alpha_r_ref_deg=0.0,
                fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(16.0, 16.0, 16.0, 16.0),
                wheel_rate_ref_rad_s=0.0,
                head_cap_deg=25.0,
                use_prop=True,
                extra={
                    "z0_ref_m": self._z0_ref,
                    "height_ref_m": h_ref,
                    "vx_ref_mps": 0.15 if z_rel > h_ref - 0.30 else 0.0,
                    "vz_ref_mps": 0.35,
                    "y_ref_m": 0.0,
                },
            )

        if self._air_state == "AIR_CRUISE":
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="air_cruise",
                phase="AIR_CRUISE",
                alpha_f_ref_deg=0.0,
                alpha_r_ref_deg=0.0,
                fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(16.0, 16.0, 16.0, 16.0),
                wheel_rate_ref_rad_s=0.0,
                head_cap_deg=25.0,
                use_prop=True,
                extra={
                    "z0_ref_m": self._z0_ref,
                    "height_ref_m": h_ref,
                    "vx_ref_mps": v_air,
                    "vz_ref_mps": 0.0,
                    "y_ref_m": 0.0,
                },
            )

        if self._air_state == "AIR_LAND":
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="air_land",
                phase="AIR_LAND",
                alpha_f_ref_deg=90.0,
                alpha_r_ref_deg=90.0,
                fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0),
                wheel_rate_ref_rad_s=min(5.2, v_gnd / WHEEL_RADIUS_M),
                head_cap_deg=25.0,
                use_prop=True,
                extra={
                    "z0_ref_m": self._z0_ref,
                    "height_ref_m": 0.0,
                    "vx_ref_mps": v_gnd * 0.65,
                    "vz_ref_mps": -0.37,
                    "y_ref_m": 0.0,
                },
            )

        # GROUND or DONE: clean wheel cruise along +X
        return JetsonToStm32Packet(
            seq=self._seq,
            t_tx_s=t_s,
            mode="ground",
            phase="GROUND_CRUISE",
            alpha_f_ref_deg=90.0,
            alpha_r_ref_deg=90.0,
            fn_total_ref_N=0.0,
            f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0),
            wheel_rate_ref_rad_s=min(5.8, v_gnd / WHEEL_RADIUS_M),
            head_cap_deg=15.0,
            use_prop=False,
            extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 80.0},
        )
