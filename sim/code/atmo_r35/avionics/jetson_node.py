"""Jetson Orin Nano Super (25-50 Hz) truth-free mission planner & unified 15-scene FSM (R35).

Strictly truth-free: consumes ONLY Stm32ToJetsonPacket (containing AvionicsSensorFrame
and STM32 observer estimates). Emits JetsonToStm32Packet over the async DelayDrop link.

R35 P0/P1/P2 improvements over R34:
  - P0: Added AIR_PREP (Brake-Align-Takeoff) sub-state before AIR_TAKEOFF to eliminate
        high-speed sloped takeoff yaw runaway; moved `mixed` air_x_start to valley floor (8.05 m).
  - P0: Added AIR_TAKEOFF -> SLOPE_ASSIST timeout/low-voltage fallback so harsh/stress
        runs never deadlock permanently at 36 deg waiting for h_est >= 0.09 m.
  - P1/P2: Added strategy routing for all 6 new composite obstacle scenes:
        curb_80 (step_hop_assist / low hop), speed_bumps (tilt pulse / low hop),
        ditch_ramp (air_assist), asym_bump (asym_morph alpha=62 deg + roll damping),
        rocky_ramp (rocky_slope with air fallback), wall_obstacle_approach (obs ->
        WALL_REALIGN -> WALL_TRANS -> WALL_CLIMB).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from atmo_r35.avionics.link import JetsonToStm32Packet, Stm32ToJetsonPacket
from atmo_r35.avionics.sensors import assert_no_truth_leak

GRAVITY_MPS2 = 9.81
MASS_NOM_KG = 6.2808
WHEEL_RADIUS_M = 0.159


def _smoothstep(u: float) -> float:
    x = max(0.0, min(1.0, u))
    return x * x * (3.0 - 2.0 * x)


TERRAIN_PLANS: dict[str, dict[str, Any]] = {
    # --- Existing 8 R11/R34 terrains ---
    "ramp": dict(
        strategy="air_assist",
        air_x_start=1.02,
        air_x_end=10.15,
        h_cruise_m=1.45,
        v_ground_mps=0.75,
        v_air_mps=1.10,
    ),
    "hill": dict(
        strategy="air_assist",
        air_x_start=1.02,
        air_x_end=10.15,
        h_cruise_m=1.65,
        v_ground_mps=0.72,
        v_air_mps=1.10,
    ),
    "roll": dict(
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
        strategy="air_assist",
        air_x_start=1.55,
        air_x_end=9.35,
        h_cruise_m=1.05,
        v_ground_mps=0.72,
        v_air_mps=1.10,
    ),
    "stairs_20": dict(
        strategy="ground_pulse_or_air",
        air_x_start=1.02,
        air_x_end=6.20,
        h_cruise_m=0.75,
        v_ground_mps=0.72,
        v_air_mps=0.95,
    ),
    "stairs_40": dict(
        strategy="air_assist",
        air_x_start=1.02,
        air_x_end=6.25,
        h_cruise_m=0.82,
        v_ground_mps=0.72,
        v_air_mps=0.95,
    ),
    "rocks": dict(
        strategy="air_assist",
        air_x_start=1.02,
        air_x_end=5.55,
        h_cruise_m=0.92,
        v_ground_mps=0.72,
        v_air_mps=0.95,
    ),
    "mixed": dict(
        # P0 fix: initiate AIR_PREP before 3rd wave crest/down-slope (x=6.85) so robot stops cleanly on flat valley (x~7.7-8.0) before both boulders (8.75, 9.50)
        strategy="mixed",
        air_x_start=6.85,
        air_x_end=9.95,
        h_cruise_m=0.95,
        v_ground_mps=0.68,
        v_air_mps=0.98,
        slope_af_deg=70.0,
        slope_ar_deg=78.0,
        slope_f_f_N=4.0,
        slope_f_r_N=5.5,
    ),
    # --- 6 New R35 composite obstacles ---
    "curb_80": dict(
        # 80 mm vertical curb at x=2.20..4.60, exit ramp -5.71 deg to 5.40
        strategy="step_hop_assist",
        step_x_start=1.35,
        step_x_end=2.95,
        air_x_start=1.40,
        air_x_end=4.85,
        h_cruise_m=0.58,
        v_ground_mps=0.70,
        v_air_mps=0.95,
        step_af_deg=56.0,
        step_ar_deg=72.0,
        step_f_f_N=14.0,
        step_f_r_N=9.0,
        slope_af_deg=54.0,
        slope_ar_deg=64.0,
        slope_f_f_N=13.0,
        slope_f_r_N=11.0,
    ),
    "speed_bumps": dict(
        # 3 asymmetric rubber speed bumps (50/70/55 mm) x=2.20..5.58
        strategy="air_assist",
        air_x_start=1.20,
        air_x_end=5.85,
        h_cruise_m=0.62,
        v_ground_mps=0.72,
        v_air_mps=0.98,
        slope_af_deg=52.0,
        slope_ar_deg=62.0,
        slope_f_f_N=11.0,
        slope_f_r_N=11.0,
    ),
    "ditch_ramp": dict(
        # True 140 mm trench x=[3.60, 4.45] + continuous 13.5 deg climb to z=0.66 m
        strategy="air_assist",
        air_x_start=1.10,
        air_x_end=10.70,
        h_cruise_m=1.35,
        v_ground_mps=0.72,
        v_air_mps=1.12,
        slope_af_deg=52.0,
        slope_ar_deg=62.0,
        slope_f_f_N=14.0,
        slope_f_r_N=15.0,
    ),
    "asym_bump": dict(
        # L-R-L-R alternating single-side bumps (50/65/55/70 mm) x=2.20..6.35
        # Lower alpha to 62 deg to widen wheel track 0.361 -> 0.57 m + diff roll damping
        strategy="asym_morph",
        morph_x_start=1.45,
        morph_x_end=6.75,
        air_x_start=None,
        air_x_end=6.75,
        h_cruise_m=0.70,
        v_ground_mps=0.72,
        v_air_mps=0.90,
        slope_af_deg=62.0,
        slope_ar_deg=62.0,
        slope_f_f_N=7.0,
        slope_f_r_N=7.0,
    ),
    "rocky_ramp": dict(
        # 11.31 deg ramp + 7 half-buried spheres (exposure 48..80 mm, mu=0.78)
        strategy="rocky_slope",
        air_x_start=1.10,
        air_x_end=9.85,
        h_cruise_m=1.45,
        v_ground_mps=0.72,
        v_air_mps=1.08,
        slope_af_deg=54.0,
        slope_ar_deg=64.0,
        slope_f_f_N=14.0,
        slope_f_r_N=15.0,
    ),
    "wall_obstacle_approach": dict(
        # 40 mm curb + 2 rocks (x=1.95..3.77) -> 1.70 m apron -> wall_0 at x=5.50 (8.0 deg)
        strategy="wall_approach",
        obs_x_start=1.15,
        obs_x_end=3.95,
        realign_x_end=5.45,
        wall_toe_x=5.50,
        air_x_start=1.15,
        air_x_end=3.95,
        h_cruise_m=0.58,
        v_ground_mps=0.70,
        v_air_mps=0.92,
        theta_wall_deg=8.0,
    ),
}


def compute_wall_pos_ff(theta_deg: float, n_each_N: float = 3.0) -> tuple[float, float, float]:
    """Return recommended (alpha_f_deg, alpha_r_deg, fn_total_N) for belly-down pos_prop."""
    th = max(1.0, min(11.5, float(theta_deg)))
    if th <= 6.5:
        return 75.0, 78.0, max(0.0, MASS_NOM_KG * GRAVITY_MPS2 * math.cos(math.radians(th)) - 4.0 * max(n_each_N, 6.0))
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
        plan_override: dict[str, Any] | None = None,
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
        self.plan_override = dict(plan_override or {})
        self.reset()

    def reset(self) -> None:
        self._seq = 0
        self._z0_ref: float | None = None
        self._wall_s_wheel = 0.0
        self._wall_entered_t: float | None = None
        self._wall_align_streak = 0
        self._realign_streak = 0
        self._obs_done = False
        self._stall_t = 0.0
        self._steep_t = 0.0
        self._drop_t = 0.0
        self._air_state = "GROUND"
        self._air_prep_t = 0.0
        self._air_takeoff_t = 0.0
        self._air_land_t = 0.0
        self._air_land_low_streak = 0
        self._takeoff_yaw_ref = 0.0
        self._air_yaw_cmd = 0.0
        self._fallback_cooldown_until = -1.0
        self._mode_history: list[str] = []

    def make_init_packet(self) -> JetsonToStm32Packet:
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
            bias_fn_def = float(wp.get("bias_fn_f_N", -2.2 if th > 7.0 else 0.0))
            extra = {
                "theta_wall_deg": th,
                "n_guard_N": float(wp.get("n_guard_N", max(8.5, 4.0 * float(wp.get("min_wheel_guard_N", 2.1))))),
                "bias_fn_f_N": bias_fn_def,
                "max_per_rotor_N": float(wp.get("max_per_rotor_N", 34.0)),
                "golden_trim": bool(wp.get("golden_trim", False)),
            }
            return "wall_pos_prop", af, ar, fn_tot, f_rot, rate, head_cap, extra

        if self.orientation == "belly" and wp.get("rev_style", "pos_unload") == "pos_unload":
            af_def, ar_def, fn_def = compute_wall_pos_ff(th, n_each_N=float(wp.get("n_each_N", 3.0)))
            af = float(wp.get("alpha_f_deg", af_def))
            ar = float(wp.get("alpha_r_deg", ar_def))
            fn_tot = float(wp.get("target_fn_N", fn_def))
            cf = max(0.25, math.cos(math.radians(af)))
            cr = max(0.25, math.cos(math.radians(ar)))
            f_rot = (0.25 * fn_tot / cf, 0.25 * fn_tot / cf, 0.25 * fn_tot / cr, 0.25 * fn_tot / cr)
            extra = {"theta_wall_deg": th, "n_guard_N": float(wp.get("n_guard_N", 8.0)), "max_pos_N": 34.0, "max_neg_N": -50.0}
        else:
            af = float(wp.get("alpha_f_deg", 72.0 if self.orientation == "belly" else 22.0))
            ar = float(wp.get("alpha_r_deg", 60.0 if self.orientation == "belly" else 8.0))
            ff = float(wp.get("f_f_N", -24.0 if self.orientation == "belly" else -13.0))
            fr = float(wp.get("f_r_N", -24.0 if self.orientation == "belly" else -13.0))
            f_rot = (ff, ff, fr, fr)
            fn_tot = 0.0
            extra = {"theta_wall_deg": th, "n_guard_N": float(wp.get("n_guard_N", 8.0)), "max_pos_N": 10.0, "max_neg_N": -50.0}
        rate = float(wp.get("rate", 5.8))
        head_cap = float(wp.get("head_cap_deg", 4.72))
        return "wall_rev_prop", af, ar, fn_tot, f_rot, rate, head_cap, extra

    def step(self, t_s: float, telem: Stm32ToJetsonPacket | None) -> JetsonToStm32Packet:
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

        w_bar = float(np.mean(s.wheel_vel_rad_s)) * (1.0 if self.orientation == "belly" else -1.0)
        self._wall_s_wheel += max(0.0, w_bar * WHEEL_RADIUS_M * self.dt)
        pitch_deg = math.degrees(s.imu_rpy_rad[1])
        gyr_y = abs(float(s.imu_gyro_b[1]))
        aligned = abs(pitch_deg - (-self.theta_wall_deg)) < 2.2 and gyr_y < 0.20
        s_foot = max(0.5, 4.0 - 2.6)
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

    def _get_plan(self) -> dict[str, Any]:
        base = dict(TERRAIN_PLANS[self.scene])
        if self.plan_override:
            base.update(self.plan_override)
        return base

    def _step_terrain(self, t_s: float, telem: Stm32ToJetsonPacket) -> JetsonToStm32Packet:
        s = telem.sensor
        plan = self._get_plan()
        strategy = self.force_terrain_strategy or plan["strategy"]

        x = float(s.odom_pos_m[0])
        y = float(s.odom_pos_m[1])
        z_rel = float(s.odom_pos_m[2] - self._z0_ref)
        vx = float(s.odom_vel_mps[0])
        vz = float(s.odom_vel_mps[2])
        roll_deg = math.degrees(s.imu_rpy_rad[0])
        pitch_deg = math.degrees(s.imu_rpy_rad[1])
        yaw_rad = float(s.imu_rpy_rad[2])
        slope_deg = -pitch_deg
        w_bar = float(np.mean(s.wheel_vel_rad_s))
        tilt_bar = float(np.mean(s.tilt_deg))
        v_gnd = float(plan.get("v_ground_mps", 0.75))
        v_air = float(plan.get("v_air_mps", 0.95))
        h_ref = float(plan.get("h_cruise_m", 0.90))
        air_x0 = plan.get("air_x_start")
        air_x1 = float(plan.get("air_x_end", 6.5))

        # Initial 0.15 s settle/calib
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

        # Handle chained wall_obstacle_approach after ground obstacle is cleared
        if strategy == "wall_approach" and self._obs_done:
            return self._step_wall_approach_tail(t_s, telem, plan)

        # Stall / steep-slope / sudden-drop detection (strictly truth-free!)
        if self._air_state in ("GROUND", "SLOPE", "STEP_HOP", "ASYM_MORPH"):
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

        can_takeoff = t_s >= self._fallback_cooldown_until

        # FSM transitions
        if self._air_state in ("GROUND", "SLOPE", "STEP_HOP", "ASYM_MORPH"):
            need_air_zone = (
                can_takeoff
                and strategy in ("air_assist", "mixed", "ground_pulse_or_air", "wall_approach")
                and air_x0 is not None
                and air_x0 <= x < air_x1 - 0.2
                and (not self._obs_done)
            )
            if strategy == "ground_only":
                need_air_zone = False
            # Fallback trigger for pure-slope/step/rocky strategies when physically blocked
            need_air_fb = (
                can_takeoff
                and self.enable_terrain_air_fallback
                and strategy not in ("ground_only", "asym_morph")
                and (self._stall_t > 0.55 or self._steep_t > 0.45 or self._drop_t > 0.08)
                and x < air_x1 - 0.2
            )
            if need_air_zone or need_air_fb:
                # Enter AIR_PREP (Brake-Align-Takeoff) instead of blind tilted takeoff
                self._air_state = "AIR_PREP"
                self._air_prep_t = t_s
                self._stall_t = 0.0
                self._steep_t = 0.0
                self._drop_t = 0.0
            elif strategy == "step_hop_assist" and float(plan.get("step_x_start", 1.3)) <= x < float(plan.get("step_x_end", 3.0)):
                self._air_state = "STEP_HOP"
            elif strategy == "asym_morph" and (
                float(plan.get("morph_x_start", 1.4)) <= x < float(plan.get("morph_x_end", 6.8))
                or abs(roll_deg) > 4.0
                or abs(float(s.imu_gyro_b[0])) > 0.5
            ):
                self._air_state = "ASYM_MORPH"
            elif strategy == "rocky_slope" and 1.35 <= x < air_x1 - 0.2:
                self._air_state = "SLOPE"
            elif strategy in ("slope_assist_or_air", "ground_slope", "mixed") and x < (air_x0 if air_x0 else air_x1):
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

        elif self._air_state == "AIR_PREP":
            prep_dt = t_s - self._air_prep_t
            settled = abs(vx) < 0.24 and abs(pitch_deg) < 7.0 and abs(float(s.imu_gyro_b[1])) < 0.30
            if (prep_dt >= 0.18 and settled) or prep_dt >= 0.78:
                self._air_state = "AIR_TAKEOFF"
                self._air_takeoff_t = t_s
                # Lock current yaw gently clamped near corridor heading 0.0 to avoid snap torque
                self._takeoff_yaw_ref = float(np.clip(yaw_rad, -0.12, 0.12))
                self._air_yaw_cmd = self._takeoff_yaw_ref

        elif self._air_state == "AIR_TAKEOFF":
            tk_dt = t_s - self._air_takeoff_t
            if (tilt_bar < 10.0 and z_rel > h_ref - 0.25) or (tk_dt > 2.8 and tilt_bar < 15.0 and z_rel > 0.18):
                self._air_state = "AIR_CRUISE"
            elif tk_dt > 2.5 and z_rel < 0.12:
                # P0 fix: Break 36 deg low-voltage/low-thrust deadlock -> fall back to SLOPE_ASSIST
                self._air_state = "SLOPE"
                self._fallback_cooldown_until = t_s + 2.2
                self._stall_t = 0.0

        elif self._air_state == "AIR_CRUISE":
            # Smoothly slew yaw target back to corridor center (+X => 0.0 rad)
            dyaw = 0.0 - self._air_yaw_cmd
            step_y = 0.45 * self.dt
            self._air_yaw_cmd += float(np.clip(dyaw, -step_y, step_y))
            if x >= air_x1:
                self._air_state = "AIR_LAND"
                self._air_land_t = t_s
                self._air_land_low_streak = 0

        elif self._air_state == "AIR_LAND":
            dyaw = 0.0 - self._air_yaw_cmd
            self._air_yaw_cmd += float(np.clip(dyaw, -0.45 * self.dt, 0.45 * self.dt))
            if t_s - self._air_land_t > 0.6 and abs(vz) < 0.08 and z_rel < 0.30:
                self._air_land_low_streak += 1
            else:
                self._air_land_low_streak = 0
            if self._air_land_low_streak >= max(3, int(round(0.25 * self.jetson_hz))) or (t_s - self._air_land_t > 4.5):
                if strategy == "wall_approach":
                    self._obs_done = True
                    self._air_state = "WALL_REALIGN"
                    self._realign_streak = 0
                else:
                    self._air_state = "DONE"

        # Output packet per state
        if self._air_state == "STEP_HOP":
            af = float(plan.get("step_af_deg", 56.0))
            ar = float(plan.get("step_ar_deg", 72.0))
            ff = float(plan.get("step_f_f_N", 14.0))
            fr = float(plan.get("step_f_r_N", 9.0))
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="step_hop",
                phase="STEP_HOP_ASSIST",
                alpha_f_ref_deg=af,
                alpha_r_ref_deg=ar,
                fn_total_ref_N=2.0 * (ff + fr),
                f_per_rotor_ref_N=(ff, ff, fr, fr),
                wheel_rate_ref_rad_s=min(5.4, v_gnd / WHEEL_RADIUS_M),
                head_cap_deg=15.0,
                use_prop=True,
                yaw_ref_rad=0.0,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 80.0},
            )

        if self._air_state == "ASYM_MORPH":
            af = float(plan.get("slope_af_deg", 62.0))
            ar = float(plan.get("slope_ar_deg", 62.0))
            ff = float(plan.get("slope_f_f_N", 7.0))
            fr = float(plan.get("slope_f_r_N", 7.0))
            # Corridor lateral tracking steers robot smoothly back to y=0
            yaw_corr = float(np.clip(-0.85 * y, -0.35, 0.35))
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="asym_morph",
                phase="ASYM_MORPH",
                alpha_f_ref_deg=af,
                alpha_r_ref_deg=ar,
                fn_total_ref_N=2.0 * (ff + fr),
                f_per_rotor_ref_N=(ff, ff, fr, fr),
                wheel_rate_ref_rad_s=min(5.4, v_gnd / WHEEL_RADIUS_M),
                head_cap_deg=15.0,
                use_prop=True,
                yaw_ref_rad=yaw_corr,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 42.0},
            )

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
                yaw_ref_rad=0.0,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 65.0},
            )

        if self._air_state == "AIR_PREP":
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="air_prep",
                phase="AIR_PREP",
                alpha_f_ref_deg=90.0,
                alpha_r_ref_deg=90.0,
                fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0),
                wheel_rate_ref_rad_s=0.0,
                head_cap_deg=15.0,
                use_prop=False,
                yaw_ref_rad=0.0,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 80.0},
            )

        if self._air_state == "AIR_TAKEOFF":
            tk_dt = t_s - self._air_takeoff_t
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
                yaw_ref_rad=self._air_yaw_cmd,
                extra={
                    "z0_ref_m": self._z0_ref,
                    "height_ref_m": h_ref,
                    "vx_ref_mps": 0.12 if z_rel > h_ref - 0.30 else 0.0,
                    "vz_ref_mps": 0.42,
                    "y_ref_m": 0.0,
                    "takeoff_elapsed_s": tk_dt,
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
                yaw_ref_rad=self._air_yaw_cmd,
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
                yaw_ref_rad=self._air_yaw_cmd,
                extra={
                    "z0_ref_m": self._z0_ref,
                    "height_ref_m": 0.0,
                    "vx_ref_mps": v_gnd * 0.65,
                    "vz_ref_mps": -0.37,
                    "y_ref_m": 0.0,
                },
            )

        # GROUND or DONE
        steer_yaw = float(np.clip(-0.75 * y, -0.30, 0.30)) if strategy in ("wall_approach", "asym_morph") else 0.0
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
            yaw_ref_rad=steer_yaw,
            extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 80.0},
        )

    def _step_wall_approach_tail(self, t_s: float, telem: Stm32ToJetsonPacket, plan: dict[str, Any]) -> JetsonToStm32Packet:
        """P2 chained mission tail: WALL_REALIGN -> WALL_TRANS -> WALL_CLIMB (strictly truth-free)."""
        s = telem.sensor
        x = float(s.odom_pos_m[0])
        y = float(s.odom_pos_m[1])
        pitch_deg = math.degrees(s.imu_rpy_rad[1])
        yaw_deg = math.degrees(s.imu_rpy_rad[2])
        roll_deg = math.degrees(s.imu_rpy_rad[0])
        gyr_y = abs(float(s.imu_gyro_b[1]))
        tilt_bar = float(np.mean(s.tilt_deg))
        th_wall = float(plan.get("theta_wall_deg", self.theta_wall_deg))
        toe_x = float(plan.get("wall_toe_x", 5.50))

        # Realign apron: recover alpha=90 deg, |yaw|<2 deg, |y|<0.15 m, settle >= 0.2 s
        if self._air_state == "WALL_REALIGN":
            settled = (
                abs(tilt_bar - 90.0) < 3.0
                and abs(yaw_deg) < 2.5
                and abs(roll_deg) < 3.5
                and abs(pitch_deg) < 3.5
                and gyr_y < 0.25
            )
            if settled:
                self._realign_streak += 1
            else:
                self._realign_streak = 0
            need_ticks = max(2, int(round(0.20 * self.jetson_hz)))
            if self._realign_streak >= need_ticks or x >= toe_x - 0.15:
                self._air_state = "WALL_TRANS"
                self._wall_align_streak = 0
            steer_yaw = float(np.clip(-0.7 * y, -0.22, 0.22))
            return JetsonToStm32Packet(
                seq=self._seq,
                t_tx_s=t_s,
                mode="ground",
                phase="WALL_REALIGN",
                alpha_f_ref_deg=90.0,
                alpha_r_ref_deg=90.0,
                fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0),
                wheel_rate_ref_rad_s=2.8 if not settled else 3.6,
                head_cap_deg=8.0,
                use_prop=False,
                yaw_ref_rad=steer_yaw,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 80.0},
            )

        # WALL_TRANS: drive up wall toe at alpha=90 until pitch aligns with -th_wall
        if self._wall_entered_t is None:
            aligned_wall = abs(pitch_deg - (-th_wall)) < 2.5 and gyr_y < 0.25 and x >= toe_x + 0.35
            if aligned_wall:
                self._wall_align_streak += 1
                if self._wall_align_streak >= max(2, int(round(0.12 * self.jetson_hz))):
                    self._wall_entered_t = t_s
                    self._air_state = "WALL_CLIMB"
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
                wheel_rate_ref_rad_s=4.2,
                head_cap_deg=6.0,
                use_prop=False,
                extra={"theta_wall_deg": th_wall},
            )

        # WALL_CLIMB: servo-safe positive-unload trim for 8.0 deg wall
        # (af=46, ar=60, fn=38 => gamma~6.1 deg, ff~13.7 N, fr~19.0 N, ample climb margin > +1.5 N)
        if abs(th_wall - 8.0) <= 0.6:
            af_def, ar_def, fn_def = 46.0, 60.0, 38.0
            bias_fn_f = 0.0
            n_guard = 10.0
            golden = True
            climb_rate = 5.8
            h_cap = 14.0
        else:
            af_def, ar_def, fn_def = compute_wall_pos_ff(th_wall, n_each_N=3.2)
            bias_fn_f = -2.0 if th_wall > 7.0 else 0.0
            n_guard = 8.5
            golden = False
            climb_rate = 5.8
            h_cap = 6.0
        cf = max(0.25, math.cos(math.radians(af_def)))
        cr = max(0.25, math.cos(math.radians(ar_def)))
        f_each = 0.25 * fn_def
        f_rot = (f_each / cf, f_each / cf, f_each / cr, f_each / cr)
        u = _smoothstep((t_s - self._wall_entered_t) / 1.0)
        u_f = u * u  # ramp thrust gently after arms tilt down to avoid 1/cos(80 deg) spike
        af_b = 90.0 + u * (af_def - 90.0)
        ar_b = 90.0 + u * (ar_def - 90.0)
        f_rot_b = tuple(float(u_f * x) for x in f_rot)
        return JetsonToStm32Packet(
            seq=self._seq,
            t_tx_s=t_s,
            mode="wall_pos_prop",
            phase="WALL_CLIMB",
            alpha_f_ref_deg=af_b,
            alpha_r_ref_deg=ar_b,
            fn_total_ref_N=u_f * fn_def,
            f_per_rotor_ref_N=f_rot_b,
            wheel_rate_ref_rad_s=(1.0 - u) * 4.2 + u * climb_rate,
            head_cap_deg=h_cap,
            use_prop=True,
            extra={
                "theta_wall_deg": th_wall,
                "n_guard_N": n_guard,
                "bias_fn_f_N": bias_fn_f,
                "max_per_rotor_N": 34.0,
                "golden_trim": golden,
            },
        )
