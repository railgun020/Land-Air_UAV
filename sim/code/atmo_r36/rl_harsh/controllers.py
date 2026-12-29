"""Truth-free controllers for R36 Track B harsh-disturbance anti-chattering study.

Strictly read-only over `atmo_r35/`:
  - `SmoothBusStm32`: subclasses `atmo_r35.avionics.stm32_node.Stm32InnerLoopNode`
    and replaces the discontinuous 12.8 V -> 0.45x voltage cliff with a continuous
    bus-aware motor current slew limit (`i_cap`), plus reads optional bounded RL
    inner-loop modulation fields from `JetsonToStm32Packet.extra` (`rl_i_cap_A`,
    `rl_yaw_mz_scale`). Zero ground-truth access.
  - `HysteresisJetsonNode`: truth-free outer-loop mission FSM that fixes R35's
    1-tick `SLOPE_ASSIST -> GROUND_CRUISE` fallback chattering bug, enforces
    minimum mode dwell times and hysteresis, adds corridor yaw tracking, and
    optionally applies bounded residual actions emitted by a 10 Hz RL policy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from atmo_r11.hw2.physics import FRONT, KT, KQ, SIDE, SPIN
from atmo_r35.avionics.jetson_node import (
    JetsonOuterLoopNode,
    TERRAIN_PLANS,
    WHEEL_RADIUS_M,
)
from atmo_r35.avionics.link import (
    JetsonToStm32Packet,
    Stm32ToJetsonPacket,
    WatchdogState,
)
from atmo_r35.avionics.sensors import AvionicsSensorFrame, assert_no_truth_leak
from atmo_r35.avionics.stm32_node import (
    GRAVITY_MPS2,
    NOMINAL_MASS_KG,
    PROP_MAX_RAD_S,
    Stm32InnerLoopNode,
    WHEEL_MAX_RAD_S,
    _thrust_to_prop_cmd,
)

# Neutral action dict when running pure `smoothbus_fsm` / `hysteresis_tuned`
NEUTRAL_RESIDUAL: dict[str, float] = {
    "yaw_ref_offset_rad": 0.0,
    "vx_scale": 1.0,
    "h_ref_offset_m": 0.0,
    "vz_ref_offset_mps": 0.0,
    "i_cap_A": 56.0,
    "mode_bias": 0.0,
}


class SmoothBusStm32(Stm32InnerLoopNode):
    """300 Hz truth-free STM32 inner loop without the 12.8 V cliff limit cycle.

    Physical safety & fairness guarantees:
      - Enforces the exact same motor/ESC current limits (<= 64 A rev / <= 72 A pos).
      - Uses ONLY `sensor.flight_V`, `sensor.prop_rad_s`, and command packets.
      - Replaces the discontinuous 12.8 V -> 0.45x thrust cut with a smooth
        current slew limit so rotors spin up stably past back-EMF knee without
        slamming the 4S pack down to 9.9 V and stalling at alpha=36 deg.
      - Optional bounded RL modulation keys in `cmd.extra`:
          * `rl_i_cap_A` (clipped [38.0, 68.0])
          * `rl_yaw_mz_scale` (clipped [0.65, 1.85])
    """

    def __init__(self, *args, default_i_cap_A: float = 56.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_i_cap_A = float(default_i_cap_A)
        self._active_i_cap_A = float(default_i_cap_A)
        self._active_yaw_mz_scale = 1.0

    def step(
        self,
        sensor: AvionicsSensorFrame,
        cmd: JetsonToStm32Packet | None,
        wd: WatchdogState,
        age_s: float,
    ):
        if cmd is not None and cmd.extra:
            self._active_i_cap_A = float(
                np.clip(cmd.extra.get("rl_i_cap_A", self.default_i_cap_A), 38.0, 68.0)
            )
            self._active_yaw_mz_scale = float(
                np.clip(cmd.extra.get("rl_yaw_mz_scale", 1.0), 0.65, 1.85)
            )
        else:
            self._active_i_cap_A = self.default_i_cap_A
            self._active_yaw_mz_scale = 1.0
        return super().step(sensor, cmd, wd, age_s)

    def _current_and_voltage_guard(
        self,
        f_cmd: np.ndarray,
        prop_meas: np.ndarray,
        flight_V: float,
        allow_rev: bool,
    ) -> np.ndarray:
        base_cap = min(self.i_safe_A, self._active_i_cap_A)
        # Smooth continuous droop below 12.2 V (no 0.45x cliff at 12.8 V)
        if flight_V > 1.0 and flight_V < 12.4:
            # Linear ramp from 40 A @ 10.6 V to base_cap @ 12.4 V
            t = float(np.clip((flight_V - 10.6) / 1.8, 0.0, 1.0))
            i_cap = min(base_cap, 40.0 + t * (base_cap - 40.0))
        else:
            i_cap = base_cap

        w_req = _thrust_to_prop_cmd(f_cmd, eta_rev=self.eta_rev, allow_reverse=allow_rev)
        idle_A = np.minimum(2.0, np.abs(prop_meas) / 460.0)
        dw_up = np.maximum(20.0, (i_cap - idle_A) * KT / 0.009)
        if allow_rev:
            return np.clip(
                w_req,
                np.maximum(-PROP_MAX_RAD_S, prop_meas - dw_up),
                np.minimum(PROP_MAX_RAD_S, prop_meas + dw_up),
            )
        return np.clip(
            w_req,
            np.maximum(0.0, prop_meas - 250.0),
            np.minimum(PROP_MAX_RAD_S, prop_meas + dw_up),
        )

    def _est_max_rotor_force_N(self, prop_meas: np.ndarray, flight_V: float) -> float:
        # Smooth headroom reservation so collective thrust leaves differential margin
        if flight_V <= 1.0:
            return 30.0
        if flight_V < 11.4:
            return 26.0
        return 30.0

    def _air_control(
        self,
        cmd: JetsonToStm32Packet,
        sensor: AvionicsSensorFrame,
        g_f: np.ndarray,
        roll: float,
        pitch: float,
        yaw: float,
        tilt_meas: np.ndarray,
        prop_meas: np.ndarray,
        mode: str,
        in_hold: bool,
    ):
        """300 Hz truth-free flight inner loop with SmoothBus yaw-authority modulation."""
        deploy = mode == "air_land"
        cur_alpha_deg = float(np.mean(tilt_meas))
        tilt_rate = 106.0 if deploy else (58.0 if cur_alpha_deg > 58.0 else 100.0)
        target_alpha = 90.0 if deploy else 0.0
        h_est = float(sensor.odom_pos_m[2] - float(cmd.extra.get("z0_ref_m", 0.0)))
        tk_elapsed = float(cmd.extra.get("takeoff_elapsed_s", 0.0))

        if in_hold:
            if not deploy and h_est >= 0.09:
                tilt_out = self._slew_tilt(np.zeros(4), 65.0)
            elif deploy and abs(roll) < 0.31 and abs(pitch) < 0.31:
                tilt_out = self._slew_tilt(np.full(4, 90.0), 55.0)
            elif not deploy:
                tilt_out = self._slew_tilt(np.full(4, 36.0), 40.0)
            else:
                tilt_out = self._slew_tilt(np.zeros(4), 50.0)
        elif not deploy and float(np.mean(tilt_meas)) <= 36.0 and h_est < 0.09:
            tilt_out = self._tilt_state.copy()
        elif deploy and (abs(roll) > 0.28 or abs(pitch) > 0.28) and h_est > 0.14:
            tilt_out = self._slew_tilt(np.zeros(4), 55.0)
        else:
            tilt_out = self._slew_tilt(np.full(4, target_alpha), tilt_rate)

        angle = float(np.mean(np.deg2rad(tilt_meas)))
        wx, wy, wz = float(g_f[0]), float(g_f[1]), float(g_f[2])

        vx_w = float(cmd.extra.get("vx_ref_mps", 0.0))
        if deploy and angle > 1.2:
            wheel_out = np.clip([vx_w / WHEEL_RADIUS_M] * 4, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        elif not deploy and angle > 0.55 and tk_elapsed > 0.6 and h_est < 0.09:
            wheel_out = np.full(4, 2.5, dtype=float)
        else:
            wheel_out = np.zeros(4, dtype=float)

        from atmo_r35.avionics.stm32_node import ActuatorCmd

        if deploy and angle > 1.23 and (h_est < 0.18 or (abs(roll) < 0.20 and abs(pitch) < 0.20)):
            self._air_zint = 0.0
            self._air_yaw_int = 0.0
            self._air_yawref = None
            self._air_cross = 0.0
            self._prev_f.fill(0.0)
            return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=wheel_out.tolist(), prop_rad_s=[0.0] * 4)

        if not deploy and angle > 1.02:
            self._air_zint = 0.0
            self._air_yaw_int = 0.0
            self._air_yawref = yaw
            self._air_cross = 0.0
            self._prev_f.fill(0.0)
            return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=wheel_out.tolist(), prop_rad_s=[0.0] * 4)

        vz_est = float(sensor.odom_vel_mps[2])
        vx_est = float(sensor.odom_vel_mps[0])
        vy_est = float(sensor.odom_vel_mps[1])
        h_ref = float(cmd.extra.get("height_ref_m", 0.85))
        vz_ff = float(min(0.65, float(cmd.extra.get("vz_ref_mps", 0.0))))
        y_err = float(cmd.extra.get("y_ref_m", 0.0)) - float(sensor.odom_pos_m[1])

        vref = float(np.clip(1.55 * (h_ref - h_est) + vz_ff, -0.9, 1.35))
        if deploy:
            vref = float(np.clip(vz_ff if vz_ff < -0.1 else -0.37, -0.60, -0.22))
        err_vz = vref - vz_est
        if angle < 0.40:
            self._air_zint = float(np.clip(self._air_zint + err_vz * self.dt, -0.9, 0.9))

        az = GRAVITY_MPS2 + float(np.clip(4.0 * err_vz + 1.8 * self._air_zint, -5.0, 5.2))
        if not deploy and 0.40 < angle <= 1.02:
            az = float(np.clip(az, GRAVITY_MPS2, GRAVITY_MPS2 + 3.8))

        thrust = NOMINAL_MASS_KG * az / (4.0 * max(0.52, math.cos(angle) * math.cos(roll) * math.cos(pitch)))
        if not deploy and angle > 0.86:
            thrust *= float(np.clip((1.02 - angle) / 0.16, 0.30, 1.0))
        if deploy:
            thrust = min(thrust, 26.0)

        if self._air_yawref is None:
            self._air_yawref = float(cmd.yaw_ref_rad)
        yaw_ref = float(cmd.yaw_ref_rad)
        yaw_err = math.atan2(math.sin(yaw_ref - yaw), math.cos(yaw_ref - yaw))

        abs_yerr_deg = math.degrees(abs(yaw_err))
        if mode == "air_cruise":
            if abs_yerr_deg >= 20.0:
                vx_scale = 0.0
            elif abs_yerr_deg <= 10.0:
                vx_scale = 1.0
            else:
                vx_scale = (20.0 - abs_yerr_deg) / 10.0
            vx_w_ref = vx_w * vx_scale
        else:
            vx_w_ref = vx_w * (0.2 if abs_yerr_deg > 18.0 else 1.0)

        vy_w_ref = float(np.clip(1.25 * y_err, -0.75, 0.75))
        ex_w = vx_w_ref - vx_est
        ey_w = vy_w_ref - vy_est
        cy, sy = math.cos(yaw), math.sin(yaw)
        ex_b = cy * ex_w + sy * ey_w
        ey_b = -sy * ex_w + cy * ey_w

        drift = -ey_b
        if angle < 0.35:
            self._air_cross = float(np.clip(self._air_cross + drift * self.dt, -0.8, 0.8))

        rref = float(np.clip(0.26 * drift + 0.12 * self._air_cross, -0.32, 0.32))
        pref = float(np.clip(0.20 * ex_b, -0.32, 0.32))
        if angle > 0.35:
            rref *= 0.10
            pref *= 0.10

        mx = 35.0 * (rref - roll) - 6.0 * wx
        my = 65.0 * (pref - pitch) - 11.0 * wy

        if angle < 0.30:
            self._air_yaw_int = float(np.clip(self._air_yaw_int + yaw_err * self.dt, -0.35, 0.35))
        else:
            self._air_yaw_int *= max(0.0, 1.0 - 2.0 * self.dt)

        ys = float(self._active_yaw_mz_scale)
        mzlim = (0.85 if angle < 0.20 else 0.65) * max(1.0, min(1.5, ys))
        mz = float(np.clip(ys * (12.0 * yaw_err + 1.5 * self._air_yaw_int - 4.5 * wz), -mzlim, mzlim))

        yaw_arm = 0.32 * math.sin(angle) - KQ * math.cos(angle)
        eps_arm = 0.018
        yaw_mix_raw = (mz / 4.0) * yaw_arm / (yaw_arm * yaw_arm + eps_arm * eps_arm)
        yaw_mix_lim = (5.5 if angle < 0.25 else 4.2) * max(1.0, min(1.4, ys))
        yaw_mix = float(np.clip(yaw_mix_raw, -yaw_mix_lim, yaw_mix_lim))

        gain = max(0.30, math.cos(angle))
        delta = np.clip(
            SIDE * mx / (4.0 * 0.30 * gain) - FRONT * my / (4.0 * 0.325 * gain) + SPIN * yaw_mix,
            -9.5,
            9.5,
        )

        f_max_est = min(KT * 80.0 / KQ, self._est_max_rotor_force_N(prop_meas, sensor.flight_V))
        d_max = float(np.max(delta))
        if thrust + d_max > f_max_est:
            thrust = max(0.0, f_max_est - d_max)
        f_cmd = np.clip(thrust + delta, 0.0, f_max_est)
        self._prev_f = f_cmd.copy()
        p_cmd = self._current_and_voltage_guard(f_cmd, prop_meas, sensor.flight_V, allow_rev=False)
        return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=wheel_out.tolist(), prop_rad_s=p_cmd.tolist())


class HysteresisJetsonNode(JetsonOuterLoopNode):
    """Truth-free outer-loop FSM with anti-chattering hysteresis + optional RL residuals.

    Key fixes over R35 `JetsonOuterLoopNode`:
      1. Fixes the 1-tick `SLOPE_ASSIST -> GROUND_CRUISE` fallback bug (during
         fallback cooldown, `SLOPE_ASSIST` is actually held for `slope_hold_s`).
      2. Enforces minimum dwell times (`min_dwell_s`) and hysteresis bands before
         any mode transition.
      3. Stronger truth-free lateral corridor yaw correction during `GROUND`,
         `SLOPE_ASSIST`, and `AIR_CRUISE` (respecting `max_yaw_ref_rad`).
      4. Optional `residual` dict updated at 10 Hz by the RL policy to modulate:
         `yaw_ref_offset_rad`, `vx_scale`, `h_ref_offset_m`, `vz_ref_offset_mps`,
         `i_cap_A`, `mode_bias`.
      5. `enable_air_takeoff_timeout_fallback`: set False on `smoothbus_fsm` so a
         slow-but-climbing low-voltage takeoff isn't aborted prematurely; keep
         hysteresis fallback with long dwell (`slope_hold_s=2.4 s`) on native
         `hysteresis_tuned` ablation.
    """

    def __init__(
        self,
        *,
        scene: str,
        jetson_hz: int = 50,
        prop_mode: str = "pos_prop",
        orientation: str = "belly",
        eta_rev: float = 0.0,
        theta_wall_deg: float = 8.0,
        ground_start: bool = True,
        min_dwell_s: float = 0.45,
        slope_hold_s: float = 2.40,
        takeoff_timeout_s: float = 4.50,
        max_takeoff_retries: int = 2,
        enable_fallback_loop_guard: bool = True,
        use_smooth_bus_extras: bool = False,
        lat_yaw_kp: float = 0.85,
        lat_yaw_cap_rad: float = 0.35,
        takeoff_yaw_clamp_rad: float = 0.10,
        air_yaw_slew_rps: float = 0.65,
        **kwargs,
    ):
        self.min_dwell_s = float(min_dwell_s)
        self.slope_hold_s = float(slope_hold_s)
        self.takeoff_timeout_s = float(takeoff_timeout_s)
        self.max_takeoff_retries = int(max_takeoff_retries)
        self.enable_fallback_loop_guard = bool(enable_fallback_loop_guard)
        self.use_smooth_bus_extras = bool(use_smooth_bus_extras)
        self.lat_yaw_kp = float(lat_yaw_kp)
        self.lat_yaw_cap_rad = float(lat_yaw_cap_rad)
        self.takeoff_yaw_clamp_rad = float(takeoff_yaw_clamp_rad)
        self.air_yaw_slew_rps = float(air_yaw_slew_rps)
        self._residual: dict[str, float] = dict(NEUTRAL_RESIDUAL)
        super().__init__(
            scene=scene,
            jetson_hz=jetson_hz,
            prop_mode=prop_mode,
            orientation=orientation,
            eta_rev=eta_rev,
            theta_wall_deg=theta_wall_deg,
            ground_start=ground_start,
            **kwargs,
        )

    def reset(self) -> None:
        super().reset()
        self._state_enter_t = 0.0
        self._takeoff_retries = 0
        self._slope_hold_until = -1.0
        self._last_phase_out = "INIT_CALIB"
        self.mode_switches = 0
        self._residual = dict(NEUTRAL_RESIDUAL)
        self._air_prepare_cooldown_until = -1.0

    def set_residual(self, residual: dict[str, float] | None) -> None:
        if residual is None:
            self._residual = dict(NEUTRAL_RESIDUAL)
        else:
            out = dict(NEUTRAL_RESIDUAL)
            out.update({k: float(v) for k, v in residual.items()})
            self._residual = out

    @property
    def dwell_s(self) -> float:
        return max(0.0, self._last_t_s - self._state_enter_t) if hasattr(self, "_last_t_s") else 0.0

    def _enter_state(self, new_state: str, t_s: float) -> None:
        if new_state != self._air_state:
            self._air_state = new_state
            self._state_enter_t = float(t_s)

    def step(self, t_s: float, telem: Stm32ToJetsonPacket | None) -> JetsonToStm32Packet:
        self._last_t_s = float(t_s)
        pkt = super().step(t_s, telem)
        if pkt.phase != self._last_phase_out:
            # Exclude initial INIT_CALIB -> GROUND_CRUISE only if desired? No, keep exact same
            # definition as R35 obstacle_matrix.json: len(mode_history) - 1
            self.mode_switches += 1
            self._last_phase_out = pkt.phase
        return pkt

    def _step_terrain(self, t_s: float, telem: Stm32ToJetsonPacket) -> JetsonToStm32Packet:
        s = telem.sensor
        plan = self._get_plan()
        strategy = self.force_terrain_strategy or plan["strategy"]
        res = self._residual

        yaw_off = float(np.clip(res["yaw_ref_offset_rad"], -0.38, 0.38))
        vx_scale = float(np.clip(res["vx_scale"], 0.55, 1.40))
        h_off = float(np.clip(res["h_ref_offset_m"], -0.30, 0.55))
        vz_off = float(np.clip(res["vz_ref_offset_mps"], -0.22, 0.32))
        i_cap = float(np.clip(res["i_cap_A"], 38.0, 68.0))
        mode_bias = float(np.clip(res["mode_bias"], -1.0, 1.0))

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
        v_gnd = float(plan.get("v_ground_mps", 0.75)) * (vx_scale if self._air_state in ("GROUND", "SLOPE", "STEP_HOP", "ASYM_MORPH") else 1.0)
        v_gnd = float(np.clip(v_gnd, 0.35, 0.95))
        v_air = float(np.clip(float(plan.get("v_air_mps", 0.95)) * vx_scale, 0.45, 1.45))
        h_ref = float(np.clip(float(plan.get("h_cruise_m", 0.90)) + h_off, 0.55, 1.85))
        air_x0 = plan.get("air_x_start")
        air_x1 = float(plan.get("air_x_end", 6.5))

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

        if strategy == "wall_approach" and self._obs_done:
            return self._step_wall_approach_tail(t_s, telem, plan)

        # Truth-free stall / steep / drop accumulators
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

        dwell = max(0.0, t_s - self._state_enter_t)
        can_leave_gnd = dwell >= self.min_dwell_s or t_s < 0.65
        can_takeoff = (
            (t_s >= self._fallback_cooldown_until)
            and (t_s >= self._slope_hold_until)
            and (t_s >= self._air_prepare_cooldown_until)
            and ((not self.enable_fallback_loop_guard) or (self._takeoff_retries < self.max_takeoff_retries))
        )

        # RL mode gate bias: negative strongly inhibits entering air_prep early; positive slightly advances x0
        x0_eff = (air_x0 - 0.35 * max(0.0, mode_bias)) if air_x0 is not None else None
        rl_inhibit_takeoff = mode_bias < -0.55 and x < (air_x0 + 0.55 if air_x0 is not None else air_x1)

        if self._air_state in ("GROUND", "SLOPE", "STEP_HOP", "ASYM_MORPH"):
            need_air_zone = (
                can_takeoff
                and can_leave_gnd
                and (not rl_inhibit_takeoff)
                and strategy in ("air_assist", "mixed", "ground_pulse_or_air", "wall_approach")
                and x0_eff is not None
                and x0_eff <= x < air_x1 - 0.2
                and (not self._obs_done)
            )
            if strategy == "ground_only":
                need_air_zone = False
            need_air_fb = (
                can_takeoff
                and can_leave_gnd
                and (not rl_inhibit_takeoff)
                and self.enable_terrain_air_fallback
                and strategy not in ("ground_only", "asym_morph")
                and (self._stall_t > 0.70 or self._steep_t > 0.55 or self._drop_t > 0.12)
                and x < air_x1 - 0.2
            )

            # Fix 1: Respect active SLOPE_ASSIST hold window after aborted takeoff!
            if self._air_state == "SLOPE" and t_s < self._slope_hold_until:
                pass
            elif need_air_zone or need_air_fb:
                self._enter_state("AIR_PREP", t_s)
                self._air_prep_t = t_s
                self._stall_t = 0.0
                self._steep_t = 0.0
                self._drop_t = 0.0
            elif strategy == "step_hop_assist" and float(plan.get("step_x_start", 1.3)) <= x < float(plan.get("step_x_end", 3.0)):
                if self._air_state != "STEP_HOP" and can_leave_gnd:
                    self._enter_state("STEP_HOP", t_s)
            elif strategy == "asym_morph" and (
                float(plan.get("morph_x_start", 1.4)) <= x < float(plan.get("morph_x_end", 6.8))
                or abs(roll_deg) > 4.5
                or abs(float(s.imu_gyro_b[0])) > 0.55
            ):
                if self._air_state != "ASYM_MORPH" and can_leave_gnd:
                    self._enter_state("ASYM_MORPH", t_s)
            elif strategy == "rocky_slope" and 1.35 <= x < air_x1 - 0.2:
                if self._air_state != "SLOPE" and can_leave_gnd:
                    self._enter_state("SLOPE", t_s)
            elif strategy in ("slope_assist_or_air", "ground_slope", "mixed") and x < (air_x0 if air_x0 else air_x1):
                # Hysteresis band: enter SLOPE > 7.5 deg & slow; exit SLOPE < 3.0 deg & min_dwell
                if self._air_state == "SLOPE":
                    if slope_deg < 3.0 and dwell >= max(self.min_dwell_s, 0.80):
                        self._enter_state("GROUND", t_s)
                else:
                    if slope_deg > 7.5 and abs(vx) < 0.30 and can_leave_gnd:
                        self._enter_state("SLOPE", t_s)
                    elif self._air_state != "GROUND" and can_leave_gnd:
                        self._enter_state("GROUND", t_s)
            elif self._air_state != "GROUND" and can_leave_gnd and t_s >= self._slope_hold_until:
                self._enter_state("GROUND", t_s)

        elif self._air_state == "AIR_PREP":
            prep_dt = t_s - self._air_prep_t
            settled = abs(vx) < 0.22 and abs(pitch_deg) < 6.5 and abs(float(s.imu_gyro_b[1])) < 0.28
            if (prep_dt >= 0.20 and settled) or prep_dt >= 0.78:
                self._enter_state("AIR_TAKEOFF", t_s)
                self._air_takeoff_t = t_s
                self._takeoff_yaw_ref = float(np.clip(yaw_rad, -self.takeoff_yaw_clamp_rad, self.takeoff_yaw_clamp_rad))
                self._air_yaw_cmd = self._takeoff_yaw_ref

        elif self._air_state == "AIR_TAKEOFF":
            tk_dt = t_s - self._air_takeoff_t
            # Gently slew yaw target toward corridor center during takeoff too
            dyaw = 0.0 - self._air_yaw_cmd
            step_y = self.air_yaw_slew_rps * self.dt
            self._air_yaw_cmd += float(np.clip(dyaw, -step_y, step_y))

            # Promote to AIR_CRUISE once safely airborne near target height
            if (tilt_bar < 10.0 and z_rel > h_ref - 0.25) or (tk_dt > 2.8 and tilt_bar < 15.0 and z_rel > 0.18):
                self._enter_state("AIR_CRUISE", t_s)
                self._takeoff_retries = 0
            elif tk_dt > self.takeoff_timeout_s and z_rel < 0.12:
                # Hold SLOPE_ASSIST for `slope_hold_s` instead of 1-tick bounce to GROUND!
                self._takeoff_retries += 1
                self._enter_state("SLOPE", t_s)
                self._slope_hold_until = t_s + self.slope_hold_s
                self._fallback_cooldown_until = t_s + self.slope_hold_s + 0.4
                self._stall_t = 0.0

        elif self._air_state == "AIR_CRUISE":
            dyaw = 0.0 - self._air_yaw_cmd
            step_y = self.air_yaw_slew_rps * self.dt
            self._air_yaw_cmd += float(np.clip(dyaw, -step_y, step_y))
            if x >= air_x1:
                self._enter_state("AIR_LAND", t_s)
                self._air_land_t = t_s
                self._air_land_low_streak = 0

        elif self._air_state == "AIR_LAND":
            dyaw = 0.0 - self._air_yaw_cmd
            self._air_yaw_cmd += float(np.clip(dyaw, -self.air_yaw_slew_rps * self.dt, self.air_yaw_slew_rps * self.dt))
            if t_s - self._air_land_t > 0.6 and abs(vz) < 0.08 and z_rel < 0.30:
                self._air_land_low_streak += 1
            else:
                self._air_land_low_streak = 0
            if self._air_land_low_streak >= max(3, int(round(0.25 * self.jetson_hz))) or (t_s - self._air_land_t > 4.5):
                if strategy == "wall_approach":
                    self._obs_done = True
                    self._enter_state("WALL_REALIGN", t_s)
                    self._realign_streak = 0
                else:
                    self._enter_state("DONE", t_s)

        # Shared extras for SmoothBusStm32 (harmlessly ignored by native Stm32InnerLoopNode)
        rl_extra: dict[str, Any] = {}
        if self.use_smooth_bus_extras:
            rl_extra["rl_i_cap_A"] = i_cap
            # Gentle boost in yaw authority if policy shifts yaw offset heavily
            rl_extra["rl_yaw_mz_scale"] = float(np.clip(1.0 + 0.8 * abs(yaw_off), 1.0, 1.45))

        yaw_corr_gnd = float(np.clip(-self.lat_yaw_kp * y + yaw_off, -self.lat_yaw_cap_rad, self.lat_yaw_cap_rad))
        yaw_corr_air = float(np.clip(self._air_yaw_cmd + yaw_off, -0.45, 0.45))

        if self._air_state == "STEP_HOP":
            af = float(plan.get("step_af_deg", 56.0))
            ar = float(plan.get("step_ar_deg", 72.0))
            ff = float(plan.get("step_f_f_N", 14.0))
            fr = float(plan.get("step_f_r_N", 9.0))
            return JetsonToStm32Packet(
                seq=self._seq, t_tx_s=t_s, mode="step_hop", phase="STEP_HOP_ASSIST",
                alpha_f_ref_deg=af, alpha_r_ref_deg=ar, fn_total_ref_N=2.0 * (ff + fr),
                f_per_rotor_ref_N=(ff, ff, fr, fr), wheel_rate_ref_rad_s=min(5.4, v_gnd / WHEEL_RADIUS_M),
                head_cap_deg=15.0, use_prop=True, yaw_ref_rad=yaw_corr_gnd,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 80.0, **rl_extra},
            )

        if self._air_state == "ASYM_MORPH":
            af = float(plan.get("slope_af_deg", 62.0))
            ar = float(plan.get("slope_ar_deg", 62.0))
            ff = float(plan.get("slope_f_f_N", 7.0))
            fr = float(plan.get("slope_f_r_N", 7.0))
            return JetsonToStm32Packet(
                seq=self._seq, t_tx_s=t_s, mode="asym_morph", phase="ASYM_MORPH",
                alpha_f_ref_deg=af, alpha_r_ref_deg=ar, fn_total_ref_N=2.0 * (ff + fr),
                f_per_rotor_ref_N=(ff, ff, fr, fr), wheel_rate_ref_rad_s=min(5.4, v_gnd / WHEEL_RADIUS_M),
                head_cap_deg=15.0, use_prop=True, yaw_ref_rad=yaw_corr_gnd,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 42.0, **rl_extra},
            )

        if self._air_state == "SLOPE":
            af = float(plan.get("slope_af_deg", 55.0))
            ar = float(plan.get("slope_ar_deg", 68.0))
            ff = float(plan.get("slope_f_f_N", 12.0))
            fr = float(plan.get("slope_f_r_N", 18.0))
            return JetsonToStm32Packet(
                seq=self._seq, t_tx_s=t_s, mode="slope", phase="SLOPE_ASSIST",
                alpha_f_ref_deg=af, alpha_r_ref_deg=ar, fn_total_ref_N=2.0 * (ff + fr),
                f_per_rotor_ref_N=(ff, ff, fr, fr), wheel_rate_ref_rad_s=min(5.6, v_gnd / WHEEL_RADIUS_M),
                head_cap_deg=12.0, use_prop=True, yaw_ref_rad=yaw_corr_gnd,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 65.0, **rl_extra},
            )

        if self._air_state == "AIR_PREP":
            return JetsonToStm32Packet(
                seq=self._seq, t_tx_s=t_s, mode="air_prep", phase="AIR_PREP",
                alpha_f_ref_deg=90.0, alpha_r_ref_deg=90.0, fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0), wheel_rate_ref_rad_s=0.0,
                head_cap_deg=15.0, use_prop=False, yaw_ref_rad=yaw_corr_gnd,
                extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 80.0, **rl_extra},
            )

        if self._air_state == "AIR_TAKEOFF":
            tk_dt = t_s - self._air_takeoff_t
            return JetsonToStm32Packet(
                seq=self._seq, t_tx_s=t_s, mode="air_takeoff", phase="AIR_TAKEOFF",
                alpha_f_ref_deg=0.0, alpha_r_ref_deg=0.0, fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(16.0, 16.0, 16.0, 16.0), wheel_rate_ref_rad_s=0.0,
                head_cap_deg=25.0, use_prop=True, yaw_ref_rad=yaw_corr_air,
                extra={
                    "z0_ref_m": self._z0_ref,
                    "height_ref_m": h_ref,
                    "vx_ref_mps": 0.12 if z_rel > h_ref - 0.30 else 0.0,
                    "vz_ref_mps": float(np.clip(0.42 + vz_off, 0.25, 0.72)),
                    "y_ref_m": 0.0,
                    "takeoff_elapsed_s": tk_dt,
                    **rl_extra,
                },
            )

        if self._air_state == "AIR_CRUISE":
            return JetsonToStm32Packet(
                seq=self._seq, t_tx_s=t_s, mode="air_cruise", phase="AIR_CRUISE",
                alpha_f_ref_deg=0.0, alpha_r_ref_deg=0.0, fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(16.0, 16.0, 16.0, 16.0), wheel_rate_ref_rad_s=0.0,
                head_cap_deg=25.0, use_prop=True, yaw_ref_rad=yaw_corr_air,
                extra={
                    "z0_ref_m": self._z0_ref,
                    "height_ref_m": h_ref,
                    "vx_ref_mps": v_air,
                    "vz_ref_mps": 0.0,
                    "y_ref_m": 0.0,
                    **rl_extra,
                },
            )

        if self._air_state == "AIR_LAND":
            return JetsonToStm32Packet(
                seq=self._seq, t_tx_s=t_s, mode="air_land", phase="AIR_LAND",
                alpha_f_ref_deg=90.0, alpha_r_ref_deg=90.0, fn_total_ref_N=0.0,
                f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0), wheel_rate_ref_rad_s=min(5.2, v_gnd / WHEEL_RADIUS_M),
                head_cap_deg=25.0, use_prop=True, yaw_ref_rad=yaw_corr_air,
                extra={
                    "z0_ref_m": self._z0_ref,
                    "height_ref_m": 0.0,
                    "vx_ref_mps": v_gnd * 0.65,
                    "vz_ref_mps": float(np.clip(-0.37 + 0.3 * vz_off, -0.55, -0.22)),
                    "y_ref_m": 0.0,
                    **rl_extra,
                },
            )

        return JetsonToStm32Packet(
            seq=self._seq, t_tx_s=t_s, mode="ground", phase="GROUND_CRUISE",
            alpha_f_ref_deg=90.0, alpha_r_ref_deg=90.0, fn_total_ref_N=0.0,
            f_per_rotor_ref_N=(0.0, 0.0, 0.0, 0.0), wheel_rate_ref_rad_s=min(5.8, v_gnd / WHEEL_RADIUS_M),
            head_cap_deg=15.0, use_prop=False, yaw_ref_rad=yaw_corr_gnd,
            extra={"z0_ref_m": self._z0_ref, "tilt_rate_dps": 80.0, **rl_extra},
        )
