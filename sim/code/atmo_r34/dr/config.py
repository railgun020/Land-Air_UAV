"""4-level reproducible Domain Randomization + isolated gust_stress configuration.

All baseline nominal physical constants (mass, motor KV/Rm/KF/KQ, battery OCV/Ah/R_int,
hotel_W, gear ratio, friction) come directly from the frozen R9/HW2 source [A-P]/[A-M].
All noise magnitudes, biases, mounting errors, latencies, drop probabilities, and DR
perturbation ranges are engineering assumptions explicitly tagged [H].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import blake2b
import math
from typing import Any

import numpy as np

from atmo_r34.scene import HW

DR_LEVELS = ("nominal", "mild", "harsh", "stress", "gust_stress")

# Source-verified [A-P] nominal values vs engineering assumptions [H]
PARAMETER_PROVENANCE: dict[str, str] = {
    "mass_nominal_kg": "[A-P] 6.2808 kg (R9 zip + HW2.json reweight)",
    "flight_r_ohm_nominal": "[A-P] 0.012 ohm (HW2.json)",
    "ground_r_ohm_nominal": "[A-P] 0.030 ohm (HW2.json)",
    "hotel_W_nominal": "[A-P] 5.0 W (HW2.json)",
    "friction_nominal": "[A-P] mu=1.0, torsion=0.005, roll=0.0001 (fields.py / scene.py)",
    "solref_nominal": "[A-P] (0.008, 1.0) (fields.py / scene.py)",
    "solimp_nominal": "[A-P] (0.9, 0.95, 0.001) (fields.py / scene.py)",
    "dr_ranges": "[H] Engineering-assumed perturbation bands for mild/harsh/stress/gust_stress",
    "hwt950_noise_bias": "[H] Assumed MEMS IMU noise/bias/mounting envelope (no datasheet calibration)",
    "encoder_servo_adc_noise": "[H] Assumed quantization, drop-pulse, and ADC measurement noise",
    "link_delay_drop": "[H] Assumed Jetson<->STM32 UART/USB-CDC latency, jitter, and packet drop rates",
    "gust_pulses": "[H] Isolated wind-gust impulse stress test (enabled ONLY in gust_stress)",
}


@dataclass(frozen=True)
class GustPulse:
    """World-frame external aerodynamic gust pulse [H] (gust_stress only)."""

    t_start_s: float
    duration_s: float
    force_world_N: tuple[float, float, float]


@dataclass(frozen=True)
class DRConfig:
    """Immutable sampled DR configuration bound to (level, scene, seed)."""

    level: str
    scene: str
    seed: int
    derived_seed: int

    # 1. Dynamics & contact parameters
    mass_scale: float = 1.0
    com_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertia_scale: float = 1.0
    mu_scale: float = 1.0
    mu_torsion_scale: float = 1.0
    solref_timeconst: float = 0.008  # [A-P]
    solref_dampratio: float = 1.0  # [A-P]
    solimp_dmin: float = 0.9  # [A-P]
    solimp_dmax: float = 0.95  # [A-P]
    solimp_width: float = 0.001  # [A-P]
    thrust_scale: float = 1.0
    motor_thrust_scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    wheel_torque_scale: float = 1.0
    wheel_mismatch: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    servo_lag_s: float = 0.0  # [H] 1st-order servo lag (0 = native actuator only)
    servo_torque_scale: float = 1.0

    # 2. Dual 4S electrical parameters
    flight_soc: float = float(HW["variables"]["flight_soc"])  # [A-P]
    ground_soc: float = float(HW["variables"]["ground_soc"])  # [A-P]
    flight_r_ohm: float = float(HW["variables"]["flight_r_ohm"])  # [A-P]
    ground_r_ohm: float = float(HW["variables"]["ground_r_ohm"])  # [A-P]
    hotel_W: float = float(HW["H"]["hotel_W"])  # [A-P]

    # 3. BOM sensor noise / bias / mount angle / quantization / pulse drop [H]
    sensors_enabled: bool = True
    imu_accel_noise_mps2: float = 0.0
    imu_accel_bias_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imu_gyro_noise_rads: float = 0.0
    imu_gyro_bias_rads: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imu_att_noise_deg: float = 0.0
    imu_att_bias_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imu_mount_err_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wheel_enc_noise_rads: float = 0.0
    wheel_enc_quant_rad: float = 0.0
    wheel_drop_prob: float = 0.0
    servo_pos_noise_deg: float = 0.0
    servo_pos_quant_deg: float = 0.0
    servo_pos_bias_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    prop_rpm_noise_rads: float = 0.0
    bus_v_noise_V: float = 0.0
    bus_v_bias_V: tuple[float, float] = (0.0, 0.0)
    bus_i_noise_A: float = 0.0
    bus_i_bias_A: tuple[float, float] = (0.0, 0.0)
    odom_pos_noise_m: float = 0.0
    odom_vel_noise_mps: float = 0.0
    odom_rate_hz: float = 20.0  # [H]
    baro_noise_m: float = 0.0

    # 4. Compute / link latency, jitter, packet drop [H]
    jetson_hz: int = 50  # [H] 25..50 Hz divisor of 1200 Hz
    stm32_hz: int = 300  # [H] 300 or 400 Hz divisor of 1200 Hz
    j2s_delay_ms_min: float = 4.0  # [H]
    j2s_delay_ms_max: float = 8.0  # [H]
    s2j_delay_ms_min: float = 4.0  # [H]
    s2j_delay_ms_max: float = 8.0  # [H]
    j2s_drop_prob: float = 0.0  # [H]
    s2j_drop_prob: float = 0.0  # [H]
    burst_drop_prob: float = 0.0  # [H] probability to enter/continue burst drop

    # 5. Initial pose & slope perturbations [H]
    theta_jitter_deg: float = 0.0
    init_along_jitter_m: float = 0.0
    init_y_jitter_m: float = 0.0
    init_yaw_jitter_deg: float = 0.0
    init_alpha_jitter_deg: float = 0.0
    init_prop_jitter_frac: float = 0.0

    # 6. Isolated wind gust pulses (ONLY enabled in gust_stress) [H]
    gust_enabled: bool = False
    gust_pulses: tuple[GustPulse, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def gust_force_at(self, t_s: float) -> np.ndarray:
        """Return world-frame aerodynamic gust force [N] at time t_s (zero unless gust_stress)."""
        if not self.gust_enabled or not self.gust_pulses:
            return np.zeros(3, dtype=float)
        f = np.zeros(3, dtype=float)
        for p in self.gust_pulses:
            if p.t_start_s <= t_s < p.t_start_s + p.duration_s:
                # Half-sine smooth envelope to avoid unphysical infinite-jerk steps
                u = (t_s - p.t_start_s) / max(1e-6, p.duration_s)
                f += math.sin(math.pi * u) * np.asarray(p.force_world_N, dtype=float)
        return f


def _derive_seed(level: str, scene: str, seed: int) -> int:
    digest = blake2b(f"r34-dr|{level}|{scene}|{int(seed)}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def sample_dr_params(
    level: str,
    seed: int = 0,
    scene: str = "wall",
    *,
    jetson_hz: int = 50,
    stm32_hz: int = 300,
) -> DRConfig:
    """Sample a reproducible DRConfig for (level, scene, seed).

    Note: gust_stress inherits harsh physics/sensor/link perturbations and enables
    isolated half-sine external gust pulses ONLY in that group.
    """
    if level not in DR_LEVELS:
        raise ValueError(f"Unknown DR level {level!r}, expected one of {DR_LEVELS}")
    if stm32_hz not in (300, 400):
        raise ValueError(f"stm32_hz must be 300 or 400, got {stm32_hz}")
    if 1200 % int(jetson_hz) != 0 or not (20 <= int(jetson_hz) <= 60):
        raise ValueError(f"jetson_hz must evenly divide 1200 and be in [20, 60], got {jetson_hz}")

    dseed = _derive_seed(level, scene, seed)
    rng = np.random.default_rng(dseed)

    # Nominal SIL baseline: HW2 exact physics + representative HWT950/BOM sensor noise [H] + nominal link delay [H]
    if level == "nominal":
        return DRConfig(
            level=level,
            scene=scene,
            seed=int(seed),
            derived_seed=dseed,
            sensors_enabled=True,
            imu_accel_noise_mps2=0.05,  # [H] ~5 mg RMS per sample at 300 Hz
            imu_gyro_noise_rads=0.002,  # [H] ~0.11 deg/s RMS
            imu_att_noise_deg=0.08,  # [H] HWT950 dynamic attitude RMS
            wheel_enc_noise_rads=0.02,  # [H]
            wheel_enc_quant_rad=2.0 * math.pi / (13.0 * 4.0 * 8.6667),  # [H] ~13 PPR*4*G
            servo_pos_noise_deg=0.10,  # [H] STS 12-bit ~0.088 deg/count
            servo_pos_quant_deg=0.088,  # [H] 360/4096 deg
            prop_rpm_noise_rads=5.0,  # [H]
            bus_v_noise_V=0.02,  # [H]
            bus_i_noise_A=0.10,  # [H]
            odom_pos_noise_m=0.01,  # [H]
            odom_vel_noise_mps=0.02,  # [H]
            odom_rate_hz=20.0,  # [H]
            baro_noise_m=0.05,  # [H] MS5611 relative altitude noise
            jetson_hz=int(jetson_hz),
            stm32_hz=int(stm32_hz),
            j2s_delay_ms_min=4.0,  # [H]
            j2s_delay_ms_max=6.0,  # [H]
            s2j_delay_ms_min=4.0,  # [H]
            s2j_delay_ms_max=6.0,  # [H]
            j2s_drop_prob=0.0,
            s2j_drop_prob=0.0,
            burst_drop_prob=0.0,
            gust_enabled=False,
        )

    # Profile table [H]: (mild, harsh, stress)
    bands = {
        "mild": dict(
            mass=(0.97, 1.03),
            com=0.008,
            inertia=(0.95, 1.05),
            mu=(0.90, 1.08),
            mu_t=(0.90, 1.10),
            solref_t=(0.006, 0.012),
            solref_d=(0.90, 1.15),
            solimp_w=(0.0008, 0.0018),
            thrust_g=(0.96, 1.04),
            motor_mm=0.03,
            wheel_ts=(0.95, 1.05),
            wheel_mm=0.03,
            servo_lag=(0.005, 0.020),
            servo_ts=(0.94, 1.04),
            soc_f=(0.85, 1.00),
            soc_g=(0.80, 1.00),
            r_f=(0.012, 0.016),
            r_g=(0.030, 0.042),
            hotel=(4.5, 6.0),
            acc_n=0.08, acc_b=0.06,
            gyr_n=0.004, gyr_b=0.003,
            att_n=0.15, att_b=0.20, mnt=0.35,
            enc_n=0.04, enc_dp=0.005,
            srv_n=0.18, srv_b=0.20,
            rpm_n=8.0,
            bv_n=0.04, bv_b=0.05, bi_n=0.20, bi_b=0.15,
            op_n=0.02, ov_n=0.03, baro_n=0.08,
            j2s_d=(4.0, 10.0), s2j_d=(4.0, 10.0),
            dp=0.01, burst=0.0,
            th_jit=0.3, along_jit=0.02, y_jit=0.02, yaw_jit=0.4, alpha_jit=0.3, prop_jit=0.02,
        ),
        "harsh": dict(
            mass=(0.93, 1.08),
            com=0.016,
            inertia=(0.88, 1.15),
            mu=(0.78, 1.12),
            mu_t=(0.80, 1.20),
            solref_t=(0.006, 0.020),
            solref_d=(0.80, 1.30),
            solimp_w=(0.0008, 0.0035),
            thrust_g=(0.91, 1.06),
            motor_mm=0.06,
            wheel_ts=(0.88, 1.06),
            wheel_mm=0.06,
            servo_lag=(0.015, 0.045),
            servo_ts=(0.86, 1.03),
            soc_f=(0.55, 0.95),
            soc_g=(0.55, 0.95),
            r_f=(0.012, 0.022),
            r_g=(0.030, 0.055),
            hotel=(5.0, 7.5),
            acc_n=0.15, acc_b=0.14,
            gyr_n=0.008, gyr_b=0.006,
            att_n=0.30, att_b=0.45, mnt=0.70,
            enc_n=0.08, enc_dp=0.02,
            srv_n=0.30, srv_b=0.40,
            rpm_n=15.0,
            bv_n=0.07, bv_b=0.10, bi_n=0.35, bi_b=0.30,
            op_n=0.04, ov_n=0.05, baro_n=0.15,
            j2s_d=(6.0, 16.0), s2j_d=(6.0, 16.0),
            dp=0.04, burst=0.15,
            th_jit=0.7, along_jit=0.04, y_jit=0.05, yaw_jit=0.8, alpha_jit=0.7, prop_jit=0.05,
        ),
        "stress": dict(
            mass=(0.88, 1.15),
            com=0.025,
            inertia=(0.80, 1.25),
            mu=(0.68, 1.15),
            mu_t=(0.70, 1.30),
            solref_t=(0.005, 0.030),
            solref_d=(0.70, 1.45),
            solimp_w=(0.0008, 0.0055),
            thrust_g=(0.85, 1.08),
            motor_mm=0.09,
            wheel_ts=(0.80, 1.05),
            wheel_mm=0.09,
            servo_lag=(0.025, 0.070),
            servo_ts=(0.78, 1.02),
            soc_f=(0.35, 0.85),
            soc_g=(0.35, 0.85),
            r_f=(0.015, 0.028),
            r_g=(0.035, 0.070),
            hotel=(5.5, 9.0),
            acc_n=0.25, acc_b=0.25,
            gyr_n=0.015, gyr_b=0.010,
            att_n=0.55, att_b=0.80, mnt=1.20,
            enc_n=0.12, enc_dp=0.04,
            srv_n=0.50, srv_b=0.70,
            rpm_n=25.0,
            bv_n=0.10, bv_b=0.15, bi_n=0.55, bi_b=0.45,
            op_n=0.06, ov_n=0.08, baro_n=0.25,
            j2s_d=(8.0, 20.0), s2j_d=(8.0, 20.0),
            dp=0.08, burst=0.35,
            th_jit=1.0, along_jit=0.06, y_jit=0.08, yaw_jit=1.4, alpha_jit=1.0, prop_jit=0.08,
        ),
    }

    base_key = "harsh" if level == "gust_stress" else level
    b = bands[base_key]

    def uni(lo_hi: tuple[float, float]) -> float:
        return float(rng.uniform(lo_hi[0], lo_hi[1]))

    def sym3(mag: float) -> tuple[float, float, float]:
        v = rng.uniform(-mag, mag, size=3)
        return (float(v[0]), float(v[1]), float(v[2]))

    def mm4(mag: float) -> tuple[float, float, float, float]:
        v = np.clip(1.0 + rng.uniform(-mag, mag, size=4), 0.75, 1.25)
        return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))

    # Gust pulses: ONLY enabled in gust_stress! Zero force in all other 4 levels.
    gust_enabled = level == "gust_stress"
    pulses: tuple[GustPulse, ...] = ()
    if gust_enabled:
        n_pulses = 3
        pulse_list: list[GustPulse] = []
        t_centers = [2.5, 5.5, 8.5]
        for tc in t_centers:
            t0 = float(np.clip(tc + rng.uniform(-0.6, 0.6), 1.0, 12.0))
            dur = float(rng.uniform(0.35, 0.85))
            # Headwind/sidewind gust pulses (~4..10 N peak, ~6.5%..16% of robot weight) [H]
            fx = float(rng.uniform(-9.0, 4.0))
            fy = float(rng.choice([-1.0, 1.0]) * rng.uniform(3.5, 8.5))
            fz = float(rng.uniform(-3.0, 4.5))
            pulse_list.append(GustPulse(t_start_s=t0, duration_s=dur, force_world_N=(fx, fy, fz)))
        pulses = tuple(pulse_list)

    return DRConfig(
        level=level,
        scene=scene,
        seed=int(seed),
        derived_seed=dseed,
        mass_scale=uni(b["mass"]),
        com_offset_m=sym3(b["com"]),
        inertia_scale=uni(b["inertia"]),
        mu_scale=uni(b["mu"]),
        mu_torsion_scale=uni(b["mu_t"]),
        solref_timeconst=uni(b["solref_t"]),
        solref_dampratio=uni(b["solref_d"]),
        solimp_dmin=float(np.clip(0.9 + rng.uniform(-0.08, 0.04), 0.75, 0.96)),
        solimp_dmax=float(np.clip(0.95 + rng.uniform(-0.03, 0.03), 0.88, 0.99)),
        solimp_width=uni(b["solimp_w"]),
        thrust_scale=uni(b["thrust_g"]),
        motor_thrust_scale=mm4(b["motor_mm"]),
        wheel_torque_scale=uni(b["wheel_ts"]),
        wheel_mismatch=mm4(b["wheel_mm"]),
        servo_lag_s=uni(b["servo_lag"]),
        servo_torque_scale=uni(b["servo_ts"]),
        flight_soc=uni(b["soc_f"]),
        ground_soc=uni(b["soc_g"]),
        flight_r_ohm=uni(b["r_f"]),
        ground_r_ohm=uni(b["r_g"]),
        hotel_W=uni(b["hotel"]),
        sensors_enabled=True,
        imu_accel_noise_mps2=b["acc_n"],
        imu_accel_bias_mps2=sym3(b["acc_b"]),
        imu_gyro_noise_rads=b["gyr_n"],
        imu_gyro_bias_rads=sym3(b["gyr_b"]),
        imu_att_noise_deg=b["att_n"],
        imu_att_bias_deg=sym3(b["att_b"]),
        imu_mount_err_deg=sym3(b["mnt"]),
        wheel_enc_noise_rads=b["enc_n"],
        wheel_enc_quant_rad=2.0 * math.pi / (13.0 * 4.0 * 8.6667),
        wheel_drop_prob=b["enc_dp"],
        servo_pos_noise_deg=b["srv_n"],
        servo_pos_quant_deg=0.088,
        servo_pos_bias_deg=tuple(float(x) for x in rng.uniform(-b["srv_b"], b["srv_b"], size=4)),
        prop_rpm_noise_rads=b["rpm_n"],
        bus_v_noise_V=b["bv_n"],
        bus_v_bias_V=(float(rng.uniform(-b["bv_b"], b["bv_b"])), float(rng.uniform(-b["bv_b"], b["bv_b"]))),
        bus_i_noise_A=b["bi_n"],
        bus_i_bias_A=(float(rng.uniform(-b["bi_b"], b["bi_b"])), float(rng.uniform(-b["bi_b"], b["bi_b"]))),
        odom_pos_noise_m=b["op_n"],
        odom_vel_noise_mps=b["ov_n"],
        odom_rate_hz=20.0,
        baro_noise_m=b["baro_n"],
        jetson_hz=int(jetson_hz),
        stm32_hz=int(stm32_hz),
        j2s_delay_ms_min=b["j2s_d"][0],
        j2s_delay_ms_max=b["j2s_d"][1],
        s2j_delay_ms_min=b["s2j_d"][0],
        s2j_delay_ms_max=b["s2j_d"][1],
        j2s_drop_prob=b["dp"],
        s2j_drop_prob=b["dp"],
        burst_drop_prob=b["burst"],
        theta_jitter_deg=float(rng.uniform(-b["th_jit"], b["th_jit"])),
        init_along_jitter_m=float(rng.uniform(-b["along_jit"], b["along_jit"])),
        init_y_jitter_m=float(rng.uniform(-b["y_jit"], b["y_jit"])),
        init_yaw_jitter_deg=float(rng.uniform(-b["yaw_jit"], b["yaw_jit"])),
        init_alpha_jitter_deg=float(rng.uniform(-b["alpha_jit"], b["alpha_jit"])),
        init_prop_jitter_frac=float(rng.uniform(-b["prop_jit"], b["prop_jit"])),
        gust_enabled=gust_enabled,
        gust_pulses=pulses,
    )
