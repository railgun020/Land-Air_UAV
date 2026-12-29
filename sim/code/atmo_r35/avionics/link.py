"""Jetson Orin Nano Super (25-50 Hz) <-> Pixhawk 6C / STM32H743 (300/400 Hz) async link & watchdog.

All timing, jitter, drop-rate, and watchdog thresholds are engineering assumptions [H].
Physics stepping is fixed at 1200 Hz (DT_SUB = 1/1200 s), so STM32 and Jetson rates must
be exact integer divisors of 1200 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import heapq
import time
from typing import Any

import numpy as np

from atmo_r35.avionics.sensors import AvionicsSensorFrame, assert_no_truth_leak
from atmo_r35.dr.config import DRConfig

PHYSICS_HZ = 1200


class WatchdogState(IntEnum):
    """Three-tier communication loss protection on STM32 (aligned with sil_dr_architecture.md)."""

    OK = 0  # NORMAL: age < 60 ms [H]
    HOLD_DERATE = 1  # HOLD: 60 ms <= age < 150 ms [H]
    SAFE_HOLD = 2  # FAILSAFE: 150 ms <= age < 500 ms [H]
    E_STOP = 3  # Extended FAILSAFE / E_STOP: age >= 500 ms [H]


@dataclass(frozen=True)
class JetsonToStm32Packet:
    """High-level reference command sent from Jetson outer loop to STM32 inner loop."""

    seq: int
    t_tx_s: float
    mode: str
    phase: str
    alpha_f_ref_deg: float
    alpha_r_ref_deg: float
    fn_total_ref_N: float
    f_per_rotor_ref_N: tuple[float, float, float, float]
    wheel_rate_ref_rad_s: float
    head_cap_deg: float
    use_prop: bool
    swing_ref_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    yaw_ref_rad: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Stm32ToJetsonPacket:
    """Telemetry frame sent from STM32 inner loop back to Jetson outer loop (truth-free)."""

    seq: int
    t_tx_s: float
    sensor: AvionicsSensorFrame
    est_f_wall_N: float
    est_f_wall_vec_b: tuple[float, float, float]
    est_slip_flag: bool
    est_detach_flag: bool
    watchdog_state: int


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=float), q))


@dataclass
class LinkStats:
    """Timing, latency, packet drop, and watchdog statistics for one SIL episode."""

    jetson_hz: int
    stm32_hz: int
    j2s_sent: int = 0
    j2s_received: int = 0
    j2s_dropped: int = 0
    s2j_sent: int = 0
    s2j_received: int = 0
    s2j_dropped: int = 0
    j2s_delays_ms: list[float] = field(default_factory=list)
    s2j_delays_ms: list[float] = field(default_factory=list)
    jetson_wall_ms: list[float] = field(default_factory=list)
    stm32_wall_us: list[float] = field(default_factory=list)
    watchdog_counts: dict[str, int] = field(
        default_factory=lambda: {"OK": 0, "HOLD_DERATE": 0, "SAFE_HOLD": 0, "E_STOP": 0}
    )
    max_watchdog_state: int = 0
    watchdog_triggered: bool = False

    def summary(self) -> dict[str, Any]:
        return dict(
            jetson_hz=self.jetson_hz,
            stm32_hz=self.stm32_hz,
            j2s_sent=self.j2s_sent,
            j2s_received=self.j2s_received,
            j2s_dropped=self.j2s_dropped,
            j2s_drop_rate=self.j2s_dropped / max(1, self.j2s_sent),
            s2j_sent=self.s2j_sent,
            s2j_received=self.s2j_received,
            s2j_dropped=self.s2j_dropped,
            s2j_drop_rate=self.s2j_dropped / max(1, self.s2j_sent),
            j2s_delay_ms_p50=_pct(self.j2s_delays_ms, 50),
            j2s_delay_ms_p95=_pct(self.j2s_delays_ms, 95),
            j2s_delay_ms_max=max(self.j2s_delays_ms) if self.j2s_delays_ms else 0.0,
            s2j_delay_ms_p50=_pct(self.s2j_delays_ms, 50),
            s2j_delay_ms_p95=_pct(self.s2j_delays_ms, 95),
            s2j_delay_ms_max=max(self.s2j_delays_ms) if self.s2j_delays_ms else 0.0,
            jetson_ms_p50=_pct(self.jetson_wall_ms, 50),
            jetson_ms_p95=_pct(self.jetson_wall_ms, 95),
            jetson_ms_max=max(self.jetson_wall_ms) if self.jetson_wall_ms else 0.0,
            jetson_ticks=len(self.jetson_wall_ms),
            stm32_us_p50=_pct(self.stm32_wall_us, 50),
            stm32_us_p95=_pct(self.stm32_wall_us, 95),
            stm32_us_max=max(self.stm32_wall_us) if self.stm32_wall_us else 0.0,
            stm32_ticks=len(self.stm32_wall_us),
            watchdog_counts=dict(self.watchdog_counts),
            max_watchdog_state=self.max_watchdog_state,
            watchdog_triggered=self.watchdog_triggered,
        )


class LinkScheduler:
    """Async bidirectional UART/USB-CDC scheduler between Jetson and STM32."""

    def __init__(
        self,
        dr: DRConfig,
        *,
        wd_hold_s: float = 0.06,  # [H] sil_dr_architecture.md: NORMAL < 60 ms
        wd_safe_s: float = 0.15,  # [H] sil_dr_architecture.md: HOLD [60, 150) ms, FAILSAFE >= 150 ms
        wd_estop_s: float = 0.50,  # [H] extended FAILSAFE
        failsafe_recover_frames: int = 3,  # [H] consecutive valid packets to exit FAILSAFE
        seed_offset: int = 9001,
    ):
        if PHYSICS_HZ % dr.stm32_hz != 0:
            raise ValueError(f"stm32_hz={dr.stm32_hz} does not evenly divide {PHYSICS_HZ}")
        if PHYSICS_HZ % dr.jetson_hz != 0:
            raise ValueError(f"jetson_hz={dr.jetson_hz} does not evenly divide {PHYSICS_HZ}")

        self.dr = dr
        self.stm32_hz = int(dr.stm32_hz)
        self.jetson_hz = int(dr.jetson_hz)
        self.substeps_per_stm32 = PHYSICS_HZ // self.stm32_hz
        self.substeps_per_jetson = PHYSICS_HZ // self.jetson_hz
        self.wd_hold_s = float(wd_hold_s)
        self.wd_safe_s = float(wd_safe_s)
        self.wd_estop_s = float(wd_estop_s)
        self.failsafe_recover_frames = int(failsafe_recover_frames)

        self.rng = np.random.default_rng(dr.derived_seed + seed_offset)
        self.stats = LinkStats(jetson_hz=self.jetson_hz, stm32_hz=self.stm32_hz)

        # Priority queues of (deliver_t_s, order_id, packet)
        self._j2s_q: list[tuple[float, int, JetsonToStm32Packet]] = []
        self._s2j_q: list[tuple[float, int, Stm32ToJetsonPacket]] = []
        self._order = 0
        self._j2s_burst = False
        self._s2j_burst = False

        # ZOH state & monotonic seq / recovery hysteresis
        self._latest_j2s: JetsonToStm32Packet | None = None
        self._latest_j2s_rx_t: float = 0.0
        self._last_j2s_seq: int = -1
        self._last_j2s_rx_sched_t: float = -1.0
        self._in_failsafe: bool = False
        self._recover_streak: int = 0
        self._latest_s2j: Stm32ToJetsonPacket | None = None
        self._latest_s2j_rx_t: float = 0.0
        self._last_s2j_seq: int = -1

    def reset(self, init_cmd: JetsonToStm32Packet | None = None) -> None:
        self._j2s_q.clear()
        self._s2j_q.clear()
        self._order = 0
        self._j2s_burst = False
        self._s2j_burst = False
        self._latest_j2s = init_cmd
        self._latest_j2s_rx_t = 0.0
        self._last_j2s_seq = init_cmd.seq if init_cmd is not None else -1
        self._last_j2s_rx_sched_t = -1.0
        self._in_failsafe = False
        self._recover_streak = 0
        self._latest_s2j = None
        self._latest_s2j_rx_t = 0.0
        self._last_s2j_seq = -1
        self.stats = LinkStats(jetson_hz=self.jetson_hz, stm32_hz=self.stm32_hz)

    def _should_drop(self, base_p: float, in_burst: bool) -> tuple[bool, bool]:
        if base_p <= 0.0:
            return False, False
        bp = self.dr.burst_drop_prob
        if in_burst:
            if self.rng.random() < bp:
                return True, True
            return False, False
        if self.rng.random() < base_p:
            enter_burst = bp > 0.0 and self.rng.random() < bp
            return True, enter_burst
        return False, False

    def send_j2s(self, pkt: JetsonToStm32Packet) -> bool:
        """Enqueue a Jetson->STM32 command packet with random latency & drop."""
        assert_no_truth_leak(pkt)
        self.stats.j2s_sent += 1
        drop, self._j2s_burst = self._should_drop(self.dr.j2s_drop_prob, self._j2s_burst)
        if drop:
            self.stats.j2s_dropped += 1
            return False
        delay_ms = float(self.rng.uniform(self.dr.j2s_delay_ms_min, self.dr.j2s_delay_ms_max))
        self.stats.j2s_delays_ms.append(delay_ms)
        t_rx = max(self._last_j2s_rx_sched_t, pkt.t_tx_s + delay_ms * 1e-3)
        self._last_j2s_rx_sched_t = t_rx
        self._order += 1
        heapq.heappush(self._j2s_q, (t_rx, self._order, pkt))
        return True

    def send_s2j(self, pkt: Stm32ToJetsonPacket) -> bool:
        """Enqueue an STM32->Jetson telemetry packet with random latency & drop."""
        assert_no_truth_leak(pkt)
        self.stats.s2j_sent += 1
        drop, self._s2j_burst = self._should_drop(self.dr.s2j_drop_prob, self._s2j_burst)
        if drop:
            self.stats.s2j_dropped += 1
            return False
        delay_ms = float(self.rng.uniform(self.dr.s2j_delay_ms_min, self.dr.s2j_delay_ms_max))
        self.stats.s2j_delays_ms.append(delay_ms)
        self._order += 1
        heapq.heappush(self._s2j_q, (pkt.t_tx_s + delay_ms * 1e-3, self._order, pkt))
        return True

    def poll_stm32(self, t_s: float) -> tuple[JetsonToStm32Packet | None, WatchdogState, float]:
        """Deliver ready J2S packets, update ZOH, and evaluate 3-tier watchdog state."""
        got_fresh = False
        while self._j2s_q and self._j2s_q[0][0] <= t_s + 1e-9:
            _, _, pkt = heapq.heappop(self._j2s_q)
            self.stats.j2s_received += 1
            if pkt.seq > self._last_j2s_seq:
                self._last_j2s_seq = pkt.seq
                self._latest_j2s = pkt
                self._latest_j2s_rx_t = t_s
                got_fresh = True

        age_s = max(0.0, t_s - self._latest_j2s_rx_t) if self._latest_j2s is not None else t_s
        if self._latest_j2s is None and t_s <= self.wd_hold_s:
            wd = WatchdogState.OK
        elif age_s < self.wd_hold_s:
            wd = WatchdogState.OK
        elif age_s < self.wd_safe_s:
            wd = WatchdogState.HOLD_DERATE
        elif age_s < self.wd_estop_s:
            wd = WatchdogState.SAFE_HOLD
        else:
            wd = WatchdogState.E_STOP

        if wd in (WatchdogState.SAFE_HOLD, WatchdogState.E_STOP):
            self._in_failsafe = True
            self._recover_streak = 0
        elif self._in_failsafe:
            if got_fresh:
                self._recover_streak += 1
            if self._recover_streak >= self.failsafe_recover_frames and age_s < self.wd_safe_s:
                self._in_failsafe = False
                self._recover_streak = 0
            else:
                wd = WatchdogState.SAFE_HOLD

        self.stats.watchdog_counts[wd.name] += 1
        if int(wd) > self.stats.max_watchdog_state:
            self.stats.max_watchdog_state = int(wd)
        if wd != WatchdogState.OK:
            self.stats.watchdog_triggered = True
        return self._latest_j2s, wd, age_s

    def poll_jetson(self, t_s: float) -> tuple[Stm32ToJetsonPacket | None, float]:
        """Deliver ready S2J packets and return latest ZOH telemetry + age."""
        while self._s2j_q and self._s2j_q[0][0] <= t_s + 1e-9:
            _, _, pkt = heapq.heappop(self._s2j_q)
            self.stats.s2j_received += 1
            if pkt.seq > self._last_s2j_seq:
                self._last_s2j_seq = pkt.seq
                self._latest_s2j = pkt
                self._latest_s2j_rx_t = t_s
        age_s = max(0.0, t_s - self._latest_s2j_rx_t) if self._latest_s2j is not None else t_s
        return self._latest_s2j, age_s

    def record_jetson_ns(self, dt_ns: int) -> None:
        self.stats.jetson_wall_ms.append(dt_ns * 1e-6)

    def record_stm32_ns(self, dt_ns: int) -> None:
        self.stats.stm32_wall_us.append(dt_ns * 1e-3)


def measure_call(fn, *args, **kwargs) -> tuple[Any, int]:
    """Run fn(*args, **kwargs) and return (result, elapsed_ns)."""
    t0 = time.perf_counter_ns()
    res = fn(*args, **kwargs)
    return res, time.perf_counter_ns() - t0
