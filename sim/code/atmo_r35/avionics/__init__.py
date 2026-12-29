"""R35 strictly truth-free onboard avionics SIL layer (Jetson Orin Nano Super + Pixhawk 6C / STM32H743)."""

from .jetson_node import JetsonOuterLoopNode, TERRAIN_PLANS, compute_wall_pos_ff
from .link import (
    JetsonToStm32Packet,
    LinkScheduler,
    LinkStats,
    Stm32ToJetsonPacket,
    WatchdogState,
)
from .sensors import (
    AvionicsSensorFrame,
    FORBIDDEN_TRUTH_KEYS,
    OnboardSensorSuite,
    assert_no_truth_leak,
)
from .stm32_node import ActuatorCmd, Stm32InnerLoopNode

__all__ = [
    "ActuatorCmd",
    "AvionicsSensorFrame",
    "FORBIDDEN_TRUTH_KEYS",
    "JetsonOuterLoopNode",
    "JetsonToStm32Packet",
    "LinkScheduler",
    "LinkStats",
    "OnboardSensorSuite",
    "Stm32InnerLoopNode",
    "Stm32ToJetsonPacket",
    "TERRAIN_PLANS",
    "WatchdogState",
    "assert_no_truth_leak",
    "compute_wall_pos_ff",
]
