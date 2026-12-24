"""Shared sinusoidal CPG definition for the E0 baseline and residual PPO."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from a1_robot import Q_STAND

LEGS = ("FR", "FL", "RR", "RL")
# Diagonal pairs alternate: FR+RL versus FL+RR.
LEG_PHASES = (0.0, math.pi, math.pi, 0.0)


@dataclass(frozen=True)
class CPGParams:
    """Parameters of the sinusoidal trot baseline."""

    frequency_hz: float
    thigh_amplitude: float
    calf_amplitude: float
    calf_phase_offset: float
    hip_amplitude: float = 0.0

    def to_dict(self):
        return asdict(self)


# Three candidate phase/amplitude sets.  "tracking" is selected for the
# nominal E0 result; "fast" overshoots the 0.5 m/s target and "slow" is the
# conservative variant.
CANDIDATES = {
    "slow": CPGParams(frequency_hz=1.8, thigh_amplitude=0.17,
                      calf_amplitude=0.24, calf_phase_offset=1.10),
    "tracking": CPGParams(frequency_hz=2.0, thigh_amplitude=0.17,
                          calf_amplitude=0.27, calf_phase_offset=1.30),
    "fast": CPGParams(frequency_hz=2.0, thigh_amplitude=0.17,
                      calf_amplitude=0.27, calf_phase_offset=1.10),
}
DEFAULT_CANDIDATE = "tracking"


def cpg_targets(phase, params):
    """Return the 12 joint targets at a given CPG phase (radians)."""
    q = Q_STAND.copy()
    for leg_index, leg_phase in enumerate(LEG_PHASES):
        p = phase + leg_phase
        base = 3 * leg_index
        q[base] = Q_STAND[base] + params.hip_amplitude * math.sin(p)
        q[base + 1] = Q_STAND[base + 1] + params.thigh_amplitude * math.sin(p)
        q[base + 2] = (Q_STAND[base + 2]
                       + params.calf_amplitude * math.sin(p + params.calf_phase_offset))
    return q
