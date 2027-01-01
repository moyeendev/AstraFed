"""Onboard energy and compute.

Each satellite has a battery charged by its solar array while sunlit (the ``sun`` windows of the
contact plan) and drained by a constant bus load plus the training load. Between events the
state of charge is integrated in closed form over segments of constant net power, clipped at
empty and full. Training starts only when the battery holds the energy of the whole job plus
a reserve, so a satellite in eclipse with a low battery waits for the Sun.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astrafed.contact.plan import KIND_SUN
from astrafed.core.registry import register


@register("energy", "battery")
@dataclass
class BatteryModel:
    """Power budget in watts and battery in watt-hours (same for every satellite)."""

    capacity_wh: float = 80.0
    initial_soc: float = 0.8
    reserve_soc: float = 0.3
    solar_w: float = 60.0
    bus_w: float = 20.0
    train_w: float = 40.0
    comm_w: float = 15.0

    def __post_init__(self) -> None:
        if not 0 <= self.reserve_soc < 1 or not 0 <= self.initial_soc <= 1:
            raise ValueError("state-of-charge values must lie in [0, 1]")


@register("energy", "unlimited")
@dataclass
class Unlimited:
    """No energy constraint (training starts as soon as the satellite is ready)."""


class EnergyState:
    """Battery state of every satellite of a scenario, advanced lazily in time."""

    def __init__(self, model, plan, n_sats: int) -> None:
        self.model = model
        self.enabled = isinstance(model, BatteryModel)
        self.n = n_sats
        if not self.enabled:
            return
        self.cap = model.capacity_wh * 3600.0  # joules
        self.soc = np.full(n_sats, model.initial_soc * self.cap)
        self.t = np.zeros(n_sats)
        self.sun = [(plan.start[r], plan.end[r]) for r in
                    (plan.select(KIND_SUN, k) for k in range(n_sats))]
        self.horizon = plan.horizon
        self.used = np.zeros(n_sats)  # training energy, J
        self.wait = np.zeros(n_sats)  # time spent waiting for charge, s

    # -- piecewise integration ----------------------------------------------------------
    def _segments(self, k: int, t0: float, t1: float, extra_w: float):
        s, e = self.sun[k]
        pts = np.concatenate([[t0, t1], s[(s > t0) & (s < t1)], e[(e > t0) & (e < t1)]])
        pts = np.unique(pts)
        for a, b in zip(pts[:-1], pts[1:]):
            m = 0.5 * (a + b)
            lit = bool(np.any((s <= m) & (e > m)))
            yield a, b, (self.model.solar_w if lit else 0.0) - self.model.bus_w - extra_w

    def advance(self, k: int, t: float, extra_w: float = 0.0) -> None:
        """Integrate satellite ``k`` from its last update to ``t`` with an extra load."""
        if not self.enabled or t <= self.t[k]:
            return
        q = self.soc[k]
        for a, b, pw in self._segments(k, self.t[k], t, extra_w):
            q = min(self.cap, max(0.0, q + pw * (b - a)))
        self.soc[k], self.t[k] = q, t

    def ready_time(self, k: int, t: float, duration: float) -> float:
        """Earliest time ``>= t`` at which satellite ``k`` can train for ``duration`` seconds
        without falling below the reserve, assuming no sunlight during the job."""
        if not self.enabled:
            return t
        self.advance(k, t)
        need = self.model.reserve_soc * self.cap + (self.model.train_w + self.model.bus_w) * duration
        need = min(need, self.cap)
        q, tt = self.soc[k], t
        if q >= need:
            return t
        for a, b, pw in self._segments(k, t, self.horizon, 0.0):
            if pw > 0 and q + pw * (b - a) >= need:
                t_ok = a + (need - q) / pw
                self.wait[k] += t_ok - t
                return float(t_ok)
            q = min(self.cap, max(0.0, q + pw * (b - a)))
            tt = b
        self.wait[k] += tt - t
        return float("inf")

    def train(self, k: int, t0: float, duration: float) -> None:
        if not self.enabled:
            return
        self.advance(k, t0)
        self.advance(k, t0 + duration, extra_w=self.model.train_w)
        self.used[k] += self.model.train_w * duration


@register("compute", "flops")
@dataclass
class ComputeModel:
    """Training time ``epochs * samples * c / (flops * speed_k)``.

    ``c = flops_per_sample`` when given, which lets the wall clock follow the network that would
    fly (say a ResNet) while a small NumPy surrogate is what is actually trained; otherwise
    ``c = 6 * params``, six operations per parameter and sample for the forward and backward pass.
    ``heterogeneity`` draws per-satellite speed factors log-uniformly in
    ``[1/heterogeneity, 1]`` from the ``compute`` random stream.
    """

    flops: float = 5e9
    heterogeneity: float = 1.0
    overhead_s: float = 5.0
    flops_per_sample: float | None = None

    def speeds(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.heterogeneity <= 1:
            return np.ones(n)
        return np.exp(-rng.random(n) * np.log(self.heterogeneity))

    def time(self, n_params: int, n_samples: int, epochs: int, speed: float = 1.0) -> float:
        c = self.flops_per_sample if self.flops_per_sample else 6.0 * n_params
        return self.overhead_s + c * n_samples * epochs / (self.flops * speed)
