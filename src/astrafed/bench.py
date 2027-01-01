"""Timings of the main operations (``astrafed bench``)."""

from __future__ import annotations

import os
import platform
import time

import numpy as np


def _best(fn, repeat: int = 3) -> float:
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return float(best)


def run() -> dict:
    from astrafed.contact import compile_plan, stations
    from astrafed.orbits import Epoch
    from astrafed.orbits.constellation import walker_delta
    from astrafed.ota import AirCompUplink

    ep = Epoch()
    out: dict = {"cpus": os.cpu_count(), "machine": platform.processor() or platform.machine(),
                 "python": platform.python_version(), "numpy": np.__version__}
    # Propagation throughput: satellite-states per second.
    big = walker_delta(1584, 72, 550, 53, 17)  # one Starlink-like shell
    t = np.arange(0, 3600, 10.0)
    dt = _best(lambda: big.positions(t))
    out["propagation_states_per_s"] = big.n_sats * len(t) / dt
    gs = stations(["bremen", "singapore", "santiago", "perth", "fairbanks"])
    for n, p in ((60, 6), (240, 12), (1584, 72)):
        c = walker_delta(n, p, 550, 53, 1)
        out[f"plan_{n}sats_24h_s"] = _best(
            lambda c=c: compile_plan(c, ep, 86400, stations=gs, sun=True), repeat=1)
    c = walker_delta(240, 12, 550, 53, 1)
    out["plan_240sats_24h_grid_isl_s"] = _best(
        lambda: compile_plan(c, ep, 86400, stations=gs, isl={"topology": "grid",
                                                             "max_range_km": 6000}, sun=True), 1)
    up = AirCompUplink()
    rng = np.random.default_rng(0)
    deltas = rng.standard_normal((20, 50890)) * 1e-2
    real = up.realise(rng.standard_normal((20, 3)) + np.array([6378.0, 0, 0]),
                      np.array([6928.0, 0, 0]), np.array([0, 7.6, 0]), rng)
    out["aircomp_pass_20dev_50k_ms"] = 1e3 * _best(lambda: up.aggregate(deltas, real, rng))
    return out
