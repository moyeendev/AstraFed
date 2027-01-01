"""Scenario: the physical layer of an experiment as plain data, and the compiled World.

A :class:`Scenario` names one registered component per slot and serialises to YAML. Building it
propagates the orbits, compiles the contact plan once and returns a :class:`World`, which every
learning strategy then shares, so strategies see identical passes, links and eclipses.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from astrafed.contact.plan import KIND_GS, KIND_ISL, KIND_SITE, ContactPlan, compile_plan
from astrafed.core.registry import build
from astrafed.core.rng import SeedTree
from astrafed.orbits.frames import Epoch


@dataclass
class Scenario:
    constellation: Any = field(default_factory=lambda: {
        "name": "walker_delta", "n_sats": 24, "n_planes": 4, "altitude_km": 550.0,
        "inc_deg": 53.0, "phasing": 1})
    stations: Any = field(default_factory=lambda: {"name": "stations", "sites": ["bremen"]})
    sites: Any = None
    epoch: str = "2026-03-20T12:00:00"
    earth_rotation: bool = True
    horizon_h: float = 48.0
    dt_s: float = 10.0
    isl: dict | None = None
    downlink: Any = field(default_factory=lambda: {"name": "rf"})  # satellite -> station
    uplink: Any = field(default_factory=lambda: {"name": "rf", "eirp_dbw": 20.0, "gt_dbk": 0.0,
                                                 "bandwidth_hz": 10e6, "freq_hz": 2.05e9})
    isl_link: Any = field(default_factory=lambda: {"name": "fixed", "rate": 1e9})
    energy: Any = "battery"
    compute: Any = "flops"
    resumable: bool = True
    seed: int = 0

    # -- serialisation ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {f.name: _plain(getattr(self, f.name)) for f in dataclasses.fields(self)}

    def to_yaml(self, path: str | Path | None = None) -> str:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Scenario:
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown scenario keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Scenario:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(d.get("scenario", d))

    # -- build --------------------------------------------------------------------------
    def build(self) -> World:
        t0 = time.perf_counter()
        epoch = Epoch(self.epoch, self.earth_rotation)
        spec = self.constellation
        if isinstance(spec, dict) and spec.get("name") == "tle":
            const = build("constellation", spec, epoch_jd=epoch.jd)
        else:
            const = build("constellation", spec)
        stations = build("ground", self.stations) if self.stations is not None else None
        sites = build("ground", self.sites) if self.sites is not None else None
        horizon = 3600.0 * self.horizon_h
        plan = compile_plan(const, epoch, horizon, self.dt_s, stations=stations, sites=sites,
                            isl=self.isl, sun=True)
        t_plan = time.perf_counter() - t0
        from astrafed.link import Transfers

        links = {KIND_GS: build("link", self.downlink), KIND_ISL: build("link", self.isl_link)}
        peers = {}
        if stations is not None:
            peers[KIND_GS] = stations.ecef
        up = Transfers(plan, const, epoch, peers, links, resumable=self.resumable)
        down = Transfers(plan, const, epoch, peers, {**links, KIND_GS: build("link", self.uplink)},
                         resumable=self.resumable)
        return World(self, epoch, const, plan, stations, sites, up, down,
                     build("energy", self.energy), build("compute", self.compute),
                     SeedTree(self.seed), {"plan_s": t_plan})


@dataclass
class World:
    """A compiled scenario. ``to_ground``/``to_space`` integrate transfers over the plan."""

    scenario: Scenario
    epoch: Epoch
    constellation: Any
    plan: ContactPlan
    stations: Any
    sites: Any
    to_ground: Any
    to_space: Any
    energy_model: Any
    compute: Any
    tree: SeedTree
    timing: dict = field(default_factory=dict)

    @property
    def n_sats(self) -> int:
        return self.constellation.n_sats

    @property
    def horizon(self) -> float:
        return self.plan.horizon

    def summary(self) -> dict[str, Any]:
        s = self.plan.summary()
        s["n_sats"] = self.n_sats
        s["plan_seconds"] = round(self.timing.get("plan_s", 0.0), 3)
        return s

    def gs_access(self) -> np.ndarray:
        """Per-satellite fraction of time in contact with at least one station."""
        out = np.zeros(self.n_sats)
        for k in range(self.n_sats):
            rows = self.plan.select(KIND_GS, k)
            out[k] = _union_length(self.plan.start[rows], self.plan.end[rows]) / self.horizon
        return out

    def site_rows(self) -> np.ndarray:
        return self.plan.select(KIND_SITE)


def _union_length(s: np.ndarray, e: np.ndarray) -> float:
    if len(s) == 0:
        return 0.0
    o = np.argsort(s)
    s, e = s[o], e[o]
    total, cs, ce = 0.0, s[0], e[0]
    for a, b in zip(s[1:], e[1:]):
        if a > ce:
            total += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    return float(total + ce - cs)


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {"name": type(x).__name__, **_plain(dataclasses.asdict(x))}
    if hasattr(x, "tolist"):
        return x.tolist()
    return x
