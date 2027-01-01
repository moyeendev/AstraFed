"""Federated training over a compiled World.

:func:`train` builds the data, model and clients, hands a :class:`Runtime` to the chosen
strategy and returns a :class:`~astrafed.core.result.Result` with the accuracy over *wall-clock*
time, which is what matters in a constellation: a round lasts as long as its slowest pass.

The runtime gives strategies the operations they compose: ``download``/``upload`` (model
transfers over the contact plan), ``train_job`` (energy-gated onboard training) and
``publish`` (a new global model, evaluated on a fixed wall-clock grid).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from astrafed import __version__
from astrafed.contact.plan import KIND_GS, KIND_ISL
from astrafed.core.registry import build, get
from astrafed.core.result import Result
from astrafed.core.scenario import Scenario, World
from astrafed.energy import EnergyState
from astrafed.learning.local import local_sgd


@dataclass
class FLConfig:
    dataset: Any = "synthetic"
    partition: Any = "iid"
    group_by: bool = False  # pass planes (or clusters) to the "grouped" partitioner
    model: Any = field(default_factory=lambda: {"name": "mlp", "hidden": [64]})
    samples_per_client: int | None = 500
    local_epochs: int = 1
    batch: int = 32
    lr: float = 0.05
    clip: float | None = None
    strategy: Any = "fedasync"
    eval_every_s: float = 1800.0
    bits_per_param: int = 32
    payload_bits: float | None = None  # transfer size of the deployed model, if not the surrogate
    eval_samples: int | None = 5000

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}


class Runtime:
    """State shared by a strategy during one training run."""

    def __init__(self, world: World, cfg: FLConfig, n_clients: int, groups: np.ndarray | None,
                 data_root: str | None = None) -> None:
        self.world, self.cfg = world, cfg
        tree = world.tree
        ds_spec = cfg.dataset
        self.data = build("dataset", ds_spec)
        labels = self.data.y_train
        part = build("partitioner", cfg.partition)
        idx = part(labels, n_clients, tree.generator("partition"), groups=groups)
        if cfg.samples_per_client:
            rng = tree.generator("subsample")
            idx = [np.sort(rng.choice(i, min(len(i), cfg.samples_per_client), replace=False))
                   for i in idx]
        self.client_idx = idx
        self.n_clients = n_clients
        self.n_samples = np.array([len(i) for i in idx], float)
        mspec = cfg.model
        if isinstance(mspec, str):
            mspec = {"name": mspec}
        self.model = get("model", mspec["name"])(
            self.data.dim, self.data.n_classes, **{k: v for k, v in mspec.items() if k != "name"})
        self.params = self.model.init(tree.generator("init"))
        self.version = 0
        self.bits = float(cfg.payload_bits or self.model.size * cfg.bits_per_param)
        self.energy = EnergyState(world.energy_model, world.plan, world.n_sats)
        self.speeds = world.compute.speeds(world.n_sats, tree.generator("compute"))
        self._client_rng = [tree.child("client").generator(str(k)) for k in range(n_clients)]
        ev = tree.generator("eval")
        n_te = len(self.data.y_test)
        sel = (np.arange(n_te) if not cfg.eval_samples or cfg.eval_samples >= n_te
               else np.sort(ev.choice(n_te, cfg.eval_samples, replace=False)))
        self._xte, self._yte = self.data.x_test[sel], self.data.y_test[sel]
        self.grid = np.arange(0.0, world.horizon + 1e-9, cfg.eval_every_s)
        self._acc = np.full(len(self.grid), np.nan)
        self._loss = np.full(len(self.grid), np.nan)
        self._next = 0
        self.log: dict[str, list] = {"t_update": [], "staleness": [], "participants": [],
                                     "agg_error": [], "round_s": []}

    # -- learning ---------------------------------------------------------------------
    def local_update(self, k: int, params: np.ndarray) -> np.ndarray:
        i = self.client_idx[k]
        return local_sgd(self.model, params, self.data.x_train[i], self.data.y_train[i],
                         self.cfg.local_epochs, self.cfg.batch, self.cfg.lr, self._client_rng[k],
                         self.cfg.clip)

    def evaluate(self, params: np.ndarray) -> tuple[float, float]:
        return self.model.evaluate(params, self._xte, self._yte)

    def publish(self, t: float, params: np.ndarray, **log: Any) -> None:
        """Install a new global model at time ``t``; the previous one is evaluated for every
        grid time before ``t``."""
        self._fill(t)
        self.params = params
        self.version += 1
        self.log["t_update"].append(t)
        for k, v in log.items():
            self.log.setdefault(k, []).append(v)

    def _fill(self, t: float) -> None:
        j = self._next
        while j < len(self.grid) and self.grid[j] < t:
            j += 1
        if j > self._next:
            loss, acc = self.evaluate(self.params)
            self._acc[self._next: j] = acc
            self._loss[self._next: j] = loss
            self._next = j

    def finish(self) -> None:
        self._fill(np.inf)

    # -- space segment ----------------------------------------------------------------
    def train_time(self, sat: int, n_samples: float) -> float:
        return self.world.compute.time(self.model.size, int(n_samples), self.cfg.local_epochs,
                                       float(self.speeds[sat]))

    def train_job(self, sat: int, t_ready: float, n_samples: float) -> float:
        """Energy-gated onboard training; returns the finish time (``inf`` if never)."""
        dur = self.train_time(sat, n_samples)
        t0 = self.energy.ready_time(sat, t_ready, dur)
        if not np.isfinite(t0) or t0 + dur > self.world.horizon:
            return float("inf")
        self.energy.train(sat, t0, dur)
        return t0 + dur

    def download(self, sat: int, t: float, bits: float | None = None) -> float:
        """Time at which satellite ``sat`` holds a model sent from any station from ``t`` on."""
        r = self.world.to_space.send(sat, KIND_GS, self.bits if bits is None else bits, t)
        return float("inf") if r is None else r[0]

    def upload(self, sat: int, t: float, bits: float | None = None) -> float:
        r = self.world.to_ground.send(sat, KIND_GS, self.bits if bits is None else bits, t)
        return float("inf") if r is None else r[0]

    def contact_start(self, sat: int, t: float) -> float:
        row = self.world.plan.next_window(KIND_GS, sat, t)
        return float("inf") if row is None else max(t, float(self.world.plan.start[row]))

    def isl_send(self, a: int, b: int, t: float, bits: float | None = None) -> float:
        r = self.world.to_ground.send(a, KIND_ISL, self.bits if bits is None else bits, t, peer=b)
        return float("inf") if r is None else r[0]


def train(scenario: Scenario | World, cfg: FLConfig | None = None, **overrides: Any) -> Result:
    """Run one federated training experiment and return its time series."""
    cfg = cfg or FLConfig()
    if overrides:
        cfg = dataclasses.replace(cfg, **overrides)
    world = scenario.build() if isinstance(scenario, Scenario) else scenario
    strat = build("strategy", cfg.strategy)
    n_clients, groups = strat.clients(world)
    if not cfg.group_by:
        groups = None  # the strategy's natural groups (planes, clusters) are used on request
    rt = Runtime(world, cfg, n_clients, groups)
    strat.run(rt)
    rt.finish()
    arrays = {"t_h": rt.grid / 3600.0, "test_acc": rt._acc, "test_loss": rt._loss}
    for k, v in rt.log.items():
        if v:
            arrays[k] = np.asarray(v, dtype=float)
    if rt.energy.enabled:
        arrays["energy_wh"] = rt.energy.used / 3600.0
        arrays["charge_wait_h"] = rt.energy.wait / 3600.0
    meta = {"version": __version__, "n_clients": n_clients, "model_params": rt.model.size,
            "updates": rt.version, "plan": world.summary()}
    meta.update(getattr(strat, "meta", {}))
    return Result({"scenario": world.scenario.to_dict(), "fl": _plain_cfg(cfg)}, arrays, meta)


def _plain_cfg(cfg: FLConfig) -> dict[str, Any]:
    from astrafed.core.scenario import _plain

    return _plain(cfg.to_dict())
