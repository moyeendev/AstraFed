"""Space-ground federated learning: ground devices are the clients, satellites are flying
aggregators that carry models between device clusters and ground stations.

Every pass of satellite ``s`` over cluster ``c`` does two things, in order:

1. *Uplink.* If the cluster's devices hold local updates trained on a model they received in an
   earlier pass, they send them to ``s`` with the chosen uplink (``aircomp``, ``tdma`` or
   ``ideal``); ``s`` stores the cluster's mean update, its base version and its weight.
2. *Downlink.* If ``s`` carries a global model, it broadcasts it; the devices train on it before
   the next pass.

Every pass of ``s`` over a ground station delivers its stored cluster updates to the server,
which applies each as ``w <- w + lr * (1 + staleness)^-a * mean_update``, and loads the newest
global model onto ``s``. Models and updates thus travel with the orbits (store-carry-forward),
and the uplink determines how many devices a short pass can serve.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from astrafed.contact.plan import KIND_GS, KIND_SITE
from astrafed.core.registry import build
from astrafed.orbits.frames import geodetic_to_ecef
from astrafed.ota import IdealUplink, TDMAUplink, sat_ecef_state


@dataclass
class _Cluster:
    base: np.ndarray | None = None
    version: int = -1
    t_base: float = -np.inf


@dataclass
class _Sat:
    model: np.ndarray | None = None
    version: int = -1
    stored: list = field(default_factory=list)


class SpaceGround:
    """See the module documentation. ``ground_train_s`` is the time devices need to train
    after a broadcast; a cluster passed again sooner has no update ready."""

    def __init__(self, uplink: Any = "aircomp", lr: float = 1.0, exponent: float = 0.5,
                 ground_train_s: float = 60.0, min_devices: int = 1) -> None:
        self.uplink = build("aircomp", uplink)
        self.lr, self.exponent = lr, exponent
        self.ground_train_s = ground_train_s
        self.min_devices = min_devices
        self.meta: dict = {}

    def clients(self, world):
        if world.sites is None or "devices" not in world.sites.meta:
            raise ValueError("space_ground needs Scenario.sites built with the 'clusters' ground")
        devs = world.sites.meta["devices"]
        self._dev_ecef = [geodetic_to_ecef(la, lo) for la, lo in devs]
        sizes = [len(la) for la, _ in devs]
        self._members = np.split(np.arange(sum(sizes)), np.cumsum(sizes)[:-1])
        return sum(sizes), np.repeat(np.arange(len(sizes)), sizes)

    def run(self, rt) -> None:
        w = rt.world
        plan = w.plan
        rows = np.flatnonzero((plan.kind == KIND_GS) | (plan.kind == KIND_SITE))
        rows = rows[np.argsort(plan.start[rows], kind="stable")]
        sats = [_Sat() for _ in range(w.n_sats)]
        clusters = [_Cluster() for _ in self._members]
        rng = w.tree.generator("uplink")
        d = rt.model.size
        # Entries on the air: those of the deployed model when a payload size is configured.
        self._d_tx = (int(rt.cfg.payload_bits / rt.cfg.bits_per_param) if rt.cfg.payload_bits
                      else d)
        for row in rows:
            k, b = int(plan.a[row]), int(plan.b[row])
            s, e = float(plan.start[row]), float(plan.end[row])
            sat = sats[k]
            if plan.kind[row] == KIND_GS:
                t = s
                for agg, ver, n, _err in sat.stored:
                    t = rt.upload(k, t)
                    if not np.isfinite(t) or t > e:
                        break
                    stale = rt.version - ver
                    step = self.lr * (1.0 + stale) ** (-self.exponent)
                    rt.publish(t, rt.params + step * agg, staleness=float(stale), participants=n)
                sat.stored = []
                t = rt.download(k, t)
                if np.isfinite(t) and t <= e:
                    sat.model, sat.version = rt.params.copy(), rt.version
                continue
            cl = clusters[b]
            mem = self._members[b]
            if cl.base is not None and s >= cl.t_base + self.ground_train_s:
                out = self._uplink(rt, k, b, mem, cl, s, e, d, rng)
                if out is not None:
                    sat.stored.append((out[0], cl.version, out[1], out[2]))
                    rt.log["agg_error"].append(out[2])
                    rt.log.setdefault("served", []).append(out[1] / len(mem))
                cl.base = None
            if sat.model is not None and (cl.base is None or sat.version > cl.version):
                cl.base, cl.version, cl.t_base = sat.model, sat.version, s

    def _uplink(self, rt, k, b, mem, cl, s, e, d, rng):
        w = rt.world
        up = self.uplink
        dev = self._dev_ecef[b]
        if isinstance(up, TDMAUplink):
            t = np.arange(s, e, up.step_s)
            t = np.append(t, e)
            r, _ = sat_ecef_state(w.constellation, w.epoch, k, t)
            served = up.schedule(dev, r, t, self._d_tx)
            if len(served) < self.min_devices:
                return None
            deltas = np.stack([rt.local_update(int(mem[j]), cl.base) - cl.base for j in served])
            return deltas.mean(axis=0), len(served), 0.0
        deltas = np.stack([rt.local_update(int(i), cl.base) - cl.base for i in mem])
        if isinstance(up, IdealUplink):
            return deltas.mean(axis=0), len(mem), 0.0
        tb = 0.5 * (s + e) if up.when == "culmination" else s
        if up.block_seconds(self._d_tx) > e - s:
            return None
        r, v = sat_ecef_state(w.constellation, w.epoch, k, np.array([tb]))
        real = up.realise(dev, r[0], v[0], rng)
        est, info = up.aggregate(deltas, real, rng)
        if info["n"] < self.min_devices:
            return None
        rt.log.setdefault("resid_hz", []).append(float(np.sqrt(np.mean(real["resid_hz"] ** 2))))
        return est, info["n"], info["nmse"]


from astrafed.core.registry import register  # noqa: E402

register("strategy", "space_ground")(SpaceGround)
