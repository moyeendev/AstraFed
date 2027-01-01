"""Strategies in which the satellites are the clients (data collected in orbit).

* ``sync_ground``: synchronous FedAvg through ground stations (the baseline of Razmi et al.,
  IEEE WCL 2022): a round ends when the slowest satellite has uploaded.
* ``fedasync``: asynchronous mixing with polynomial staleness weights (Xie et al.; the
  space variants AsyncFLEO and FedSpace build on it).
* ``fedbuff``: buffered asynchronous aggregation of ``buffer`` updates (Nguyen et al.).
* ``isl_ring``: intra-plane aggregation over inter-satellite links, after which any satellite of
  the plane that sees a station uploads the plane model (the FedISL idea of Razmi et al., IEEE
  TCOM 2024, and the sink-satellite scheme of Elmahallawy and Luo, ICC 2023).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from astrafed.core.registry import register


def _weighted(params: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, float)
    return np.tensordot(w / w.sum(), np.stack(params), axes=1)


class _SpaceClients:
    meta: dict = {}

    def clients(self, world):
        return world.n_sats, world.constellation.plane


@register("strategy", "sync_ground")
@dataclass
class SyncGround(_SpaceClients):
    """Synchronous FedAvg via the ground-station network.

    ``fraction < 1`` closes a round when that fraction of satellites has uploaded (the late ones
    are discarded and resynchronised next round).
    """

    fraction: float = 1.0
    max_rounds: int = 10_000

    def run(self, rt) -> None:
        t, S = 0.0, rt.world.n_sats
        for _ in range(self.max_rounds):
            done = np.full(S, np.inf)
            for k in range(S):
                d = rt.download(k, t)
                f = rt.train_job(k, d, rt.n_samples[k]) if np.isfinite(d) else np.inf
                if np.isfinite(f):
                    done[k] = rt.upload(k, f)
            m = max(1, int(np.ceil(self.fraction * S)))
            order = np.argsort(done)
            t_end = done[order[m - 1]]
            if not np.isfinite(t_end):
                break
            part = [int(k) for k in order[:m]]
            new = _weighted([rt.local_update(k, rt.params) for k in part], rt.n_samples[part])
            rt.publish(t_end, new, participants=len(part), round_s=t_end - t, staleness=0.0)
            t = t_end


class _AsyncBase(_SpaceClients):
    """Event loop shared by FedAsync and FedBuff.

    Events are ``(time, seq, kind, sat, payload)``: ``start`` when a satellite's model download
    begins (it receives the global model of that instant) and ``done`` when its upload has
    arrived. After uploading, a satellite immediately downloads the newest model, usually in
    the same pass.
    """

    def run(self, rt) -> None:
        S = rt.world.n_sats
        ev: list = []
        seq = 0
        for k in range(S):
            t0 = rt.contact_start(k, 0.0)
            if np.isfinite(t0):
                heapq.heappush(ev, (t0, seq, "start", k, None))
                seq += 1
        while ev:
            t, _, kind, k, payload = heapq.heappop(ev)
            if t > rt.world.horizon:
                break
            if kind == "start":
                base, ver = rt.params.copy(), rt.version
                d = rt.download(k, t)
                f = rt.train_job(k, d, rt.n_samples[k]) if np.isfinite(d) else np.inf
                u = rt.upload(k, f) if np.isfinite(f) else np.inf
                if np.isfinite(u) and u <= rt.world.horizon:
                    new = rt.local_update(k, base)
                    heapq.heappush(ev, (u, seq, "done", k, (base, new, ver)))
                    seq += 1
            else:
                base, new, ver = payload
                self.apply(rt, t, k, base, new, rt.version - ver)
                t1 = rt.contact_start(k, t)
                if np.isfinite(t1):
                    heapq.heappush(ev, (t1, seq, "start", k, None))
                    seq += 1


@register("strategy", "fedasync")
@dataclass
class FedAsync(_AsyncBase):
    """``w <- (1 - a_t) w + a_t w_k`` with ``a_t = alpha (1 + staleness)^-exponent``."""

    alpha: float = 0.5
    exponent: float = 0.5

    def apply(self, rt, t, k, base, new, staleness) -> None:
        a = self.alpha * (1.0 + staleness) ** (-self.exponent)
        rt.publish(t, (1 - a) * rt.params + a * new, staleness=float(staleness), participants=1)


@register("strategy", "fedbuff")
@dataclass
class FedBuff(_AsyncBase):
    """Server applies the staleness-weighted mean of ``buffer`` client deltas, scaled by
    ``server_lr``."""

    buffer: int = 4
    server_lr: float = 1.0
    exponent: float = 0.5

    def __post_init__(self) -> None:
        self._buf: list[np.ndarray] = []
        self._stale: list[float] = []

    def apply(self, rt, t, k, base, new, staleness) -> None:
        self._buf.append((new - base) * (1.0 + staleness) ** (-self.exponent))
        self._stale.append(float(staleness))
        if len(self._buf) >= self.buffer:
            delta = np.mean(self._buf, axis=0)
            rt.publish(t, rt.params + self.server_lr * delta,
                       staleness=float(np.mean(self._stale)), participants=len(self._buf))
            self._buf, self._stale = [], []


@register("strategy", "isl_ring")
@dataclass
class ISLRing(_SpaceClients):
    """Synchronous rounds with intra-plane aggregation over inter-satellite links.

    Per plane and round: the global model enters the plane at the first member that downloads
    it and is relayed around the ring; every member trains; a partial sum travels once around
    the ring (each hop waits for the next member's training); the plane model is then relayed to
    whichever member reaches a station first and uploaded. The round ends when every plane has
    uploaded. Needs ``Scenario.isl`` with the ``ring`` or ``grid`` topology.
    """

    max_rounds: int = 10_000

    def run(self, rt) -> None:
        const = rt.world.constellation
        planes = [np.flatnonzero(const.plane == p) for p in range(const.n_planes)]
        planes = [m[np.argsort(const.slot[m])] for m in planes]
        t = 0.0
        for _ in range(self.max_rounds):
            ends, models, weights = [], [], []
            for mem in planes:
                res = self._plane_round(rt, mem, t)
                if res is None:
                    break
                ends.append(res[0])
                models.append(res[1])
                weights.append(rt.n_samples[mem].sum())
            if len(ends) < len(planes):
                break
            t_end = max(ends)
            rt.publish(t_end, _weighted(models, np.array(weights)), participants=len(planes),
                       round_s=t_end - t, staleness=0.0)
            t = t_end

    def _ring_time(self, rt, mem, i_from, i_to, t) -> float:
        """Relay along the ring from position ``i_from`` to ``i_to`` (shorter direction)."""
        n = len(mem)
        fwd = (i_to - i_from) % n
        step = 1 if fwd <= n - fwd else -1
        i = i_from
        while i != i_to:
            j = (i + step) % n
            t = rt.isl_send(int(mem[i]), int(mem[j]), t)
            if not np.isfinite(t):
                raise RuntimeError("intra-plane ISL unavailable (range limit or Earth blockage); "
                                   "raise isl.max_range_km or use more satellites per plane")
            i = j
        return t

    def _plane_round(self, rt, mem, t):
        n = len(mem)
        dl = np.array([rt.download(int(k), t) for k in mem])
        if not np.isfinite(dl).any():
            return None
        entry = int(np.argmin(dl))
        have = np.array([self._ring_time(rt, mem, entry, i, dl[entry]) for i in range(n)])
        fin = np.array([rt.train_job(int(k), have[i], rt.n_samples[k]) for i, k in enumerate(mem)])
        if not np.isfinite(fin).all():
            return None
        # Partial sum around the ring, starting after the member that finished first.
        start = int(np.argmin(fin))
        tt = fin[start]
        order = [(start + j) % n for j in range(n)]
        for a, b in zip(order[:-1], order[1:]):
            tt = max(self._ring_time(rt, mem, a, b, tt), fin[b])
        last = order[-1]
        ups = np.array([rt.upload(int(mem[i]), self._ring_time(rt, mem, last, i, tt))
                        for i in range(n)])
        if not np.isfinite(ups).any():
            return None
        locals_ = [rt.local_update(int(k), rt.params) for k in mem]
        return float(ups.min()), _weighted(locals_, rt.n_samples[mem])
