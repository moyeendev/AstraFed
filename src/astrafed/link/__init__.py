"""Link budgets and time-varying transfers over contact windows.

The rate of a satellite-ground link follows the geometry of the pass: free-space path loss
at the instantaneous slant range, an atmospheric loss that grows as ``1/sin(el)``, and a
capacity ``eta * B * log2(1 + SNR)`` clipped at a modem maximum. A transfer of ``bits`` started
at time ``t`` integrates this rate over the satellite's successive windows until the bits are
delivered, so a model upload may span several passes (``resumable=True``) or must restart in a
new pass (``resumable=False``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astrafed.core.registry import register
from astrafed.orbits.constants import C_KM_S, K_BOLTZMANN_DBW
from astrafed.orbits.frames import eci_to_ecef, elevation


@register("link", "rf")
@dataclass
class RFLink:
    """Radio link budget.

    ``eirp_dbw`` is the transmitter EIRP, ``gt_dbk`` the receiver figure of merit G/T,
    ``eta`` the fraction of Shannon capacity reached by the modulation and coding (about 0.6-0.8
    for DVB-S2), ``max_rate_bps`` the modem limit and ``atm_zenith_db`` the zenith atmospheric
    and rain loss.
    """

    freq_hz: float = 8.2e9
    bandwidth_hz: float = 50e6
    eirp_dbw: float = 10.0
    gt_dbk: float = 20.0
    misc_loss_db: float = 3.0
    atm_zenith_db: float = 0.5
    eta: float = 0.7
    max_rate_bps: float = 200e6

    def snr_db(self, range_km: np.ndarray, el_rad: np.ndarray | None = None) -> np.ndarray:
        fspl = 20 * np.log10(4 * np.pi * np.asarray(range_km) * 1e3 * self.freq_hz / 299792458.0)
        atm = 0.0 if el_rad is None else self.atm_zenith_db / np.maximum(np.sin(el_rad), 0.05)
        return (self.eirp_dbw + self.gt_dbk - fspl - atm - self.misc_loss_db - K_BOLTZMANN_DBW
                - 10 * np.log10(self.bandwidth_hz))

    def rate_bps(self, range_km, el_rad=None) -> np.ndarray:
        snr = 10 ** (self.snr_db(range_km, el_rad) / 10)
        return np.minimum(self.eta * self.bandwidth_hz * np.log2(1 + snr), self.max_rate_bps)


@register("link", "fixed")
@dataclass
class FixedLink:
    """Constant-rate link (e.g. an optical inter-satellite terminal) with propagation delay."""

    rate: float = 1e9

    def rate_bps(self, range_km, el_rad=None) -> np.ndarray:
        return np.full(np.shape(range_km), float(self.rate))


class Transfers:
    """Integrates link rates over the windows of a contact plan, with a per-window cache."""

    def __init__(self, plan, const, epoch, peers_ecef: dict[int, np.ndarray],
                 links: dict[int, object], step_s: float = 2.0, resumable: bool = True) -> None:
        self.plan, self.const, self.epoch = plan, const, epoch
        self.peers_ecef, self.links = peers_ecef, links
        self.step = float(step_s)
        self.resumable = resumable
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def profile(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample times and cumulative bits deliverable from the start of window ``row``."""
        if row in self._cache:
            return self._cache[row]
        p = self.plan
        s, e, kind = p.start[row], p.end[row], int(p.kind[row])
        n = max(1, int(np.ceil((e - s) / self.step)))
        edges = np.linspace(s, e, n + 1)
        mid = 0.5 * (edges[:-1] + edges[1:])
        sat = np.full(n, p.a[row])
        r, _ = self.const.state(mid, sat)
        link = self.links[kind]
        if kind in self.peers_ecef:  # ground peer
            r = eci_to_ecef(r, self.epoch.gmst(mid))
            g = self.peers_ecef[kind][p.b[row]]
            rng = np.linalg.norm(r - g, axis=-1)
            rate = link.rate_bps(rng, elevation(g, r))
        else:  # satellite peer
            r2, _ = self.const.state(mid, np.full(n, p.b[row]))
            rate = link.rate_bps(np.linalg.norm(r2 - r, axis=-1))
        cum = np.concatenate([[0.0], np.cumsum(rate * np.diff(edges))])
        self._cache[row] = (edges, cum)
        return edges, cum

    def send(self, sat: int, kind: int, bits: float, t: float, peer: int | None = None
             ) -> tuple[float, int] | None:
        """Deliver ``bits`` from/to satellite ``sat`` over windows of ``kind`` starting at ``t``.

        Returns ``(t_done, row of the window that completed it)`` or ``None`` if the horizon is
        reached first. Windows are used one at a time in order of availability.
        """
        p = self.plan
        rows = p.select(kind, sat) if peer is None else p.select(kind, sat, peer)
        rows = rows[p.end[rows] > t]
        if len(rows) == 0:
            return None
        rows = rows[np.argsort(np.maximum(p.start[rows], t), kind="stable")]
        left = float(bits)
        cursor = t
        for row in rows:
            if p.end[row] <= cursor:
                continue
            edges, cum = self.profile(int(row))
            t0 = max(cursor, p.start[row])
            c0 = np.interp(t0, edges, cum)
            avail = cum[-1] - c0
            if avail >= left:
                t_done = float(np.interp(c0 + left, cum, edges))
                return t_done + self._prop_delay(row, t_done), int(row)
            if self.resumable:
                left -= avail
            cursor = p.end[row]
        return None

    def _prop_delay(self, row: int, t: float) -> float:
        p = self.plan
        kind = int(p.kind[row])
        r, _ = self.const.state(np.array([t]), np.array([p.a[row]]))
        if kind in self.peers_ecef:
            r = eci_to_ecef(r, self.epoch.gmst(np.array([t])))
            d = np.linalg.norm(r[0] - self.peers_ecef[kind][p.b[row]])
        else:
            r2, _ = self.const.state(np.array([t]), np.array([p.b[row]]))
            d = np.linalg.norm(r2[0] - r[0])
        return float(d / C_KM_S)
