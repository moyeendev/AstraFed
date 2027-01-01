"""Contact-plan compiler.

A contact plan lists, for every link, the time windows in which it exists: satellite to ground
station, satellite to device cluster, satellite to satellite, and the satellite's sunlit
periods. Visibility is sampled on a grid of ``dt`` seconds and every rise and set time is then
refined by vectorised bisection on the continuous visibility margin to ``tol`` seconds, so the
plan is exact to ``tol`` while the grid only has to be finer than the shortest window.

The plan is compiled once per scenario and reused by every learning strategy, so strategies are
compared over identical orbits (the counterpart of paired channel realisations).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from astrafed.orbits.constants import R_E
from astrafed.orbits.frames import Epoch, eci_to_ecef, elevation, in_shadow

KIND_GS, KIND_SITE, KIND_ISL, KIND_SUN = 0, 1, 2, 3
KIND_NAMES = {KIND_GS: "gs", KIND_SITE: "site", KIND_ISL: "isl", KIND_SUN: "sun"}


@dataclass
class ContactPlan:
    """Windows ``[start, end)`` in seconds since the epoch, one row per window."""

    kind: np.ndarray
    a: np.ndarray  # satellite index
    b: np.ndarray  # ground-station, site or satellite index (-1 for sun)
    start: np.ndarray
    end: np.ndarray
    horizon: float
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        order = np.lexsort((self.b, self.a, self.start))
        for k in ("kind", "a", "b", "start", "end"):
            setattr(self, k, np.asarray(getattr(self, k))[order])
        self._index: dict[tuple[int, int], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.start)

    @property
    def duration(self) -> np.ndarray:
        return self.end - self.start

    def select(self, kind: int, a: int | None = None, b: int | None = None) -> np.ndarray:
        """Row indices of windows of ``kind`` (optionally for satellite ``a`` / peer ``b``),
        sorted by start time."""
        if b is None and a is not None:
            key = (kind, a)
            if key not in self._index:
                self._index[key] = np.flatnonzero((self.kind == kind) & (self.a == a))
            return self._index[key]
        m = self.kind == kind
        if a is not None:
            m &= self.a == a
        if b is not None:
            m &= self.b == b
        return np.flatnonzero(m)

    def next_window(self, kind: int, a: int, t: float) -> int | None:
        """Row of the first window of satellite ``a`` that is still open at or after ``t``."""
        rows = self.select(kind, a)
        # Windows of one satellite may overlap (several stations), so their ends are not sorted;
        # take the open window that becomes usable first.
        cand = rows[self.end[rows] > t]
        if len(cand) == 0:
            return None
        return int(cand[np.argmin(np.maximum(self.start[cand], t))])

    def sunlit_fraction(self, a: int) -> float:
        rows = self.select(KIND_SUN, a)
        return float(self.duration[rows].sum() / self.horizon)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for k, nm in KIND_NAMES.items():
            m = self.kind == k
            if m.any():
                d = self.duration[m]
                out[nm] = {"windows": int(m.sum()), "mean_s": float(d.mean()),
                           "max_s": float(d.max()), "total_h": float(d.sum() / 3600)}
        return out

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {"kind": self.kind, "a": self.a, "b": self.b, "start": self.start,
                "end": self.end}


# --------------------------------------------------------------------------- margins
def gs_margin(const, epoch: Epoch, sites_ecef: np.ndarray, min_elev: np.ndarray
              ) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """``f(sat, site, t) = sin(el) - sin(el_min)``; positive while the satellite is visible."""

    def f(sat, site, t):
        r, _ = const.state(t, sat)
        r = eci_to_ecef(r, epoch.gmst(t))
        return np.sin(elevation(sites_ecef[site], r)) - np.sin(min_elev[site])

    return f


def isl_margin(const, max_range_km: float, graze_km: float
               ) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """``min(line-of-sight clearance above R_E + graze, max range - range)`` in km."""

    def f(i, j, t):
        ri, _ = const.state(t, i)
        rj, _ = const.state(t, j)
        return _isl_margin_vec(ri, rj, max_range_km, graze_km)

    return f


def _isl_margin_vec(ri, rj, max_range_km, graze_km):
    d = rj - ri
    L = np.linalg.norm(d, axis=-1)
    s = np.clip(-np.sum(ri * d, axis=-1) / np.maximum(L**2, 1e-12), 0.0, 1.0)
    closest = np.linalg.norm(ri + s[..., None] * d, axis=-1)
    return np.minimum(closest - (R_E + graze_km), max_range_km - L)


def sun_margin(const, epoch: Epoch) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Signed distance (km) out of the cylindrical umbra; positive while sunlit."""

    def f(sat, _unused, t):
        r, _ = const.state(t, sat)
        s = epoch.sun_direction(t)
        proj = np.sum(r * s, axis=-1)
        perp = np.linalg.norm(r - proj[..., None] * s, axis=-1)
        return np.where(proj >= 0, perp + 1.0, perp - R_E)

    return f


def _sun_grid(const, epoch: Epoch, tt: np.ndarray) -> np.ndarray:
    r = const.positions(tt)
    sd = epoch.sun_direction(tt)[None, :, :]
    proj = np.sum(r * sd, axis=-1)
    perp = np.linalg.norm(r - proj[..., None] * sd, axis=-1)
    return np.where(proj >= 0, perp + 1.0, perp - R_E)


# --------------------------------------------------------------------------- compiler
def _edges(vis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For boolean ``vis[pair, T]`` return (pair, i_start, i_end) of runs of ``True``;
    ``i_start``/``i_end`` are the first/last True sample of the run."""
    P, T = vis.shape
    pad = np.zeros((P, 1), bool)
    dv = np.diff(np.concatenate([pad, vis, pad], axis=1).astype(np.int8), axis=1)
    ps, i0 = np.nonzero(dv == 1)
    pe, i1 = np.nonzero(dv == -1)
    # np.nonzero is row-major, so runs pair up in order.
    assert np.array_equal(ps, pe)
    return ps, i0, i1 - 1


def _bisect(f, a, b, t_lo, t_hi, inside_hi: bool, tol: float) -> np.ndarray:
    """Find the boundary in ``[t_lo, t_hi]`` where ``f > 0`` changes; vectorised over rows."""
    lo, hi = t_lo.astype(float).copy(), t_hi.astype(float).copy()
    if len(lo) == 0:
        return lo
    n = int(np.ceil(np.log2(max(np.max(hi - lo), tol) / tol))) + 1
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        pos = f(a, b, mid) > 0
        go_hi = pos if inside_hi else ~pos  # boundary lies below mid
        hi = np.where(go_hi, mid, hi)
        lo = np.where(go_hi, lo, mid)
    return 0.5 * (lo + hi)


def _windows(f, a_idx, b_idx, grid, horizon, tol, grid_eval=None):
    """Sample the margin on ``grid`` for all pairs, extract runs, refine boundaries.

    ``grid_eval(tt) -> (P, len(tt))`` evaluates every pair at once on a chunk of grid times
    (one propagation per chunk); without it ``f`` is called per (pair, time) sample.
    """
    T = len(grid)
    P = len(a_idx)
    vis = np.empty((P, T), dtype=bool)
    chunk = max(1, 2_000_000 // max(P, 1))
    for lo in range(0, T, chunk):
        tt = grid[lo: lo + chunk]
        if grid_eval is not None:
            v = grid_eval(tt)
        else:
            v = f(np.repeat(a_idx, len(tt)), np.repeat(b_idx, len(tt)),
                  np.tile(tt, P)).reshape(P, len(tt))
        vis[:, lo: lo + len(tt)] = v > 0
    p, i0, i1 = _edges(vis)
    a, b = a_idx[p], b_idx[p]
    start = grid[i0].astype(float)
    end = np.minimum(grid[i1] + (grid[1] - grid[0]), horizon).astype(float)
    # Refine rises that are not at t = 0 and sets that are not at the horizon.
    r = i0 > 0
    start[r] = _bisect(f, a[r], b[r], grid[i0[r] - 1], grid[i0[r]], True, tol)
    s = i1 < T - 1
    end[s] = _bisect(f, a[s], b[s], grid[i1[s]], grid[i1[s] + 1], False, tol)
    return a, b, start, end


def isl_pairs(const, topology: str = "grid") -> np.ndarray:
    """Candidate ISL pairs ``(i, j)`` with ``i < j``.

    ``ring``: the two intra-plane neighbours. ``grid``: ring plus the same slot in the adjacent
    planes (the "+Grid" topology). ``all``: every pair (limited by range and Earth blockage).
    """
    S = const.n_sats
    plane, slot = const.plane, const.slot
    pairs = set()
    if topology == "all":
        return np.array([(i, j) for i in range(S) for j in range(i + 1, S)], int).reshape(-1, 2)
    if topology not in ("ring", "grid"):
        raise ValueError("ISL topology must be 'ring', 'grid' or 'all'")
    lookup = {(int(p), int(s)): i for i, (p, s) in enumerate(zip(plane, slot))}
    n_planes = int(plane.max()) + 1
    for i in range(S):
        p, s = int(plane[i]), int(slot[i])
        n_in = int((plane == p).sum())
        if n_in > 1:
            j = lookup[(p, (s + 1) % n_in)]
            if j != i:
                pairs.add((min(i, j), max(i, j)))
        if topology == "grid" and n_planes > 1:
            q = (p + 1) % n_planes
            if (q, s) in lookup and q != p:
                j = lookup[(q, s)]
                pairs.add((min(i, j), max(i, j)))
    return np.array(sorted(pairs), int).reshape(-1, 2)


def compile_plan(const, epoch: Epoch, horizon_s: float, dt_s: float = 10.0, tol_s: float = 0.01,
                 stations=None, sites=None, isl: dict | None = None, sun: bool = True
                 ) -> ContactPlan:
    """Compile the contact plan of a scenario.

    ``stations`` and ``sites`` are :class:`~astrafed.contact.ground.GroundSites`; ``isl`` is
    ``{"topology": "grid", "max_range_km": 5000, "graze_km": 80}`` or ``None``.
    """
    grid = np.arange(0.0, horizon_s + 1e-9, dt_s)
    S = const.n_sats
    rows = []
    for kind, gs in ((KIND_GS, stations), (KIND_SITE, sites)):
        if gs is None or len(gs) == 0:
            continue
        f = gs_margin(const, epoch, gs.ecef, np.deg2rad(gs.min_elev_deg))
        a_idx = np.repeat(np.arange(S), len(gs))
        b_idx = np.tile(np.arange(len(gs)), S)
        ecef, sin_min = gs.ecef, np.sin(np.deg2rad(gs.min_elev_deg))

        def ge(tt, ecef=ecef, sin_min=sin_min):
            r = eci_to_ecef(const.positions(tt), epoch.gmst(tt)[None, :])  # (S, T, 3)
            rho = r[:, None, :, :] - ecef[None, :, None, :]  # (S, G, T, 3)
            up = ecef / np.linalg.norm(ecef, axis=-1, keepdims=True)
            el = np.einsum("sgtk,gk->sgt", rho, up) / np.linalg.norm(rho, axis=-1)
            return (el - sin_min[None, :, None]).reshape(-1, len(tt))

        a, b, s, e = _windows(f, a_idx, b_idx, grid, horizon_s, tol_s, ge)
        rows.append((np.full(len(a), kind), a, b, s, e))
    if isl:
        pairs = isl_pairs(const, isl.get("topology", "grid"))
        if len(pairs):
            rmax, graze = float(isl.get("max_range_km", 5000.0)), float(isl.get("graze_km", 80.0))
            f = isl_margin(const, rmax, graze)

            def ge(tt, pairs=pairs, rmax=rmax, graze=graze):
                r = const.positions(tt)
                return _isl_margin_vec(r[pairs[:, 0]], r[pairs[:, 1]], rmax, graze)

            a, b, s, e = _windows(f, pairs[:, 0], pairs[:, 1], grid, horizon_s, tol_s, ge)
            # Store both directions so per-satellite queries see every link.
            rows.append((np.full(len(a), KIND_ISL), a, b, s, e))
            rows.append((np.full(len(a), KIND_ISL), b, a, s, e))
    if sun:
        f = sun_margin(const, epoch)
        a_idx = np.arange(S)

        a, b, s, e = _windows(f, a_idx, np.full(S, -1), grid, horizon_s, tol_s,
                              lambda tt: _sun_grid(const, epoch, tt))
        rows.append((np.full(len(a), KIND_SUN), a, b, s, e))
    if not rows:
        z = np.zeros(0)
        return ContactPlan(z.astype(int), z.astype(int), z.astype(int), z, z, horizon_s)
    cat = [np.concatenate([r[i] for r in rows]) for i in range(5)]
    return ContactPlan(cat[0].astype(int), cat[1].astype(int), cat[2].astype(int), cat[3], cat[4],
                       float(horizon_s), meta={"dt_s": dt_s, "tol_s": tol_s})


def shadow_check(const, epoch: Epoch, t: np.ndarray) -> np.ndarray:
    """Boolean ``(S, T)`` umbra flags on a grid, for testing the sun windows."""
    r = const.positions(t)
    return in_shadow(r, epoch.sun_direction(t)[None, :, :])
