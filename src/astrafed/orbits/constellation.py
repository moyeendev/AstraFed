"""Constellations: Walker delta/star shells, explicit elements and TLE catalogues.

Every constellation exposes ``state(t, idx=None) -> (r, v)`` in ECI, the number of satellites,
and per-satellite ``plane`` and ``slot`` indices that the inter-satellite-link topologies use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from astrafed.core.registry import register
from astrafed.orbits.constants import R_E
from astrafed.orbits.kepler import KeplerOrbits


@dataclass
class Shell:
    """One Walker shell ``i: T/P/F`` at ``altitude_km``.

    ``pattern="delta"`` spreads the ``P`` planes over 360 deg of RAAN, ``"star"`` over 180 deg
    (polar constellations such as Iridium). ``F`` is the phasing factor: satellites in adjacent
    planes are offset in argument of latitude by ``360 F / T`` deg.
    """

    n_sats: int
    n_planes: int
    altitude_km: float
    inc_deg: float
    phasing: int = 1
    pattern: str = "delta"
    raan0_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.n_sats % self.n_planes:
            raise ValueError("n_sats must be a multiple of n_planes")
        if not 0 <= self.phasing < self.n_planes:
            raise ValueError("phasing factor F must satisfy 0 <= F < n_planes")
        if self.pattern not in ("delta", "star"):
            raise ValueError("pattern must be 'delta' or 'star'")

    def elements(self) -> dict[str, np.ndarray]:
        S, P = self.n_sats // self.n_planes, self.n_planes
        spread = 360.0 if self.pattern == "delta" else 180.0
        plane = np.repeat(np.arange(P), S)
        slot = np.tile(np.arange(S), P)
        raan = np.deg2rad(self.raan0_deg + spread * plane / P)
        u = 2 * np.pi * slot / S + 2 * np.pi * self.phasing * plane / self.n_sats
        return {"a": np.full(self.n_sats, R_E + self.altitude_km), "e": np.zeros(self.n_sats),
                "inc": np.full(self.n_sats, np.deg2rad(self.inc_deg)), "raan": raan,
                "argp": np.zeros(self.n_sats), "m0": np.mod(u, 2 * np.pi),
                "plane": plane, "slot": slot}


@dataclass
class Constellation:
    """Satellites on Keplerian + J2 orbits, built from one or more shells or explicit elements."""

    orbits: KeplerOrbits
    plane: np.ndarray
    slot: np.ndarray
    names: list[str] = field(default_factory=list)
    shells: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.plane = np.asarray(self.plane, dtype=int)
        self.slot = np.asarray(self.slot, dtype=int)
        if not self.names:
            self.names = [f"sat{p}-{s}" for p, s in zip(self.plane, self.slot)]

    @property
    def n_sats(self) -> int:
        return self.orbits.n_sats

    @property
    def n_planes(self) -> int:
        return int(self.plane.max()) + 1

    def state(self, t, idx=None):
        return self.orbits.state(t, idx)

    def positions(self, t) -> np.ndarray:
        return self.orbits.state(t)[0]

    def altitude_km(self) -> np.ndarray:
        return self.orbits.a - R_E

    @classmethod
    def from_shells(cls, shells: list[Shell | dict], j2: bool = True) -> Constellation:
        parts, plane_off = [], 0
        specs = []
        for sh in shells:
            sh = sh if isinstance(sh, Shell) else Shell(**sh)
            el = sh.elements()
            el["plane"] = el["plane"] + plane_off
            plane_off += sh.n_planes
            parts.append(el)
            specs.append(sh.__dict__.copy())
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        orb = KeplerOrbits(cat["a"], cat["e"], cat["inc"], cat["raan"], cat["argp"], cat["m0"],
                           j2=j2)
        return cls(orb, cat["plane"], cat["slot"], shells=specs)


@register("constellation", "walker_delta")
def walker_delta(n_sats: int, n_planes: int, altitude_km: float, inc_deg: float,
                 phasing: int = 1, raan0_deg: float = 0.0, j2: bool = True) -> Constellation:
    """Walker delta shell ``inc: n_sats/n_planes/phasing`` (e.g. Starlink-like 53 deg shells)."""
    return Constellation.from_shells([Shell(n_sats, n_planes, altitude_km, inc_deg, phasing,
                                            "delta", raan0_deg)], j2=j2)


@register("constellation", "walker_star")
def walker_star(n_sats: int, n_planes: int, altitude_km: float, inc_deg: float = 86.4,
                phasing: int = 1, raan0_deg: float = 0.0, j2: bool = True) -> Constellation:
    """Walker star (polar) shell, RAAN spread over 180 deg (e.g. Iridium 66/6)."""
    return Constellation.from_shells([Shell(n_sats, n_planes, altitude_km, inc_deg, phasing,
                                            "star", raan0_deg)], j2=j2)


@register("constellation", "shells")
def shells(shells: list[dict], j2: bool = True) -> Constellation:
    """Several Walker shells in one constellation (plane indices are made unique)."""
    return Constellation.from_shells(shells, j2=j2)


@register("constellation", "elements")
def elements(altitude_km, inc_deg, raan_deg=0.0, m0_deg=0.0, e=0.0, argp_deg=0.0,
             plane=None, j2: bool = True) -> Constellation:
    """Explicit mean elements (lists broadcast against each other)."""
    alt = np.atleast_1d(np.asarray(altitude_km, float))
    arrs = np.broadcast_arrays(alt, np.atleast_1d(inc_deg), np.atleast_1d(raan_deg),
                               np.atleast_1d(m0_deg), np.atleast_1d(e), np.atleast_1d(argp_deg))
    alt, inc, raan, m0, ecc, argp = (np.asarray(x, float) for x in arrs)
    orb = KeplerOrbits(R_E + alt, ecc, np.deg2rad(inc), np.deg2rad(raan), np.deg2rad(argp),
                       np.deg2rad(m0), j2=j2)
    pl = np.arange(len(alt)) if plane is None else np.asarray(plane, int)
    return Constellation(orb, pl, np.zeros(len(alt), int))


class TLEConstellation:
    """Satellites from two-line element sets, propagated with SGP4 (needs ``pip install sgp4``).

    ``epoch`` must be the scenario epoch so that ``t = 0`` is the same instant for every
    component. Planes are inferred by clustering RAAN in ``plane_tol_deg`` bins.
    """

    def __init__(self, tles: list[tuple[str, str]] | str, epoch_jd: float,
                 names: list[str] | None = None, plane_tol_deg: float = 2.0) -> None:
        try:
            from sgp4.api import Satrec, SatrecArray
        except ImportError as exc:  # pragma: no cover - exercised only without sgp4
            raise ImportError("TLE propagation needs the optional 'sgp4' package") from exc
        if isinstance(tles, str):
            tles = _read_tle_text(tles)
        self._sats = [Satrec.twoline2rv(l1, l2) for l1, l2 in tles]
        self._arr = SatrecArray(self._sats)
        self.epoch_jd = float(epoch_jd)
        self.names = names or [f"tle{i}" for i in range(len(self._sats))]
        raan = np.rad2deg([s.nodeo for s in self._sats])
        order = np.argsort(raan)
        plane = np.zeros(len(raan), int)
        p = 0
        for a, b in zip(order[:-1], order[1:]):
            if raan[b] - raan[a] > plane_tol_deg:
                p += 1
            plane[b] = p
        self.plane = plane
        self.slot = np.zeros(len(raan), int)
        for pl in np.unique(plane):
            members = np.where(plane == pl)[0]
            mo = np.rad2deg([self._sats[i].mo + self._sats[i].argpo for i in members]) % 360
            self.slot[members[np.argsort(mo)]] = np.arange(len(members))

    @property
    def n_sats(self) -> int:
        return len(self._sats)

    @property
    def n_planes(self) -> int:
        return int(self.plane.max()) + 1

    def altitude_km(self) -> np.ndarray:
        return np.array([s.a * R_E - R_E for s in self._sats])

    def state(self, t, idx=None):
        t = np.asarray(t, dtype=float)
        jd = self.epoch_jd + t / 86400.0
        jd_i, fr = np.floor(jd), jd - np.floor(jd)
        if idx is None:
            err, r, v = self._arr.sgp4(np.atleast_1d(jd_i), np.atleast_1d(fr))
            return r, v
        idx = np.asarray(idx, int)
        jd_i, fr = np.broadcast_to(jd_i, idx.shape), np.broadcast_to(fr, idx.shape)
        r = np.empty(idx.shape + (3,))
        v = np.empty(idx.shape + (3,))
        for q, (i, a, b) in enumerate(zip(idx, jd_i, fr)):
            _, rr, vv = self._sats[i].sgp4(a, b)
            r[q], v[q] = rr, vv
        return r, v

    def positions(self, t) -> np.ndarray:
        return self.state(t)[0]


def _read_tle_text(text: str) -> list[tuple[str, str]]:
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    out = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            out.append((lines[i], lines[i + 1]))
            i += 2
        else:
            i += 1
    return out


@register("constellation", "tle")
def tle(path: str | None = None, text: str | None = None, *, epoch_jd: float) -> TLEConstellation:
    """TLE catalogue from a file or a string, propagated by SGP4."""
    if (path is None) == (text is None):
        raise ValueError("give exactly one of 'path' or 'text'")
    if path is not None:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    return TLEConstellation(text or "", epoch_jd)
