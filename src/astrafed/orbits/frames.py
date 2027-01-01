"""Time, Earth-fixed frames, ground sites and the Sun.

The Earth is a sphere of radius ``R_E`` that rotates at ``OMEGA_E`` about the z axis, which is
the model behind the closed-form pass geometry that the tests check against. ECI is treated as
the true-of-date frame of SGP4 (TEME); the sub-arcsecond difference is irrelevant to contact
plans.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from astrafed.orbits.constants import AU_KM, OMEGA_E, R_E


@dataclass(frozen=True)
class Epoch:
    """Simulation start in UTC. ``t`` in seconds since this epoch is the simulation clock."""

    iso: str = "2026-03-20T12:00:00"
    earth_rotation: bool = True

    @property
    def datetime(self) -> datetime:
        d = datetime.fromisoformat(self.iso.replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)

    @property
    def jd(self) -> float:
        """Julian date of the epoch."""
        d = self.datetime.astimezone(timezone.utc)
        unix = d.timestamp()
        return unix / 86400.0 + 2440587.5

    def gmst(self, t: np.ndarray | float) -> np.ndarray:
        """Greenwich mean sidereal angle (rad) at ``t`` seconds after the epoch."""
        t = np.asarray(t, dtype=float)
        if not self.earth_rotation:
            return np.zeros_like(t)
        T = (self.jd - 2451545.0) / 36525.0
        g0 = (280.46061837 + 360.98564736629 * (self.jd - 2451545.0) + 0.000387933 * T**2) % 360
        return np.deg2rad(g0) + OMEGA_E * t

    def sun_direction(self, t: np.ndarray | float) -> np.ndarray:
        """Unit ECI vector to the Sun, shape ``t.shape + (3,)`` (Astronomical Almanac, ~0.01 deg)."""
        t = np.asarray(t, dtype=float)
        n = self.jd - 2451545.0 + t / 86400.0
        L = np.deg2rad(280.460 + 0.9856474 * n)
        g = np.deg2rad(357.528 + 0.9856003 * n)
        lam = L + np.deg2rad(1.915) * np.sin(g) + np.deg2rad(0.020) * np.sin(2 * g)
        eps = np.deg2rad(23.439 - 4e-7 * n)
        s = np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], axis=-1)
        return s

    def sun_distance(self, t: np.ndarray | float) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        n = self.jd - 2451545.0 + t / 86400.0
        g = np.deg2rad(357.528 + 0.9856003 * n)
        return AU_KM * (1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g))


def eci_to_ecef(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Rotate ECI vectors ``r[..., 3]`` by ``-theta`` about z (``theta`` broadcasts over ``...``)."""
    c, s = np.cos(theta), np.sin(theta)
    x, y = r[..., 0], r[..., 1]
    return np.stack([c * x + s * y, -s * x + c * y, r[..., 2]], axis=-1)


def ecef_to_eci(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return eci_to_ecef(r, -theta)


def geodetic_to_ecef(lat_deg, lon_deg, alt_km=0.0) -> np.ndarray:
    """Earth-fixed position of sites on the spherical Earth, shape ``(..., 3)``."""
    lat, lon = np.deg2rad(np.asarray(lat_deg, float)), np.deg2rad(np.asarray(lon_deg, float))
    r = R_E + np.asarray(alt_km, float)
    return np.stack([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon),
                     r * np.sin(lat)], axis=-1)


def elevation(site_ecef: np.ndarray, sat_ecef: np.ndarray) -> np.ndarray:
    """Elevation angle (rad) of satellites above the local horizon of sites (broadcasting)."""
    rho = sat_ecef - site_ecef
    up = site_ecef / np.linalg.norm(site_ecef, axis=-1, keepdims=True)
    return np.arcsin(np.clip(np.sum(rho * up, axis=-1) / np.linalg.norm(rho, axis=-1), -1, 1))


def in_shadow(r_eci: np.ndarray, sun_dir: np.ndarray, model: str = "cylindrical") -> np.ndarray:
    """``True`` where a satellite at ``r_eci`` is in the Earth's shadow.

    ``cylindrical`` is the textbook umbra cylinder of radius ``R_E`` behind the Earth, which has
    the closed-form eclipse fraction that the tests check.
    """
    if model != "cylindrical":
        raise ValueError("only the cylindrical shadow model is implemented")
    proj = np.sum(r_eci * sun_dir, axis=-1)
    perp = np.linalg.norm(r_eci - proj[..., None] * sun_dir, axis=-1)
    return (proj < 0) & (perp < R_E)
