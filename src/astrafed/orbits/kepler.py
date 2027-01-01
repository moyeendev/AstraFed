"""Vectorised Keplerian propagation with secular J2 drift.

The mean elements drift linearly in time under the first-order secular J2 rates
(Vallado, *Fundamentals of Astrodynamics and Applications*, Sec. 9.6):

    dOmega/dt = -3/2 n J2 (R_E/p)^2 cos i
    domega/dt =  3/4 n J2 (R_E/p)^2 (5 cos^2 i - 1)
    dM/dt     =  n [1 + 3/4 J2 (R_E/p)^2 sqrt(1-e^2) (3 cos^2 i - 1)]

and positions follow from Kepler's equation, solved by Newton iterations for all satellites and
times at once. This is the accuracy class of contact-plan studies (km over days); for
catalogue objects use :class:`astrafed.orbits.TLEConstellation`, which runs SGP4.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astrafed.orbits.constants import DAY_S, J2, MU, R_E


@dataclass
class KeplerOrbits:
    """A set of ``S`` orbits given by mean elements at ``t = 0``.

    Arrays have shape ``(S,)``: semi-major axis ``a`` (km), eccentricity ``e``, inclination
    ``inc``, right ascension of the ascending node ``raan``, argument of perigee ``argp`` and mean
    anomaly ``m0`` (rad). ``j2=False`` gives the pure two-body problem.
    """

    a: np.ndarray
    e: np.ndarray
    inc: np.ndarray
    raan: np.ndarray
    argp: np.ndarray
    m0: np.ndarray
    j2: bool = True

    def __post_init__(self) -> None:
        arrs = [np.atleast_1d(np.asarray(x, dtype=float)) for x in
                (self.a, self.e, self.inc, self.raan, self.argp, self.m0)]
        S = max(len(x) for x in arrs)
        self.a, self.e, self.inc, self.raan, self.argp, self.m0 = (np.broadcast_to(x, (S,)).copy()
                                                                   for x in arrs)
        if np.any(self.a <= R_E):
            raise ValueError("semi-major axis must exceed the Earth radius")
        if np.any((self.e < 0) | (self.e >= 1)):
            raise ValueError("only closed orbits (0 <= e < 1) are supported")

    @property
    def n_sats(self) -> int:
        return len(self.a)

    @property
    def mean_motion(self) -> np.ndarray:
        return np.sqrt(MU / self.a**3)

    @property
    def period(self) -> np.ndarray:
        """Keplerian period in seconds."""
        return 2 * np.pi / self.mean_motion

    def secular_rates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(dRAAN/dt, dargp/dt, dM/dt)`` in rad/s."""
        n = self.mean_motion
        if not self.j2:
            z = np.zeros_like(n)
            return z, z, n
        p = self.a * (1 - self.e**2)
        k = J2 * (R_E / p) ** 2
        ci = np.cos(self.inc)
        draan = -1.5 * n * k * ci
        dargp = 0.75 * n * k * (5 * ci**2 - 1)
        dm = n * (1 + 0.75 * k * np.sqrt(1 - self.e**2) * (3 * ci**2 - 1))
        return draan, dargp, dm

    def state(self, t: np.ndarray | float, idx: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
        """ECI position (km) and velocity (km/s).

        With ``idx=None``, ``t`` has shape ``(T,)`` and the result ``(S, T, 3)``. With an index
        array ``idx`` of shape ``(Q,)`` and ``t`` of shape ``(Q,)``, satellite ``idx[q]`` is
        evaluated at ``t[q]`` and the result has shape ``(Q, 3)``.
        """
        t = np.asarray(t, dtype=float)
        if idx is None:
            sl = (slice(None), None)
            tt = np.atleast_1d(t)[None, :]
            sel = slice(None)
        else:
            sel = np.asarray(idx, dtype=int)
            sl = (slice(None),)
            tt = np.broadcast_to(t, sel.shape)
        a, e, inc = self.a[sel][sl], self.e[sel][sl], self.inc[sel][sl]
        draan, dargp, dm = (x[sel][sl] for x in self.secular_rates())
        raan = self.raan[sel][sl] + draan * tt
        argp = self.argp[sel][sl] + dargp * tt
        M = np.mod(self.m0[sel][sl] + dm * tt, 2 * np.pi)
        E = _solve_kepler(M, e)
        cE, sE = np.cos(E), np.sin(E)
        sq = np.sqrt(1 - e**2)
        # Perifocal coordinates.
        xp, yp = a * (cE - e), a * sq * sE
        edot = dm / (1 - e * cE)
        vxp, vyp = -a * sE * edot, a * sq * cE * edot
        cO, sO, cw, sw, ci, si = (np.cos(raan), np.sin(raan), np.cos(argp), np.sin(argp),
                                  np.cos(inc), np.sin(inc))
        # Columns of the perifocal-to-ECI rotation.
        P = np.stack([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si], axis=-1)
        Q = np.stack([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si], axis=-1)
        r = xp[..., None] * P + yp[..., None] * Q
        v = vxp[..., None] * P + vyp[..., None] * Q
        # Secular drift of RAAN (about z) and of the perigee (about the orbit normal) rotates the
        # perifocal frame; add the transport velocity of both rotations.
        h = np.stack(np.broadcast_arrays(si * sO, -si * cO, ci), axis=-1)
        w = np.broadcast_to(dargp, h.shape[:-1])[..., None] * h
        w[..., 2] = w[..., 2] + draan
        v = v + np.cross(w, r)
        return r, v

    def positions(self, t: np.ndarray | float) -> np.ndarray:
        return self.state(t)[0]


def _solve_kepler(M: np.ndarray, e: np.ndarray, iters: int = 12) -> np.ndarray:
    E = np.where(e < 0.8, M, np.pi * np.ones_like(M))
    for _ in range(iters):
        f = E - e * np.sin(E) - M
        E = E - f / (1 - e * np.cos(E))
    return E


def sun_synchronous_inclination(altitude_km: float, e: float = 0.0) -> float:
    """Inclination (rad) whose J2 nodal drift equals the Earth's mean motion around the Sun."""
    a = R_E + altitude_km
    n = np.sqrt(MU / a**3)
    p = a * (1 - e**2)
    target = 2 * np.pi / (365.2421897 * DAY_S)
    cos_i = -target / (1.5 * n * J2 * (R_E / p) ** 2)
    if abs(cos_i) > 1:
        raise ValueError("no sun-synchronous inclination at this altitude")
    return float(np.arccos(cos_i))
