"""Validation of the physical layer against closed forms (``astrafed check``).

Every check compiles a scenario with the public API and compares a measured quantity with its
textbook expression; ``run()`` returns one row per check with the measured worst error and the
tolerance that ``--check`` (and continuous integration) enforces.

1. Overhead-pass duration ``2 lambda / (n - omega_E)``, ``lambda = arccos(R_E cos e / r) - e``
   (equatorial site, prograde equatorial orbit, rotating Earth).
2. Doppler at the horizon of that pass, ``f_c r (n - omega_E) R_E cos e / (c r)``.
3. Eclipse fraction of a circular orbit, ``arccos(sqrt(h^2 + 2 R_E h) / (r cos beta)) / pi``
   (cylindrical shadow; Vallado, Sec. 5.3).
4. Sun-synchronous nodal drift, 360 deg per tropical year.
5. Intra-plane ISL: range ``2 r sin(pi/N)`` and Earth blockage iff ``r cos(pi/N) < R_E + h_g``.
6. Rise/set refinement against brute-force sampling at 1 ms.
7. Kepler + J2 contact plan against an SGP4 plan of the same shell (needs ``sgp4``).
8. Over-the-air aggregation: noise-only error against ``L c^2 / (eta K^2 |mean|^2)``.
"""

from __future__ import annotations

import numpy as np

from astrafed.contact.ground import GroundSites
from astrafed.contact.plan import KIND_GS, KIND_ISL, KIND_SUN, compile_plan, gs_margin
from astrafed.core.registry import register
from astrafed.orbits.constants import C_KM_S, DAY_S, MU, OMEGA_E, R_E
from astrafed.orbits.constellation import elements, walker_delta
from astrafed.orbits.frames import Epoch
from astrafed.orbits.kepler import sun_synchronous_inclination

EPOCH = "2026-03-20T12:00:00"


def _site(lat=0.0, lon=0.0, el=10.0) -> GroundSites:
    return GroundSites(["site"], np.array([lat]), np.array([lon]), 0.0, el)


def pass_duration(alt_km: float, el_deg: float) -> tuple[float, float]:
    """(compiled, closed-form) duration of the first overhead pass in seconds."""
    r = R_E + alt_km
    n = np.sqrt(MU / r**3)
    e = np.deg2rad(el_deg)
    lam = np.arccos(R_E * np.cos(e) / r) - e
    closed = 2 * lam / (n - OMEGA_E)
    const = elements(altitude_km=alt_km, inc_deg=0.0, m0_deg=-np.rad2deg(lam) - 30, j2=False)
    ep = Epoch(EPOCH, earth_rotation=True)
    # Put the site under the orbit: longitude = right ascension of the sub-point at t=0 - GMST.
    lon = -np.rad2deg(ep.gmst(0.0))
    plan = compile_plan(const, ep, 4 * 3600, dt_s=10, tol_s=1e-3, stations=_site(0, lon, el_deg),
                        sun=False)
    rows = plan.select(KIND_GS)
    first = rows[np.argmin(plan.start[rows])]
    return float(plan.duration[first]), float(closed)


def horizon_doppler(alt_km: float, el_deg: float, freq_hz: float = 2e9) -> tuple[float, float]:
    """(simulated, closed-form) Doppler magnitude at the rise of an overhead pass, Hz."""
    from astrafed.ota import sat_ecef_state

    r = R_E + alt_km
    n = np.sqrt(MU / r**3)
    e = np.deg2rad(el_deg)
    closed = freq_hz * r * (n - OMEGA_E) * R_E * np.cos(e) / (C_KM_S * r)
    lam = np.arccos(R_E * np.cos(e) / r) - e
    const = elements(altitude_km=alt_km, inc_deg=0.0, m0_deg=-np.rad2deg(lam) - 30, j2=False)
    ep = Epoch(EPOCH, earth_rotation=True)
    lon = -np.rad2deg(ep.gmst(0.0))
    site = _site(0, lon, el_deg)
    plan = compile_plan(const, ep, 4 * 3600, dt_s=10, tol_s=1e-4, stations=site, sun=False)
    t_rise = float(plan.start[plan.select(KIND_GS)].min())
    rs, vs = sat_ecef_state(const, ep, 0, np.array([t_rise]))
    los = rs[0] - site.ecef[0]
    f = -freq_hz * (los / np.linalg.norm(los)) @ vs[0] / C_KM_S
    return float(abs(f)), float(closed)


def eclipse_fraction(alt_km: float, inc_deg: float, raan_deg: float = 0.0,
                     with_beta: bool = False) -> tuple[float, ...]:
    """(compiled, closed-form) umbra fraction over one orbit, plus the Sun angle in deg."""
    r = R_E + alt_km
    T = 2 * np.pi * np.sqrt(r**3 / MU)
    const = elements(altitude_km=alt_km, inc_deg=inc_deg, raan_deg=raan_deg, j2=False)
    ep = Epoch(EPOCH, earth_rotation=True)
    plan = compile_plan(const, ep, 3 * T, dt_s=5, tol_s=1e-3, sun=True)
    rows = plan.select(KIND_SUN)
    lit = float(plan.duration[rows].sum())
    sim = 1 - lit / (3 * T)
    rr, vv = const.state(np.array([1.5 * T]))
    h = np.cross(rr[0, 0], vv[0, 0])
    beta = np.arcsin(np.dot(h / np.linalg.norm(h), ep.sun_direction(1.5 * T)))
    h_alt = r - R_E
    arg = np.sqrt(h_alt**2 + 2 * R_E * h_alt) / (r * np.cos(beta))
    closed = float(np.arccos(min(arg, 1.0)) / np.pi)
    return (sim, closed, float(np.rad2deg(beta))) if with_beta else (sim, closed)


def sso_drift(alt_km: float = 550.0) -> tuple[float, float]:
    """(measured, expected) nodal drift in deg/day of the sun-synchronous orbit."""
    inc = np.rad2deg(sun_synchronous_inclination(alt_km))
    const = elements(altitude_km=alt_km, inc_deg=inc, j2=True)
    T = float(const.orbits.period[0])
    raan = []
    for t0 in (0.0, 10 * DAY_S):  # plane fitted to the positions of one full orbit
        r = const.positions(t0 + np.linspace(-T / 2, T / 2, 721))[0]
        nrm = np.linalg.svd(r - r.mean(axis=0))[2][-1]
        nrm = nrm if nrm[2] * np.cos(np.deg2rad(inc)) >= 0 else -nrm
        raan.append(np.arctan2(nrm[0], -nrm[1]))
    drift = np.rad2deg(np.unwrap(raan)[1] - np.unwrap(raan)[0]) / 10
    return float(drift), 360.0 / 365.2421897


def isl_ring(alt_km: float, n: int, graze_km: float = 80.0) -> tuple[bool, bool, float, float]:
    """(link found, expected, mean range, closed-form range) for one plane of ``n``."""
    const = walker_delta(n, 1, alt_km, 53.0, 0, j2=False)
    ep = Epoch(EPOCH)
    plan = compile_plan(const, ep, 3600, dt_s=30, isl={"topology": "ring", "max_range_km": 1e5,
                                                        "graze_km": graze_km}, sun=False)
    r = R_E + alt_km
    expect = r * np.cos(np.pi / n) > R_E + graze_km
    found = len(plan.select(KIND_ISL)) > 0
    rr = const.positions(np.array([0.0]))
    d = float(np.linalg.norm(rr[1, 0] - rr[0, 0]))
    return found, bool(expect), d, float(2 * r * np.sin(np.pi / n))


def refinement_error(dt_s: float = 10.0, tol_s: float = 0.01) -> float:
    """Worst rise/set error (s) of a one-day Walker plan against 1-ms brute force."""
    const = walker_delta(12, 3, 550, 53, 1)
    ep = Epoch(EPOCH)
    gs = _site(53.08, 8.80, 10.0)
    plan = compile_plan(const, ep, DAY_S, dt_s=dt_s, tol_s=tol_s, stations=gs, sun=False)
    f = gs_margin(const, ep, gs.ecef, np.deg2rad(gs.min_elev_deg))
    worst = 0.0
    for row in plan.select(KIND_GS):
        for t_edge in (plan.start[row], plan.end[row]):
            if t_edge <= 0 or t_edge >= plan.horizon:
                continue
            tt = np.arange(t_edge - 2 * dt_s, t_edge + 2 * dt_s, 1e-3)
            v = f(np.full(len(tt), plan.a[row]), np.zeros(len(tt), int), tt) > 0
            flips = np.flatnonzero(np.diff(v.astype(int)) != 0)
            if len(flips):
                true_edge = tt[flips[np.argmin(np.abs(tt[flips] - t_edge))]] + 5e-4
                worst = max(worst, abs(true_edge - t_edge))
    return worst


def sgp4_agreement(hours: float = 24.0) -> dict[str, float]:
    """Kepler + J2 plan vs SGP4 plan of the same Walker shell (no drag)."""
    from sgp4.api import WGS84, Satrec

    from astrafed.orbits.constellation import TLEConstellation

    shell = walker_delta(12, 3, 550, 53, 1)
    ep = Epoch(EPOCH)
    o = shell.orbits
    sats = []
    for k in range(shell.n_sats):
        s = Satrec()
        s.sgp4init(WGS84, "i", k + 1, ep.jd - 2433281.5, 0.0, 0.0, 0.0, float(o.e[k]),
                   float(o.argp[k]), float(o.inc[k]), float(o.m0[k]),
                   float(o.mean_motion[k] * 60.0), float(o.raan[k]))
        sats.append(s)
    tle = TLEConstellation.__new__(TLEConstellation)
    from sgp4.api import SatrecArray

    tle._sats, tle._arr, tle.epoch_jd = sats, SatrecArray(sats), ep.jd
    tle.plane, tle.slot, tle.names = shell.plane, shell.slot, shell.names
    gs = _site(53.08, 8.80, 10.0)
    pa = compile_plan(shell, ep, hours * 3600, stations=gs, sun=False)
    pb = compile_plan(tle, ep, hours * 3600, stations=gs, sun=False)
    d = []
    for k in range(shell.n_sats):
        ra, rb = pa.select(KIND_GS, k), pb.select(KIND_GS, k)
        for row in ra:
            if len(rb) == 0:
                continue
            j = rb[np.argmin(np.abs(pb.start[rb] - pa.start[row]))]
            d.append(abs(pb.start[j] - pa.start[row]))
            d.append(abs(pb.end[j] - pa.end[row]))
    d = np.array(d)
    ta = pa.duration[pa.select(KIND_GS)].sum()
    tb = pb.duration[pb.select(KIND_GS)].sum()
    return {"median_edge_s": float(np.median(d)), "max_edge_s": float(d.max()),
            "contact_time_rel": float(abs(ta - tb) / tb), "windows_a": len(pa), "windows_b": len(pb)}


def aircomp_noise(trials: int = 200, K: int = 20, d: int = 2000, seed: int = 0) -> tuple[float, float]:
    """(simulated, closed-form) noise-only aggregation NMSE with perfect synchronisation."""
    from astrafed.ota import AirCompUplink

    up = AirCompUplink(ephem_pos_err_m=0, ephem_vel_err_mps=0, cfo_ppm=0, pilot_snr_db=300)
    rng = np.random.default_rng(seed)
    deltas = rng.standard_normal((K, d)) * 0.01 + 0.005
    snr = 10 ** (rng.uniform(0, 10, K) / 10)
    real = {"snr": snr, "resid_hz": np.zeros(K), "amp": np.ones(K)}
    sims, anas = [], []
    for _ in range(trials):
        _, info = up.aggregate(deltas, real, rng)
        sims.append(info["nmse"])
        anas.append(info["nmse_analytic"])
    return float(np.mean(sims)), float(np.mean(anas))


@register("reproduction", "physics")
def run(fast: bool = False) -> list[dict]:
    rows: list[dict] = []

    def add(name, err, tol, detail):
        rows.append({"check": name, "error": float(err), "tol": float(tol), "ok": bool(err <= tol),
                     "detail": detail})

    alts = (400, 800, 1200) if fast else (400, 550, 800, 1000, 1200)
    errs = []
    for a in alts:
        for el in (0.0, 10.0, 25.0):
            sim, cf = pass_duration(a, el)
            errs.append(abs(sim - cf))
    add("pass_duration", max(errs), 0.05, "max |sim - closed| (s) over altitudes and masks")
    errs = []
    for a in alts:
        sim, cf = horizon_doppler(a, 10.0)
        errs.append(abs(sim - cf) / cf)
    add("horizon_doppler", max(errs), 1e-3, "max relative error")
    errs = []
    for a in alts:
        for inc, raan in ((0.0, 0.0), (53.0, 0.0), (97.6, 45.0), (97.6, 60.0)):
            sim, cf = eclipse_fraction(a, inc, raan)
            errs.append(abs(sim - cf))
    add("eclipse_fraction", max(errs), 2e-3, "max |sim - closed| (fraction of orbit)")
    m, e = sso_drift()
    add("sso_drift", abs(m - e) / e, 1e-3, f"{m:.6f} vs {e:.6f} deg/day")
    bad, rel = 0, []
    for n in (6, 8, 10, 12, 20):
        found, expect, dd, dc = isl_ring(550.0, n)
        bad += found != expect
        rel.append(abs(dd - dc) / dc)
    add("isl_ring", bad + max(rel), 1e-9, "blockage decisions wrong + max relative range error")
    add("refinement", refinement_error(), 0.012, "worst rise/set error vs 1-ms sampling (s)")
    try:
        ag = sgp4_agreement(6.0 if fast else 24.0)
        add("sgp4_agreement", ag["median_edge_s"], 5.0,
            f"median {ag['median_edge_s']:.2f} s, max {ag['max_edge_s']:.1f} s, "
            f"contact time {100 * ag['contact_time_rel']:.2f} %")
    except ImportError:  # pragma: no cover
        rows.append({"check": "sgp4_agreement", "error": np.nan, "tol": 5.0, "ok": True,
                     "detail": "skipped (sgp4 not installed)"})
    s, a = aircomp_noise(80 if fast else 400)
    add("aircomp_noise", abs(s - a) / a, 0.05, f"{s:.3e} vs {a:.3e}")
    return rows
