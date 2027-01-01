import numpy as np
import pytest

from astrafed.orbits import MU, R_E, Epoch, KeplerOrbits, sun_synchronous_inclination
from astrafed.orbits.constellation import Shell, elements, shells, walker_delta, walker_star
from astrafed.orbits.frames import ecef_to_eci, eci_to_ecef, elevation, geodetic_to_ecef, in_shadow


def test_velocity_is_derivative_of_position():
    c = elements(altitude_km=[550, 700], inc_deg=[53, 98], e=[0.0, 0.05], argp_deg=[0, 40])
    t = np.array([123.0, 5000.0])
    r, v = c.state(t)
    h = 1e-3
    r2, _ = c.state(t + h)
    r1, _ = c.state(t - h)
    np.testing.assert_allclose((r2 - r1) / (2 * h), v, atol=1e-6)


def test_two_body_conserves_energy_and_radius():
    c = elements(altitude_km=800, inc_deg=45, e=0.1, j2=False)
    r, v = c.state(np.linspace(0, 20000, 50))
    a = R_E + 800
    eps = 0.5 * np.sum(v**2, -1) - MU / np.linalg.norm(r, axis=-1)
    np.testing.assert_allclose(eps, -MU / (2 * a), rtol=1e-10)


def test_period_returns_to_start():
    c = elements(altitude_km=600, inc_deg=30, j2=False)
    T = float(c.orbits.period[0])
    r = c.positions(np.array([0.0, T]))
    np.testing.assert_allclose(r[0, 0], r[0, 1], atol=1e-6)


def test_index_mode_matches_grid_mode():
    c = walker_delta(12, 3, 550, 53, 1)
    t = np.array([10.0, 300.0])
    r, v = c.state(t)
    ri, vi = c.state(np.full(12, 300.0), np.arange(12))
    np.testing.assert_allclose(ri, r[:, 1])
    np.testing.assert_allclose(vi, v[:, 1])


def test_walker_geometry():
    c = walker_delta(24, 4, 550, 53, 1)
    assert c.n_sats == 24 and c.n_planes == 4
    raan = np.rad2deg(c.orbits.raan.reshape(4, 6)[:, 0])
    np.testing.assert_allclose(raan, [0, 90, 180, 270])
    s = walker_star(66, 6, 780)
    np.testing.assert_allclose(np.rad2deg(s.orbits.raan.reshape(6, 11)[:, 0]), np.arange(6) * 30)
    # Phasing: adjacent planes offset by 360 F / T degrees.
    du = np.rad2deg(c.orbits.m0[6] - c.orbits.m0[0])
    assert du == pytest.approx(360 / 24)


def test_shell_validation_and_multishell():
    with pytest.raises(ValueError):
        Shell(10, 3, 550, 53)
    with pytest.raises(ValueError):
        Shell(12, 3, 550, 53, phasing=3)
    c = shells([{"n_sats": 4, "n_planes": 2, "altitude_km": 550, "inc_deg": 53},
                {"n_sats": 6, "n_planes": 3, "altitude_km": 1100, "inc_deg": 87}])
    assert c.n_sats == 10 and c.n_planes == 5
    with pytest.raises(ValueError):
        KeplerOrbits([6000.0], [0], [0], [0], [0], [0])


def test_sun_synchronous_inclination():
    i = np.rad2deg(sun_synchronous_inclination(550))
    assert 97.4 < i < 97.8  # textbook value ~97.6 deg
    with pytest.raises(ValueError):
        sun_synchronous_inclination(8000)


def test_frames_round_trip_and_elevation():
    ep = Epoch("2026-01-01T00:00:00")
    r = np.random.default_rng(0).standard_normal((5, 3)) * 7000
    th = ep.gmst(np.arange(5) * 100.0)
    np.testing.assert_allclose(ecef_to_eci(eci_to_ecef(r, th), th), r, atol=1e-9)
    site = geodetic_to_ecef(10.0, 20.0)
    above = site * (R_E + 500) / R_E
    assert np.rad2deg(elevation(site, above)) == pytest.approx(90.0)
    assert Epoch(earth_rotation=False).gmst(1000.0) == 0.0


def test_gmst_and_sun_reference_values():
    # J2000.0: GMST 280.46 deg; Sun near RA 281 deg, Dec -23 deg.
    ep = Epoch("2000-01-01T12:00:00")
    assert np.rad2deg(ep.gmst(0.0)) % 360 == pytest.approx(280.46061837, abs=1e-6)
    s = ep.sun_direction(0.0)
    assert np.rad2deg(np.arcsin(s[2])) == pytest.approx(-23.0, abs=0.1)
    eq = Epoch("2026-03-20T14:46:00")  # March equinox: Sun on the equator
    assert abs(np.rad2deg(np.arcsin(eq.sun_direction(0.0)[2]))) < 0.05


def test_shadow():
    s = np.array([1.0, 0, 0])
    assert in_shadow(np.array([-7000.0, 0, 0]), s)
    assert not in_shadow(np.array([7000.0, 0, 0]), s)
    assert not in_shadow(np.array([-7000.0, 0, 7000.0]), s)


def test_tle_constellation():
    pytest.importorskip("sgp4")
    from astrafed.orbits.constellation import tle

    text = """ISS
1 25544U 98067A   26079.50000000  .00016717  00000-0  10270-3 0  9005
2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.50000000 10007
"""
    ep = Epoch("2026-03-20T12:00:00")
    c = tle(text=text, epoch_jd=ep.jd)
    r, v = c.state(np.array([0.0, 60.0]))
    alt = np.linalg.norm(r, axis=-1) - R_E
    assert np.all((alt > 350) & (alt < 450))
    ri, _ = c.state(np.array([60.0]), np.array([0]))
    np.testing.assert_allclose(ri[0], r[0, 1], atol=1e-6)
    with pytest.raises(ValueError):
        tle(epoch_jd=ep.jd)
