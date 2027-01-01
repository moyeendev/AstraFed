import numpy as np
import pytest

from astrafed.contact import KIND_GS, KIND_ISL, KIND_SUN, clusters, compile_plan, isl_pairs, stations
from astrafed.energy import BatteryModel, ComputeModel, EnergyState, Unlimited
from astrafed.link import FixedLink, RFLink, Transfers
from astrafed.orbits import Epoch
from astrafed.orbits.constellation import walker_delta
from astrafed.reproduce import checks


@pytest.fixture(scope="module")
def small():
    c = walker_delta(12, 3, 550, 53, 1)
    ep = Epoch()
    gs = stations(["bremen", "singapore"])
    plan = compile_plan(c, ep, 6 * 3600, stations=gs, isl={"topology": "grid",
                                                           "max_range_km": 8000}, sun=True)
    return c, ep, gs, plan


def test_plan_basic_properties(small):
    c, ep, gs, plan = small
    assert len(plan) > 0
    assert np.all(plan.end > plan.start)
    assert np.all((plan.start >= 0) & (plan.end <= plan.horizon))
    passes = plan.duration[plan.kind == KIND_GS]
    assert passes.max() < 600  # LEO passes last minutes
    # ISL windows are stored in both directions.
    isl = plan.select(KIND_ISL)
    pairs = {(int(a), int(b)) for a, b in zip(plan.a[isl], plan.b[isl])}
    assert all((b, a) in pairs for a, b in pairs)
    s = plan.summary()
    assert set(s) >= {"gs", "sun"}
    assert 0.5 < plan.sunlit_fraction(0) < 0.8


def test_next_window(small):
    _, _, _, plan = small
    row = plan.next_window(KIND_GS, 0, 0.0)
    assert row is not None and plan.a[row] == 0
    later = plan.next_window(KIND_GS, 0, plan.end[row])
    assert later is None or plan.start[later] >= plan.end[row] - 1e-9 or plan.end[later] > plan.end[row]
    assert plan.next_window(KIND_GS, 0, 1e9) is None


def test_isl_pairs():
    c = walker_delta(12, 3, 550, 53, 1)
    ring = isl_pairs(c, "ring")
    grid = isl_pairs(c, "grid")
    assert len(ring) == 12 and len(grid) == 24
    assert len(isl_pairs(c, "all")) == 66
    with pytest.raises(ValueError):
        isl_pairs(c, "mesh")


def test_closed_form_checks():
    d, cf = checks.pass_duration(550, 10)
    assert d == pytest.approx(cf, abs=0.01)
    f, fc = checks.horizon_doppler(550, 10)
    assert f == pytest.approx(fc, rel=1e-4)
    e, ec = checks.eclipse_fraction(550, 53)
    assert e == pytest.approx(ec, abs=2e-3)
    found, expect, d, dc = checks.isl_ring(550, 8)
    assert not found and not expect  # blocked by the Earth
    found, expect, d, dc = checks.isl_ring(550, 12)
    assert found and expect and d == pytest.approx(dc)
    assert checks.refinement_error() < 0.012
    m, e = checks.sso_drift()
    assert m == pytest.approx(e, rel=1e-3)


def test_sgp4_agreement():
    pytest.importorskip("sgp4")
    ag = checks.sgp4_agreement(6.0)
    assert ag["median_edge_s"] < 5.0 and ag["contact_time_rel"] < 0.05


def test_rf_link_budget():
    link = RFLink()
    near, far = link.rate_bps(np.array([600.0, 2500.0]), np.deg2rad([80.0, 10.0]))
    assert near > far > 0
    assert near <= link.max_rate_bps
    # 6 dB per doubling of range.
    s = link.snr_db(np.array([1000.0, 2000.0]))
    assert s[0] - s[1] == pytest.approx(20 * np.log10(2))
    assert FixedLink(5e6).rate_bps(np.ones(3)).tolist() == [5e6] * 3


def test_transfers_resumable(small):
    c, ep, gs, plan = small
    links = {KIND_GS: FixedLink(1e3), KIND_ISL: FixedLink(1e9)}
    tr = Transfers(plan, c, ep, {KIND_GS: gs.ecef}, links, resumable=True)
    rows = plan.select(KIND_GS, 0)
    first = rows[np.argmin(plan.start[rows])]
    cap = plan.duration[first] * 1e3
    t, row = tr.send(0, KIND_GS, cap * 0.5, 0.0)
    assert row == first
    assert t == pytest.approx(plan.start[first] + plan.duration[first] * 0.5, abs=0.1)
    # Larger than one pass: resumable finishes in a later window, non-resumable later still.
    t2, row2 = tr.send(0, KIND_GS, cap * 1.5, 0.0)
    assert plan.start[row2] > plan.start[first]
    tr2 = Transfers(plan, c, ep, {KIND_GS: gs.ecef}, links, resumable=False)
    r3 = tr2.send(0, KIND_GS, cap * 1.5, 0.0)
    assert r3 is None or r3[0] >= t2
    assert tr.send(0, KIND_GS, 1e30, 0.0) is None


def test_energy_waits_for_sun(small):
    c, ep, gs, plan = small
    m = BatteryModel(capacity_wh=10, initial_soc=0.0, reserve_soc=0.2, solar_w=50, bus_w=10,
                     train_w=30)
    es = EnergyState(m, plan, c.n_sats)
    t = es.ready_time(0, 0.0, 300.0)
    assert t > 0
    need = 0.2 * es.cap + 40 * 300
    es.advance(0, t)
    assert es.soc[0] == pytest.approx(need, rel=1e-6)
    es.train(0, t, 300.0)
    assert es.used[0] == pytest.approx(30 * 300)
    # Starting time lies in sunlight.
    sun = plan.select(KIND_SUN, 0)
    assert np.any((plan.start[sun] <= t) & (plan.end[sun] >= t))
    u = EnergyState(Unlimited(), plan, c.n_sats)
    assert u.ready_time(0, 5.0, 1e6) == 5.0
    with pytest.raises(ValueError):
        BatteryModel(reserve_soc=1.5)


def test_compute_model():
    cm = ComputeModel(flops=1e9, overhead_s=0)
    assert cm.time(1000, 100, 2) == pytest.approx(6 * 1000 * 100 * 2 / 1e9)
    cm2 = ComputeModel(flops=1e9, overhead_s=0, flops_per_sample=3e9)
    assert cm2.time(10, 100, 1) == pytest.approx(300.0)
    sp = ComputeModel(heterogeneity=4).speeds(1000, np.random.default_rng(0))
    assert sp.min() >= 0.25 and sp.max() <= 1


def test_clusters_devices():
    cl = clusters(["khulna", "perth"], devices_per_cluster=[5, 7], radius_km=30)
    devs = cl.meta["devices"]
    assert [len(d[0]) for d in devs] == [5, 7]
    assert np.all(np.abs(devs[0][0] - 22.85) < 0.5)
    gs = stations([["x", 1.0, 2.0], {"name": "y", "lat": 3.0, "lon": 4.0}])
    assert gs.names == ["x", "y"]
