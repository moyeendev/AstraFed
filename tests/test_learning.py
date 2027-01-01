import numpy as np
import pytest

import astrafed as af
from astrafed.core.registry import available, build, get, register, unregister
from astrafed.core.result import Result
from astrafed.core.rng import SeedTree
from astrafed.ota import AirCompUplink, TDMAUplink
from astrafed.reproduce.checks import aircomp_noise


@pytest.fixture(scope="module")
def world():
    sc = af.Scenario(horizon_h=12, stations={"name": "stations",
                                             "sites": ["bremen", "singapore", "santiago"]},
                     constellation={"name": "walker_delta", "n_sats": 12, "n_planes": 3,
                                    "altitude_km": 550, "inc_deg": 53, "phasing": 1})
    return sc.build()


def cfg(**kw):
    base = dict(dataset={"name": "synthetic", "n_train": 3000, "n_test": 500},
                samples_per_client=200, eval_every_s=3600)
    base.update(kw)
    return af.FLConfig(**base)


@pytest.mark.parametrize("strategy", ["sync_ground", "fedasync", "fedbuff"])
def test_space_strategies_learn(world, strategy):
    res = af.train(world, cfg(strategy=strategy))
    acc = res["test_acc"]
    assert not np.isnan(acc).any()
    assert acc[-1] > acc[0] + 0.3
    assert res.meta["updates"] > 0


def test_deterministic_and_paired(world):
    a = af.train(world, cfg(strategy="fedasync"))
    b = af.train(world, cfg(strategy="fedasync"))
    np.testing.assert_array_equal(a["test_acc"], b["test_acc"])
    # Initial model and evaluation set do not depend on the strategy.
    c = af.train(world, cfg(strategy="sync_ground"))
    assert a["test_acc"][0] == c["test_acc"][0]


def test_sync_rounds_follow_passes(world):
    res = af.train(world, cfg(strategy="sync_ground"))
    assert np.all(res["round_s"] > 0)
    assert np.all(np.diff(res["t_update"]) > 0)


def test_payload_and_flops_slow_training(world):
    fast = af.train(world, cfg(strategy="fedasync"))
    sc = world.scenario
    slow_world = af.Scenario.from_dict({**sc.to_dict(), "compute": {
        "name": "flops", "flops": 1e9, "flops_per_sample": 3e10}}).build()
    slow = af.train(slow_world, cfg(strategy="fedasync", payload_bits=4e8))
    assert slow.meta["updates"] < fast.meta["updates"]
    assert "energy_wh" in slow


def test_isl_ring():
    sc = af.Scenario(horizon_h=12, stations={"name": "stations",
                                             "sites": ["bremen", "singapore", "santiago"]},
                     constellation={"name": "walker_delta", "n_sats": 24, "n_planes": 2,
                                    "altitude_km": 550, "inc_deg": 53, "phasing": 1},
                     isl={"topology": "ring", "max_range_km": 6000})
    res = af.train(sc, cfg(strategy="isl_ring"))
    assert res.meta["updates"] >= 1
    sc.isl = None
    with pytest.raises(RuntimeError):
        af.train(sc, cfg(strategy="isl_ring"))


def test_space_ground_uplinks():
    sc = af.Scenario(horizon_h=12, sites={"name": "clusters", "centers": ["khulna", "perth"],
                                          "devices_per_cluster": 6},
                     stations={"name": "stations", "sites": ["singapore"]})
    w = sc.build()
    out = {}
    for up in ("ideal", "aircomp", "tdma"):
        r = af.train(w, cfg(strategy={"name": "space_ground", "uplink": up}, samples_per_client=100))
        out[up] = r
        assert r.meta["n_clients"] == 12
    assert out["ideal"].meta["updates"] > 0
    assert np.nanmean(out["aircomp"]["agg_error"]) < 0.5
    with pytest.raises(ValueError):
        af.train(af.Scenario(horizon_h=2), cfg(strategy="space_ground"))


def test_aircomp_physics():
    s, a = aircomp_noise(100)
    assert s == pytest.approx(a, rel=0.05)
    up = AirCompUplink()
    rng = np.random.default_rng(1)
    dev = np.array([[6378.0, 0, 0], [6378.0, 10, 0]])
    real = up.realise(dev, np.array([6928.0, 0, 0]), np.array([0, 7.6, 0]), rng)
    assert np.all(np.abs(real["doppler_hz"]) < 1e3)  # overhead: near-zero Doppler
    strong = AirCompUplink(p_max_dbm=40.0)
    sat = np.array([6800.0, 600, 0])  # about 35 deg elevation
    real2 = strong.realise(dev, sat, np.array([0, 7.6, 0]), rng)
    assert np.abs(real2["doppler_hz"]).min() > 1e4  # tens of kHz off zenith
    nocomp = AirCompUplink(p_max_dbm=40.0, doppler_comp=False).realise(
        dev, sat, np.array([0, 7.6, 0]), rng)
    assert np.abs(nocomp["resid_hz"]).min() > 1e4
    # Uncompensated Doppler destroys the aggregate; pre-compensation restores it.
    deltas = rng.standard_normal((2, 400)) * 0.01 + 0.01
    _, bad = strong.aggregate(deltas, nocomp, rng)
    _, good = strong.aggregate(deltas, real2, rng)
    assert good["nmse"] < 0.1 < bad["nmse"]
    assert up.block_seconds(128) == pytest.approx((64 + 1) / up.bandwidth_hz)
    # Truncation removes devices with too low SNR.
    weak = dict(real, snr=np.array([1e-6, 1e-6]))
    est, info = up.aggregate(deltas, weak, rng)
    assert info["n"] == 0 and np.all(est == 0)


def test_tdma_schedule_counts():
    up = TDMAUplink(bandwidth_hz=1e5)
    dev = np.zeros((10, 3)) + np.array([6378.0, 0, 0])
    t = np.linspace(0, 100, 101)
    r = np.tile(np.array([6928.0, 0, 0]), (101, 1))
    rate = up.eta * up.bandwidth_hz * np.log2(1 + 10 ** (up.snr_db(np.array([550.0]))[0] / 10))
    d = 1000
    served = up.schedule(dev, r, t, d)
    assert len(served) == min(10, int(100 * rate // (d * up.bits_per_entry)))


def test_registry_and_seed_tree():
    @register("strategy", "dummy_test")
    class Dummy:
        pass

    assert "dummy_test" in available("strategy")
    assert isinstance(build("strategy", "dummy_test"), Dummy)
    with pytest.raises(ValueError):
        register("strategy", "dummy_test")(int)
    unregister("strategy", "dummy_test")
    with pytest.raises(KeyError):
        get("strategy", "dummy_test")
    with pytest.raises(KeyError):
        build("strategy", {"alpha": 1})
    with pytest.raises(KeyError):
        get("nonsense", "x")
    t = SeedTree(3)
    a = t.child("x").generator("y").random()
    t.generator("other").random()
    assert t.child("x").generator("y").random() == a
    with pytest.raises(ValueError):
        SeedTree(-1)


def test_scenario_yaml_and_result(tmp_path, world):
    sc = world.scenario
    p = tmp_path / "s.yaml"
    sc.to_yaml(p)
    sc2 = af.Scenario.from_yaml(p)
    assert sc2.to_dict() == sc.to_dict()
    with pytest.raises(KeyError):
        af.Scenario.from_dict({"bogus": 1})
    res = af.train(world, cfg(strategy="fedbuff"))
    res.save(tmp_path / "r")
    back = Result.load(tmp_path / "r.json")
    np.testing.assert_array_equal(back["test_acc"], res["test_acc"])
    assert "test_acc" in back and back.config["fl"]["strategy"] == "fedbuff"


def test_partitioners():
    from astrafed.learning.partition import IID, Dirichlet, Grouped, Shards

    y = np.repeat(np.arange(10), 100)
    rng = np.random.default_rng(0)
    for p in (IID(), Shards(), Dirichlet(0.5), Grouped(0.5)):
        parts = p(y, 8, rng, groups=np.repeat(np.arange(4), 2))
        assert len(parts) == 8
        assert len(np.unique(np.concatenate(parts))) == sum(len(x) for x in parts)
    g = Grouped(0.1)(y, 6, rng, groups=np.repeat([0, 1, 2], 2))
    # Clients of a group share a label mix.
    h = [np.bincount(y[i], minlength=10) / len(i) for i in g]
    assert np.abs(h[0] - h[1]).sum() < np.abs(h[0] - h[4]).sum()


def test_cli(tmp_path, capsys):
    from astrafed.cli import main

    cfgf = tmp_path / "c.yaml"
    cfgf.write_text("""scenario:
  horizon_h: 4
  constellation: {name: walker_delta, n_sats: 6, n_planes: 2, altitude_km: 550, inc_deg: 53}
  stations: {name: stations, sites: [singapore, santiago]}
fl:
  dataset: {name: synthetic, n_train: 1000, n_test: 200}
  strategy: fedasync
  samples_per_client: 100
""")
    assert main(["plan", str(cfgf), "--out", str(tmp_path / "plan")]) == 0
    assert (tmp_path / "plan.npz").exists()
    assert main(["train", str(cfgf), "--out", str(tmp_path / "run"), "--seed", "1"]) == 0
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "fedasync" in out and "updates=" in out


def test_result_names_with_dots(tmp_path):
    a = Result({"k": 1}, {"x": np.arange(3)})
    b = Result({"k": 2}, {"x": np.arange(4)})
    a.save(tmp_path / "aircomp_0.1ppm_s0")
    b.save(tmp_path / "aircomp_0.5ppm_s0")
    assert len(list(tmp_path.glob("*.npz"))) == 2
    assert Result.load(tmp_path / "aircomp_0.1ppm_s0").config == {"k": 1}
    assert Result.load(tmp_path / "aircomp_0.5ppm_s0.npz")["x"].size == 4
