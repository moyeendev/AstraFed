"""Space-ground federated learning: ground devices train, passing satellites aggregate.

Eight clusters of 30 devices, a 24/4/1 Walker shell at 550 km and two ground stations. The
uplink from a cluster to the passing satellite is over-the-air (AirComp) or digital TDMA. The
deployed model has 1 M parameters: an AirComp block lasts about 3 s, a 16-bit TDMA upload
about 80 s per device, against passes of about 4.5 min.

Part 1 sweeps the pilot spacing of AirComp for three residual frequency offsets over real
pass geometries and real MNIST updates. Part 2 trains with each uplink.

    ASTRAFED_DATA=<folder with mnist.npz> python examples/space_ground.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import astrafed as af
from astrafed.contact.plan import KIND_SITE
from astrafed.learning.runtime import Runtime
from astrafed.orbits.frames import geodetic_to_ecef
from astrafed.ota import AirCompUplink, sat_ecef_state

UPLINKS = {
    "ideal": "ideal",
    "aircomp_0.1ppm": {"name": "aircomp", "cfo_ppm": 0.1},
    "aircomp_0.5ppm": {"name": "aircomp", "cfo_ppm": 0.5},
    "tdma": "tdma",
}
PILOTS = [8, 16, 32, 64, 128, 256, 512, 1024]
CFOS = [0.02, 0.1, 0.5]


def scenario(seed: int = 0) -> af.Scenario:
    return af.Scenario(
        horizon_h=48,
        constellation={"name": "walker_delta", "n_sats": 24, "n_planes": 4, "altitude_km": 550,
                       "inc_deg": 53, "phasing": 1},
        sites={"name": "clusters", "centers": ["khulna", "singapore", "perth", "santiago",
                                                "hartebeesthoek", "hawaii", "bremen", "fairbanks"],
               "devices_per_cluster": 30, "min_elev_deg": 20},
        stations={"name": "stations", "sites": ["bremen", "singapore"]},
        seed=seed,
    )


FL = dict(dataset="mnist", partition={"name": "dirichlet", "alpha": 0.3}, samples_per_client=200,
          local_epochs=1, lr=0.05, payload_bits=1e6 * 32, eval_every_s=1800, eval_samples=5000)


def sweep(world, n_passes: int = 60, seed: int = 0) -> dict:
    """Aggregation NMSE versus pilot spacing over real passes and real local updates."""
    rt = Runtime(world, af.FLConfig(**FL), 240, None)
    rng = np.random.default_rng(seed)
    plan = world.plan
    rows = plan.select(KIND_SITE)
    rows = rng.choice(rows, size=min(n_passes, len(rows)), replace=False)
    members = np.split(np.arange(240), 8)
    devs = world.sites.meta["devices"]
    deltas_by_cluster = {}
    out = {str(c): {str(p): [] for p in PILOTS} for c in CFOS}
    resid = []
    for row in rows:
        k, b = int(plan.a[row]), int(plan.b[row])
        if b not in deltas_by_cluster:
            deltas_by_cluster[b] = np.stack([rt.local_update(int(i), rt.params) - rt.params
                                             for i in members[b]])
        dev = geodetic_to_ecef(*devs[b])
        tb = 0.5 * (plan.start[row] + plan.end[row])
        r, v = sat_ecef_state(world.constellation, world.epoch, k, np.array([tb]))
        for c in CFOS:
            up = AirCompUplink(cfo_ppm=c)
            real = up.realise(dev, r[0], v[0], np.random.default_rng([seed, int(row)]))
            if c == 0.1:
                resid.append(float(np.sqrt(np.mean(real["resid_hz"] ** 2))))
                resid.append(float(np.max(np.abs(real["doppler_hz"]))))
            for p in PILOTS:
                up.repilot_symbols = p
                _, info = up.aggregate(deltas_by_cluster[b], real,
                                       np.random.default_rng([seed, int(row), p]))
                out[str(c)][str(p)].append(info["nmse"])
    return {"pilots": PILOTS, "cfo_ppm": CFOS, "nmse": out, "n_passes": len(rows),
            "resid_rms_hz": resid[0::2], "doppler_max_hz": resid[1::2]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/space_ground")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(UPLINKS),
                    help="rerun only these uplinks (no sweep) and update summary.json")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    world = scenario(a.seeds[0]).build()
    if a.only:
        summary = json.loads((out / "summary.json").read_text())
    else:
        t0 = time.perf_counter()
        sw = sweep(world)
        sw["seconds"] = time.perf_counter() - t0
        (out / "sweep.json").write_text(json.dumps(sw, indent=2))
        print(f"sweep done in {sw['seconds']:.0f} s", flush=True)
        if a.skip_train:
            return
        summary = {"uplinks": list(UPLINKS), "seeds": a.seeds, "runs": {},
                   "plan": world.summary()}
    up = AirCompUplink()
    summary["aircomp_block_s"] = up.block_seconds(int(FL["payload_bits"] / 32))
    for seed in a.seeds:
        world = scenario(seed).build()
        for name, spec in UPLINKS.items():
            if a.only and name not in a.only:
                continue
            t0 = time.perf_counter()
            res = af.train(world, af.FLConfig(strategy={"name": "space_ground", "uplink": spec,
                                                         "lr": 0.3}, **FL))
            dt = time.perf_counter() - t0
            res.save(out / f"{name}_s{seed}")
            summary["runs"][f"{name}_s{seed}"] = {
                "updates": res.meta["updates"], "final_acc": float(res["test_acc"][-1]),
                "served": float(np.mean(res["served"])),
                "nmse_mean": float(np.nanmean(res["agg_error"])), "wall_s": dt}
            print(f"seed {seed} {name:15s} updates={res.meta['updates']:4d} "
                  f"acc={res['test_acc'][-1]:.3f} served={np.mean(res['served']):.3f} "
                  f"({dt:.0f} s)", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
