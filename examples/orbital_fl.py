"""Federated learning on data collected in orbit: four strategies on one compiled scenario.

A 60/6/1 Walker shell at 550 km, two ground stations and intra-plane ISLs. Each satellite holds
1000 MNIST images with a label mix shared within its plane (the planes image different regions).
The wall clock follows a ResNet-18-sized deployed model: 374 Mbit per transfer and
5.5 GFLOP per training sample on a 20 GFLOP/s CubeSat-class processor, while a NumPy MLP is the
surrogate that is actually trained. All strategies share the plan, data, initial model and
evaluation set; seeds change data, initialisation and mini-batches.

    ASTRAFED_DATA=<folder with mnist.npz> python examples/orbital_fl.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import astrafed as af

STRATEGIES = {
    "sync_ground": "sync_ground",
    "isl_ring": "isl_ring",
    "fedbuff": {"name": "fedbuff", "buffer": 10},
    "fedasync": {"name": "fedasync", "alpha": 0.3},
}


def scenario(seed: int = 0) -> af.Scenario:
    return af.Scenario(
        horizon_h=72,
        constellation={"name": "walker_delta", "n_sats": 60, "n_planes": 6, "altitude_km": 550,
                       "inc_deg": 53, "phasing": 1},
        stations={"name": "stations", "sites": ["bremen", "singapore"]},
        isl={"topology": "ring", "max_range_km": 6000},
        compute={"name": "flops", "flops": 2e10, "flops_per_sample": 5.5e9, "heterogeneity": 2.0},
        seed=seed,
    )


LOW_POWER = {"name": "battery", "capacity_wh": 20.0, "initial_soc": 0.5, "reserve_soc": 0.3,
             "solar_w": 10.0, "bus_w": 6.0, "train_w": 30.0}

FL = dict(dataset="mnist", partition={"name": "grouped", "alpha": 0.5}, group_by=True,
          samples_per_client=1000, local_epochs=2, lr=0.05, payload_bits=11.7e6 * 32,
          eval_every_s=1800, eval_samples=5000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/orbital_fl")
    ap.add_argument("--lowpower-only", action="store_true",
                    help="rerun only the low-power variant and update summary.json")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"strategies": list(STRATEGIES), "seeds": a.seeds, "runs": {}}
    if a.lowpower_only:
        summary = json.loads((out / "summary.json").read_text())
    for seed in a.seeds:
        world = scenario(seed).build()
        summary["plan"] = world.summary()
        summary["gs_access"] = float(world.gs_access().mean())
        for name, spec in ({} if a.lowpower_only else STRATEGIES).items():
            t0 = time.perf_counter()
            res = af.train(world, af.FLConfig(strategy=spec, **FL))
            dt = time.perf_counter() - t0
            res.save(out / f"{name}_s{seed}")
            summary["runs"][f"{name}_s{seed}"] = {
                "updates": res.meta["updates"], "final_acc": float(res["test_acc"][-1]),
                "wall_s": dt, "staleness_mean": float(np.mean(res["staleness"])),
                "energy_wh_mean": float(np.mean(res["energy_wh"])),
                "charge_wait_h_mean": float(np.mean(res["charge_wait_h"])),
                "round_h_mean": (float(np.mean(res["round_s"]) / 3600) if "round_s" in res
                                 else None)}
            print(f"seed {seed} {name:12s} updates={res.meta['updates']:5d} "
                  f"acc={res['test_acc'][-1]:.3f} ({dt:.0f} s)", flush=True)
        # The same scenario with a small-satellite power budget: training waits for the Sun.
        low = af.Scenario.from_dict({**scenario(seed).to_dict(), "energy": LOW_POWER}).build()
        res = af.train(low, af.FLConfig(strategy=STRATEGIES["fedasync"], **FL))
        res.save(out / f"fedasync_lowpower_s{seed}")
        summary["runs"][f"fedasync_lowpower_s{seed}"] = {
            "updates": res.meta["updates"], "final_acc": float(res["test_acc"][-1]),
            "energy_wh_mean": float(np.mean(res["energy_wh"])),
            "charge_wait_h_mean": float(np.mean(res["charge_wait_h"]))}
        print(f"seed {seed} fedasync (low power) updates={res.meta['updates']} "
              f"wait={np.mean(res['charge_wait_h']):.1f} h", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
