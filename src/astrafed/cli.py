"""Command line: ``astrafed {plan,train,check,bench,list}``.

    astrafed plan configs/walker_fl.yaml --out results/plan     # compile and summarise a plan
    astrafed train configs/walker_fl.yaml --out results/run     # federated training run
    astrafed check                                              # closed-form validation
    astrafed bench --out results/bench                          # timings
    astrafed list                                               # registered components
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml


def _load(path: str):
    from astrafed.core.scenario import Scenario
    from astrafed.learning.runtime import FLConfig

    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sc = Scenario.from_dict(d.get("scenario", {}))
    fl = FLConfig(**d.get("fl", {}))
    return sc, fl


def cmd_plan(a) -> int:
    sc, _ = _load(a.config)
    w = sc.build()
    print(json.dumps(w.summary(), indent=2))
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out.with_suffix(".npz"), **w.plan.to_arrays())
        sc.to_yaml(out.with_suffix(".yaml"))
    return 0


def cmd_train(a) -> int:
    from astrafed.learning.runtime import train

    sc, fl = _load(a.config)
    if a.seed is not None:
        sc.seed = a.seed
    res = train(sc, fl)
    acc = res["test_acc"]
    print(f"updates={res.meta['updates']}  final accuracy={acc[-1]:.4f}  "
          f"time to 90% of final={_t_to(res, 0.9):.2f} h")
    if a.out:
        res.save(a.out)
    return 0


def _t_to(res, frac: float) -> float:
    acc, t = res["test_acc"], res["t_h"]
    hit = np.flatnonzero(acc >= frac * np.nanmax(acc))
    return float(t[hit[0]]) if len(hit) else float("nan")


def cmd_check(a) -> int:
    from astrafed.reproduce.checks import run

    rows = run(fast=a.fast)
    w = max(len(r["check"]) for r in rows)
    for r in rows:
        mark = "PASS" if r["ok"] else "FAIL"
        print(f"{mark}  {r['check']:<{w}}  error={r['error']:.3g}  tol={r['tol']:.3g}  {r['detail']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=2))
    return 0 if all(r["ok"] for r in rows) else 1


def cmd_bench(a) -> int:
    from astrafed.bench import run

    res = run()
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=2))
    return 0


def cmd_list(a) -> int:
    from astrafed.core.registry import available

    for kind, names in available().items():  # type: ignore[union-attr]
        print(f"{kind:14s} {', '.join(names)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    import astrafed

    p = argparse.ArgumentParser(prog="astrafed", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=f"astrafed {astrafed.__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan", help="compile a contact plan")
    s.add_argument("config")
    s.add_argument("--out")
    s.set_defaults(func=cmd_plan)
    s = sub.add_parser("train", help="run federated training")
    s.add_argument("config")
    s.add_argument("--out")
    s.add_argument("--seed", type=int)
    s.set_defaults(func=cmd_train)
    s = sub.add_parser("check", help="validate against closed forms")
    s.add_argument("--fast", action="store_true")
    s.add_argument("--out")
    s.set_defaults(func=cmd_check)
    s = sub.add_parser("bench", help="time the main operations")
    s.add_argument("--out")
    s.set_defaults(func=cmd_bench)
    s = sub.add_parser("list", help="list registered components")
    s.set_defaults(func=cmd_list)
    a = p.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
