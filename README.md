# OrbitFL

[![PyPI](https://img.shields.io/pypi/v/orbitfl.svg)](https://pypi.org/project/orbitfl/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24902923.svg)](https://doi.org/10.5281/zenodo.24902923)

Orbit-aware simulation of federated learning and over-the-air computation in satellite
constellations.

OrbitFL couples four things that satellite federated-learning studies otherwise wire together
by hand: orbital mechanics, a contact plan that is exact to milliseconds, link and energy
budgets, and the federated learning loop. Accuracy is reported against **wall-clock time**,
because in orbit a round lasts as long as its slowest pass.

- **Orbits**: Walker delta/star shells and explicit elements on Keplerian orbits with secular J2
  drift; TLE catalogues through SGP4 (optional `sgp4`).
- **Contact plans**: satellite–station, satellite–cluster, inter-satellite (ring, +Grid, all,
  with Earth blockage) and sunlit windows. Visibility is sampled on a grid and every rise and set
  is refined by bisection to 10 ms. One plan is compiled per scenario and shared by every
  strategy.
- **Links and energy**: RF link budgets whose rate follows the slant range and elevation during
  each pass, constant-rate optical ISLs, resumable transfers, batteries charged in sunlight,
  and onboard compute. The wall clock can follow the network that would fly (FLOPs per sample,
  payload size) while a small NumPy model is what is trained.
- **Strategies**: synchronous FedAvg through ground stations, FedAsync, FedBuff, intra-plane ISL
  ring aggregation, and `space_ground`, where satellites carry models to clusters of ground
  devices and carry their updates to the stations.
- **Over-the-air uplink**: clusters upload to a passing satellite by AirComp, with residual
  Doppler derived from the pass geometry and a common ephemeris error, oscillator offset,
  pilot-based phase estimation with periodic re-piloting, and timing error; or by digital
  TDMA scheduled over the time-varying rate of the pass.
- **Validation**: `orbitfl check` compares pass durations, horizon Doppler, eclipse fractions,
  sun-synchronous drift, ISL geometry, window refinement, SGP4 agreement and the AirComp noise
  term with closed forms, with tolerances enforced in continuous integration.

Runtime dependencies: NumPy and PyYAML.

## Install

```bash
pip install orbitfl                # from PyPI
pip install "orbitfl[tle,plot]"    # with SGP4/TLE support and plotting
pip install -e ".[tle,plot]"      # from a clone
```

## Quick start

```python
import orbitfl as of

sc = of.Scenario(
    constellation={"name": "walker_delta", "n_sats": 60, "n_planes": 6,
                   "altitude_km": 550, "inc_deg": 53, "phasing": 1},
    stations={"name": "stations", "sites": ["bremen", "singapore"]},
    isl={"topology": "ring", "max_range_km": 6000}, horizon_h=72)
world = sc.build()                       # orbits + contact plan, compiled once
print(world.summary())
for strategy in ("sync_ground", "isl_ring", "fedasync"):
    res = of.train(world, of.FLConfig(dataset="synthetic", strategy=strategy))
    print(strategy, res["t_h"][-1], res["test_acc"][-1])
```

Over-the-air aggregation from ground clusters:

```python
sc = of.Scenario(sites={"name": "clusters", "centers": ["khulna", "perth"],
                        "devices_per_cluster": 30},
                 stations={"name": "stations", "sites": ["singapore"]})
res = of.train(sc, of.FLConfig(strategy={"name": "space_ground",
                                         "uplink": {"name": "aircomp", "cfo_ppm": 0.1}}))
```

## Command line

```bash
orbitfl plan configs/orbital_fl.yaml --out results/plan
orbitfl train configs/quick_synthetic.yaml --out results/quick
orbitfl check            # closed-form validation, exit code 1 on failure
orbitfl bench
orbitfl list             # registered components
```

MNIST and Fashion-MNIST are read from local files (`mnist.npz` in `$ORBITFL_DATA` or
`~/.orbitfl/data`); nothing is downloaded. The `synthetic` task needs no files.

## Examples

| Script | What it shows |
|---|---|
| `examples/orbital_fl.py` | four strategies on data collected in orbit, 72 h, three seeds |
| `examples/space_ground.py` | AirComp pilot-spacing sweep; AirComp vs. TDMA vs. ideal uplink |

## Extending

Every component is registered by kind and name; a new strategy is a class with
`clients(world)` and `run(runtime)` decorated with `@of.register("strategy", "my_name")`,
and is then available from Python, YAML and the command line.

## Testing

```bash
pip install -e ".[dev]"
pytest -q
```

## Citation

Please cite the archived software, DOI [10.5281/zenodo.24902923](https://doi.org/10.5281/zenodo.24902923)
(version 1.0.0; all versions: [10.5281/zenodo.24902922](https://doi.org/10.5281/zenodo.24902922)).
[CITATION.cff](CITATION.cff) holds the full metadata.

## License

MIT, see [LICENSE.txt](LICENSE.txt).
