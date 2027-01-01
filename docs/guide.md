# AstraFed user guide

## Concepts

| Object | Role |
|---|---|
| `Scenario` | The physical layer as data: constellation, stations, device clusters, ISLs, links, energy, compute, horizon, seed. Serialises to YAML. |
| `World` | A built scenario: propagated orbits, the compiled `ContactPlan`, transfer integrators and models. Build once, share across strategies. |
| `FLConfig` | Dataset, partitioner, surrogate model, local training, strategy, deployed payload size, evaluation grid. |
| `train(world, cfg)` | Runs one strategy and returns a `Result` with `t_h`, `test_acc`, `test_loss` and strategy logs. |

## Time and frames

`t` is seconds since `Scenario.epoch` (UTC). ECI is the true-of-date frame; the Earth is a
sphere rotating at the sidereal rate. Set `earth_rotation=False` for textbook geometry.

## Contact plans

```python
world = sc.build()
plan = world.plan
plan.summary()                       # windows per kind, mean/max duration
rows = plan.select(af.contact.KIND_GS, a=0)
plan.start[rows], plan.end[rows]     # passes of satellite 0 over any station
```

Kinds: `KIND_GS` (stations), `KIND_SITE` (device clusters), `KIND_ISL` (both directions),
`KIND_SUN` (sunlit). `dt_s` sets the sampling grid (must be shorter than the shortest window);
edges are refined by bisection to 10 ms.

## Deployed model versus surrogate

The NumPy surrogate model is what is trained. `FLConfig.payload_bits` and
`compute.flops_per_sample` let transfer and training times follow the network that would fly.
Leave them unset to use the surrogate's own size (`6 * params` FLOPs per sample).

## Strategies

| Name | Clients | Parameters |
|---|---|---|
| `sync_ground` | satellites | `fraction` |
| `fedasync` | satellites | `alpha`, `exponent` |
| `fedbuff` | satellites | `buffer`, `server_lr`, `exponent` |
| `isl_ring` | satellites | needs `Scenario.isl` with `ring` or `grid` |
| `space_ground` | ground devices | `uplink` (`aircomp`, `tdma`, `ideal`), `lr`, `exponent`, `ground_train_s` |

## AirComp uplink parameters

`freq_hz`, `bandwidth_hz`, `p_max_dbm`, `sat_gt_dbk`, `trunc_snr_db`, `ephem_pos_err_m`,
`ephem_vel_err_mps`, `cfo_ppm` (residual oscillator offset after beacon sync), `pilot_snr_db`,
`repilot_symbols`, `doppler_comp`.

## Writing a strategy

```python
import astrafed as af

@af.register("strategy", "first_pass")
class FirstPass:
    def clients(self, world):
        return world.n_sats, world.constellation.plane

    def run(self, rt):
        for k in range(rt.world.n_sats):
            t = rt.upload(k, rt.train_job(k, rt.download(k, 0.0), rt.n_samples[k]))
            if t < rt.world.horizon:
                rt.publish(t, 0.5 * (rt.params + rt.local_update(k, rt.params)))
```

## Validation

`astrafed check` prints one line per closed-form check and exits with status 1 if any fails.
