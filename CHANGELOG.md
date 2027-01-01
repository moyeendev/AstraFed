# Changelog

## [1.1.0] - 2027-01-01

The package is renamed from OrbitFL to AstraFed. The import name, the command and the PyPI
project are now `astrafed`, and the dataset variable is `ASTRAFED_DATA`. The simulation code is
unchanged.

## [1.0.0] - 2026-12-07

Released under the name OrbitFL.

First release: orbits (Walker shells, explicit elements, TLE via SGP4), contact-plan compiler
with bisection refinement, RF and optical links, battery and compute models, strategies
`sync_ground`, `fedasync`, `fedbuff`, `isl_ring` and `space_ground`, AirComp/TDMA/ideal uplinks,
validation suite (`astrafed check`), benchmarks and command-line interface.
