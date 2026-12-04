# SNNSonata changelog

## 0.1.0

First release (SONATA Tier 1: point-neuron circuits and spike files).

- Reading: `read_circuit` reads circuit configs, simulation configs and BMTK top-level
  `config.json` files (manifest variables, `${configdir}`), node and edge populations
  (HDF5), node and edge type tables, node sets and the simulation config.
- Building: `build_network` turns a circuit into an SNNModels model. Virtual nodes become
  `Identity` relays driven by their spike inputs; point neurons become one `IF` population
  per node type, rebuilt exactly from `snn:IF` files or mapped through templates
  (`nest:iaf_psc_exp`, `nest:iaf_psc_alpha`, `nest:iaf_psc_delta`, `nrn:IntFire1`;
  user-extensible `PointNeuronTemplate`s); edges become static `SpikingSynapse`s with
  per-synapse delays and receptors from `snn_target` or the weight sign.
- Exporting: `export_network` writes a model of `IF` and `Identity` populations, static
  `SpikingSynapse`s and `SpikeTimeStimulusIdentity` inputs as a SONATA directory that
  re-imports with the same keys, parameters, connectivity, weights and delays, and gives the
  same spikes when simulated from the same initial state.
- Spike files: `read_spikes` (SONATA layout and the legacy BMTK `/spikes/gids` layout),
  `write_spikes` from spike data, an SNNModels model or a `SonataNetwork`; `sorting` written
  as an HDF5 enum.
- `validate_sonata`: structural checks of circuits, simulation configs and spike files.

Limits of this version: no current-clamp or Poisson inputs, reports, biophysical nodes,
plasticity, multapses or per-node initial state; templates approximate NEST/NEURON models
(no numerical equivalence).

Benchmark (`bench/read_bench.jl`, 1 thread, Julia 1.12.6, 1000 nodes and 99894 edges with
per-synapse delays, median of 5 warm runs):

| step | median time (s) | allocated (MiB) |
|---|---|---|
| `read_circuit(cfg)` | 0.0057 | 9.5 |
| `build_network(circuit)` | 0.0737 | 41.7 |
| `build_network(cfg)` | 0.0788 | 51.2 |
