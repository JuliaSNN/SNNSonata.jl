# SNNSonata changelog

## Unreleased

Bug fixes.

- A spike input delivers only the spikes of the nodes in its `node_set`. A set with `node_id` rules (or any rule that selects part of a
  virtual population) delivered the spikes of the whole population. (changes results)
- Edges onto IF populations: the weight is `syn_weight * nsyns`, as onto GLIF populations and in BMTK PointNet; `nsyns` was ignored
  without a message. A `weight_function` that is not evaluated is named in a warning. (changes results for files with `nsyns` other than 1)
- An edge population without edges builds no synapse; it was refused with a message about `syn_weight`.
- `run.dt`, `run.tstop` and `conditions.v_init` of the simulation config that are not numbers are an error. They were replaced by the default
  value without a message.
- `export_network` refuses a synapse with `NaN` or infinite weights before writing any file.

Other changes.

- Spike inputs keep their `Float64` times from the SONATA file (`SpikeTimeParameter` was built with `Float32` times, which are
  coarser than 0.1 ms beyond 2^20 ms (1049 s): at 2100 s, 50 to 60 % of the times moved by more than half a step). Recorded spikes are
  written from `SNNModels.spiketimes(Float64, pop)` when the installed SNNModels has it.
- Generality: no package default names a dataset. `class_column` defaults to none (every node type is its own class; `merge_classes`
  needs a column), and `population_by` of the descriptor is optional. New optional `analysis:` block of the descriptor
  (`SnnDescriptor.analysis`: population, core selection by node columns and radius, transient) for the examples. Examples
  reorganised: generic `examples/run_import.jl` (output `run.json`), `examples/compare_rates.jl`,
  `examples/glif_memory_and_delays.jl`; everything specific to the `small_nll` network is in `examples/small_nll/`
  (descriptor, ICM sbatch, README with the measured results, HANDOFF.md).
- GLIF import: descriptor key `nodes.<pop>.refractory_rounding: round|ceil` (`ceil` shifts `t_ref` to the NEST refractory step count; `nest_refractory_steps` follows NEST integer tic arithmetic). Run script: single-thread `neurons_per_thread: auto` skips the tuner (its table is NaN); JSON writers turn NaN/Inf into null.
- GLIF import: YAML import descriptor `<circuit>.snn.yaml` (`read_descriptor`, `find_descriptor`, `build_network(...; descriptor)`, `read_spikes(...; layout)`): one place for class merge, receptor, weight, delay, grouping whitelist (`group_by`), ignored weight functions, spike formats, `dt`, `neurons_per_thread`; strict schema; replaces the column-signature rule; `examples/glif_psc_import/small_nll.snn.yaml`. Adds the dependency YAML.jl.
- GLIF import: synapse objects are split only by dynamics-changing edge-type properties (model template, dynamics_params content without receptor_type/delay/weight/nsyns, plasticity columns); other edge-type columns are recorded and warned about once, not split on. `examples/glif_psc_import/run_small_nll.jl --neurons-per-thread auto|N` (sbatch `NPT`).

Improvements.

- `import_bmtk_config(config_path; dt, variables, merge_classes, class_column)` imports a BMTK/PointNet
  run config (manifest, networks, inputs and run in one file, no circuit_config.json, `$VARS` given by
  the caller) of NEST `glif_psc_double_alpha` networks: one `GLIF` population per cell class (node-type
  column `pop_name`, relabelled by `merge_classes`) with the parameter sets of its node types as an
  `Indexed` table, one `DoubleAlphaCurrentSynapse` per class, one multi-receptor `SpikingSynapse` per
  (presynaptic population, postsynaptic population, edge-type group) with a receptor, weight and delay
  per synapse (never merged: LGN multi-edges stay separate), BMTK weights (`nsyns * syn_weight`), NEST
  delay rounding with the delay histogram in `net.report`, port polarity from the edge weights, and
  SONATA spike inputs. Classes whose types differ in port kinetics are refused. Needs the SNNModels
  branch `feat/glif-network-support`. Edge-type `weight_function` names that BMTK does not know are refused
  unless mapped with `weight_functions = Dict(name => :syn_weight)`; the per-edge `syn_weight` dataset
  overrides the type column.
- `build_network` composes the model with positional containers (23 s to 0.1 s for 1920
  synapse objects); `SonataNetwork` carries a `report` of the import.
- Examples `examples/glif_psc_import/` (now `examples/run_import.jl`, `examples/compare_rates.jl` and `examples/small_nll/`, see "Generality" above; `run_small_nll.jl` and `compare_small_nll.jl` with a Slurm file,
  `memory_and_delays.jl`) and a synthetic GLIF network generator for the tests.
- SNNModels compat is `2.4`.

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
