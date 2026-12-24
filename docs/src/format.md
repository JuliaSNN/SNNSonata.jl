# Format conventions

What each SONATA object becomes in SNNModels and back, and where the conversion is not
one to one.

## Units

SNNModels uses the units of SONATA point-neuron models: ms, mV, pA, pF, nS. No unit
conversion is applied. The only scale factor is the `weight_scale` of a template (see
[Templates](@ref)), which turns a model-specific weight into an SNNModels input.

## Node ids

SONATA node ids are 0-based, SNNModels neurons are 1-based. Exported neuron `i` gets node id
`i - 1`. On import, the rows of a node population are taken in file order; node ids need
not be contiguous. `SonataNetwork.node_map[key]` gives, for each SNNModels population, the
SONATA population it comes from and the node id of each of its neurons; spike files written
from a [`SonataNetwork`](@ref) use these ids.

## Node populations

| SONATA | SNNModels |
|---|---|
| `model_type = virtual` | one `Identity` population (key = population name) that relays its spike input |
| `model_type = point_neuron` (or `point_process`, BMTK) | one `IF` population per node type |
| `model_template = snn:IF` | `IF` rebuilt exactly from its JSON file (written by [`export_network`](@ref)) |
| other `model_template` | `IF` built through a [`PointNeuronTemplate`](@ref) |

An SNNModels `IF` population has one parameter set, so a SONATA population with several
node types is split into one population per type, with key `<population>_<node_type_id>`.
Per-node `dynamics_params` must therefore be equal within a node type.

## Edges

Each edge population becomes one static `SpikingSynapse` per (source population, target
population, receptor); the synapse key is the edge population name when there is only one,
else `<edges>__<pre>__<post>__<receptor>`.

- **Receptor**: the `snn_target` column (written by the exporter) names it. Without it,
  edges onto an `Identity` use `:g`; other edges use `:glu` for weights ≥ 0 and `:gaba` for
  negative weights, with the weight made positive (NEST current-based sign convention).
- **Weights** are `syn_weight * nsyns`, as in BMTK PointNet: `nsyns`, the number of synapses of an
  edge, is a dataset or a column of the edge types table, else 1. A `weight_function` of the edge type is
  not evaluated, with a warning if it is not one of the built-in functions that give this product.
- **Delays** (ms) are kept per synapse. SNNModels rounds each delay up to a whole number of
  time steps when it simulates; NEST rounds to the nearest step. Edges without a delay get
  `default_delay = 1.0` ms with a warning, except those exported from a delay-free SNNModels
  synapse, which come back without delays.
- **Self-connections** (source = target in one population) are dropped with a warning:
  SNNModels synapses cannot hold them.
- **Multapses** (two edges between the same pair in one synapse) are an error.
- An edge population without edges builds no synapse.
- Only static synapses are built (`model_template` `static_synapse`, `nest:static_synapse`,
  `snn:SpikingSynapse` or none); other models, for example plastic ones, are an error.

## Inputs and relay latency

Spike inputs of the simulation config (`input_type = "spikes"`, module `sonata`, `h5` or
`hdf5`) drive the `Identity` population of their node set through a
`SpikeTimeStimulusIdentity`. Only the spikes of the nodes in the node set are delivered. An `Identity` neuron fires one time step after its input, and a
spike at time t is delivered at the first step that ends at or after t: relayed spikes
arrive about one step later than the input times. This latency is not compensated, so an
exported network re-imports exactly.

## Templates

A [`PointNeuronTemplate`](@ref) maps the parameters of a foreign point-neuron model
(`nest:iaf_psc_exp`, `nest:iaf_psc_alpha`, `nest:iaf_psc_delta`, `nrn:IntFire1` in
[`default_templates`](@ref)) onto an SNNModels `IF` population. Parameters the template does
not know are listed in a warning and ignored. The mapping is an approximation: SNNModels
integrates with forward Euler, the alpha current of `iaf_psc_alpha` is replaced by an
exponential one, delta inputs act over one step and delays are rounded differently. Results
are not numerically equal to NEST or NEURON.

## Exported files

```
dir/
├── circuit_config.json
├── simulation_config.json          run.tstop, run.dt, inputs, output
├── node_sets.json                  one node set per population
├── network/
│   ├── nodes.h5, node_types.csv
│   └── edges.h5, edge_types.csv    (only when the model has synapses)
├── components/
│   ├── point_neuron_models/<pop>.json   exact IF parameters (snn:IF)
│   └── synaptic_models/
└── inputs/<pop>_spikes.h5          spike times of each driven Identity
```

Node and edge type ids start at 100, in key order. Initial membrane potentials are not
written; the simulation config can set a uniform `conditions.v_init`, and
[`build_network`](@ref) has a `v_init` keyword. A spike-identical re-simulation therefore needs the same initial `v`
as the exported model.

## Spike files

Spike files follow the SONATA layout `/spikes/<population>/{node_ids, timestamps}`, with
timestamps in ms and a `sorting` attribute written as an HDF5 enum (`none`, `by_id`,
`by_time`). The older BMTK layout (`/spikes/gids`, as in the SONATA example inputs) can be
read with `read_spikes(path; population = "<name>")`; it is never written.

## Not supported

- Tier 2 features: current-clamp and Poisson inputs, membrane and other reports, per-node
  initial state.
- Biophysical nodes, and populations other than `IF` and `Identity` on export (including
  the dendritic Tripod and Multipod models).
- Plasticity, explicit `@library` enumerations, multapses.
