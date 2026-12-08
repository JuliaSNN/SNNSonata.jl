# Importing a NEST GLIF network from BMTK

`import_bmtk_config` reads a BMTK/PointNet run config and builds the network in SNNModels:
point neurons of the model `nest:glif_psc_double_alpha` as one `GLIF` population per cell
class (heterogeneous parameters), virtual spike sources (LGN, background) and edges as
multi-receptor `SpikingSynapse`s with the BMTK weight convention and the NEST delay rounding.
This page lists what the import does and what it does not. It needs the SNNModels branch
with `DoubleAlphaCurrentSynapse`, `Indexed` GLIF parameters and the multi-receptor
`SpikingSynapse` (SNNModels 2.4 line, `feat/glif-network-support`).

```julia-repl
julia> net = import_bmtk_config("config.json"; dt = 0.25,
                                variables = Dict("LGNINPUT_DIR" => "inputs/lgn"),
                                class_column = "cell_class",
                                merge_classes = Dict("typeA1" => "A", "typeA2" => "A"));

julia> monitor!(net.model.pop, [:fire]);

julia> sim!(net.model, 3000.0; dt = Float32(net.dt));

julia> write_spikes("spikes.h5", net)
```

## Config

The run config holds the manifest, `components`, `networks`, `inputs` and `run` in one file
and no `circuit_config.json`. `$VARS` that the manifest leaves undefined (typically the
input directories) are given with `variables`. Inline `node_sets` are merged, and a node
set named like a node population selects that population.

## Populations: one per class

A class is a value of the node-type column `class_column` (default: none, every node type is its own class); the optional
`merge_classes` map relabels values, so that several labels become one class. Every class is
one `GLIF` population named by its (relabelled) class; node types without that column are
classes of their own. The neurons of a class are in SONATA row order, and
`net.node_map[:class]` gives their SONATA node ids. `merge_classes` needs `class_column`.

- Neuron parameters: the dynamics file of every node type of the class gives one row of a
  `GLIFParameter` table (`glif_parameter_from_nest`; level from `spike_dependent_threshold`,
  `after_spike_currents`, `adapting_threshold`), and every neuron points to the row of its
  node type (`GLIFParameter(table, index)`, `Indexed` fields). The initial potential is the
  `V_m` of the dynamics file (else the resting potential), set per neuron.
- Synapse: one `DoubleAlphaCurrentSynapse` per class with one port per NEST receptor:
  `tau_syn_fast`, `tau_syn_slow` and `amp_slow` are the arrays of the dynamics files (the
  same for all neurons of the class). The current of a spike of weight `w` on port `k` is
  `w (alpha(t; fast) + amp_slow alpha(t; slow))`, as in NEST.
- Merging is checked: node types of one class must have identical `tau_syn_fast`,
  `tau_syn_slow`, `amp_slow` (hence the same number of ports), the same level flags and the
  same number of after-spike currents; otherwise the import stops with an `ArgumentError`
  that names the types and the field. Nothing is merged silently.
- Port polarity is read from the edges: a port that only receives negative weights is
  declared inhibitory (`:inh`), the others excitatory (`:exc`). A port with weights of both
  signs makes the class polarity undeclared (with a warning).

## Edges

- Weight: `nsyns * syn_weight` (signed), with `nsyns` from the `nsyns` dataset or an
  edge-type column named exactly `nsyns` (the dataset wins), otherwise 1. A column
  `n_syns_` is ignored (and noted in the report), as in BMTK.
- Precedence and weight functions (without a descriptor; with one, see "Import descriptor"): the per-edge `syn_weight` dataset wins over a `syn_weight` column of the
  edge-types table (which is used only for edges without the dataset). The `weight_function` of an edge type
  must be a built-in (`default_weight_fnc`, `set_syn_weight`, `wmax`: `syn_weight * nsyns`) or mapped with
  `weight_functions = Dict("weight_function_x" => :syn_weight)` (the per-edge `syn_weight` alone; `:syn_weight_nsyns`
  for the product); any other name is an error that says so.
- Receptor: `receptor_type` of the edge type's dynamics file, an integer between 1 and the
  number of ports of the target class (it is the index of the port; the presynaptic group
  behind a port is a property of the data and differs between target classes).
- Delay: per edge, the `delay` dataset or the edge-type column, converted to steps as NEST
  does (nearest multiple of `dt`, a half rounding up) with a minimum of one step; a delay
  below half a step is an error. Compare with NEST at `dt = 0.25`, the NEST resolution: at
  other steps the rounding grid differs (1.42 ms is 1.5 ms in NEST and 1.4 ms at `dt = 0.1`).
  The delay histogram in steps is in `net.report` under `"delay_steps"`.
- One `SpikingSynapse` per (presynaptic population, postsynaptic population, edge-type
  group) holds all receptors, with a receptor index, a weight and a delay per synapse.
  `receptor_matrix(population)` is the matrix of ports it writes to.
- Nothing is merged or dropped: several SONATA edges between one source and one target
  (the LGN pairs have two to four) stay separate synapses, repeated pairs too, and
  self-connections are kept (the report counts them).
- Edge-type groups: the group of an edge is the signature of its edge type, made of the columns listed in
  `group_by` of the descriptor (below) and nothing else. `model_template` is the synapse model;
  `dynamics_params` is the content of the dynamics file without the per-synapse keys (`receptor_type`, `delay`,
  `weight`, `syn_weight`, `nsyns`; the file name never counts); any other name is a column of the edge-types table.
  Every column that is not listed (the Allen builder's `PSP_correction`, `PSP_lognorm_scale`, `PSP_lognorm_shape`,
  descriptive labels) is ignored, with one warning per edge population that lists them (and
  `ignored_edge_type_columns` in the report). Edge types of one population pair with different signatures go to
  different objects (`...__g1`, `...__g2`); they are never merged. Only static synapse models are accepted (a plastic
  model is an error). Where `multiply_by_nsyns` is false, an `nsyns` other than 1 is an error.

## Import descriptor

The descriptor `<circuit>.snn.yaml` is the single place that says how the circuit is imported. `build_network(config_path)`
reads the one next to the config; `descriptor = "file.snn.yaml"` (or an `SnnDescriptor` from `read_descriptor`) names
another. The keywords `merge_classes`, `class_column`, `weight_functions` and `dt` override it. Without a descriptor
the GLIF import uses a conservative default (`group_by: [model_template, dynamics_params]` plus plasticity-like
columns, weights `nsyns * syn_weight`) and warns. The schema is strict: an unknown key, a wrong type or a missing
required key is an `ArgumentError` naming the key. YAML anchors and merge keys (`<<: *anchor`) work.

```yaml
sonata_config: configs/config_bio_trained.json        # optional, relative to the descriptor
nodes:
  v1:
    model: glif_psc_double_alpha                      # or spike_source
    population_by: cell_class                         # node-type column naming the class populations (optional)
    merge: {A: [typeA1, typeA2]}                      # class: [labels]; needs population_by
    parameters_from: dynamics_params
    node_columns: [x, z]                              # must exist in the node population
    refractory_rounding: round                        # round (default) | ceil, see "Known differences from NEST"
  lgn: {model: spike_source}
edges:
  v1_to_v1: &glif_edges
    synapse: double_alpha_current
    receptor: {from: dynamics_params, key: receptor_type, base: 1}
    weight: {column: syn_weight, per_edge_overrides_type: true, multiply_by_nsyns: false}
    delay: {column: delay, rounding: nest_nearest}
    group_by: [model_template]                        # the whitelist of columns that split objects
    ignore_weight_function: [weight_function_a]
  lgn_to_v1: {<<: *glif_edges, ignore_weight_function: [weight_function_b], keep_multi_edges: true}
inputs:
  lgn: {format: sonata_spikes}                        # or bmtk_legacy_spikes; keys are the spike_source populations
simulation:
  dt: 0.25
  neurons_per_thread: auto                            # auto | integer
```

Required keys: top-level `edges`; `nodes.<p>.model`; `edges.<e>.synapse`, `.receptor` (`from`, `key`) and `.weight`
(`column`, `multiply_by_nsyns`). Defaults: no `population_by` (every node type is a class), `delay: {column: delay, rounding: nest_nearest}`,
`group_by: [model_template]`, `keep_multi_edges: true`. Supported values: one synapse (`double_alpha_current`), receptor
from `dynamics_params` with base 0 or 1, `per_edge_overrides_type: true` (a per-edge dataset always wins),
`rounding: nest_nearest`, `keep_multi_edges: true` (merging edges is not implemented). The edge-type `weight_function` of
a type must be built in, or listed in `ignore_weight_function` of its edge population; the weight rule of the
descriptor then applies. With `multiply_by_nsyns: false` an `nsyns` other than 1 is an error. Every edge population that
targets GLIF classes needs an entry. `neurons_per_thread` is global SNNModels state: the descriptor only records it,
the run script (`examples/run_import.jl`) applies it. `inputs` set the layout that `read_spikes(...; layout)` asserts.
An optional `analysis:` block (`population`, `core: {columns, radius}`, `transient`) is stored in
`SnnDescriptor.analysis` for the example scripts and ignored by the package. `examples/small_nll/small_nll.snn.yaml` is the
descriptor of a real network; everything that is specific to that dataset is in it.

## Inputs

The virtual populations (LGN, background) are `Identity` relays driven by a
`SpikeTimeStimulusIdentity` that reads the spike file named in the config `inputs` (or the
`spikes` option). The relay is a population, so the multi-receptor synapses start from it like
from any neuron; the library's `Poisson` and spike-time stimuli cannot connect to multi-receptor
objects directly. A spike at time `t` makes the relay fire at the step that contains `t` and
reaches the target `d` steps later (`d` the rounded delay), plus one step for the integration
of the current: the same law as for GLIF to GLIF connections, equal to the NEST timing. Spike
times are Float32 in SNNModels.

## Known differences from NEST

- Synaptic input enters the membrane as the mean over the step, NEST uses exact
  propagators; the difference is of order `(dt/tau)^2`.
- The refractory period is `round(t_ref/dt)` steps in SNNModels. NEST 3.6 sets the counter to
  `Time(Time::ms(t_ref)).get_steps()` (`glif_psc_double_alpha.cpp:511`): `t_ref` becomes integer 1 us tics,
  `floor(t_ref*1000 + 0.5)`, and the steps are the tics over the tics of a step, rounded up (`nest_time.h:307,521`),
  so `ceil(t_ref/dt)` in exact integer arithmetic (`2.1/0.3` is 7 steps in NEST, not the 8 of a floating-point `ceil`, because the quotient is 7.000000000000001). The
  import warns when the two counts differ. `nodes.<pop>.refractory_rounding: ceil` in the descriptor shifts `t_ref` to
  `ceil_NEST(t_ref/dt) * dt` so that SNNModels counts exactly the NEST steps. Side effect: NEST also uses the nominal
  `t_ref` in the decay of the after-spike currents and thresholds over the refractory period
  (`exp(-k t_ref)`, `glif_psc_double_alpha.cpp:436,448`); SNNModels uses the same `t_ref` for that decay, so the shift
  changes that factor by `exp(-k * shift)`, with `shift < dt` (for `k = 0.1`/ms and `dt = 0.25` at most 2.5 %). The
  shift is computed for the build `dt`; running `sim!` with another `dt` loses it.
  A comparison with NEST over 10 trials of a real network, where `ceil` was not closer to NEST than `round`, is in
  `examples/small_nll/README.md`.
- State is Float32; the clock accumulates `dt` in Float32, so a spike time exactly on the
  grid can fall one step late at some `dt`.
- No plasticity, no noise.

## Scripts

`examples/run_import.jl` times the stages of the import and the run (read, build, compile, steady simulation per simulated
second, peak RSS) and writes per-neuron rates and the spikes of the core neurons; the descriptor decides the import and the
analysis. `examples/compare_rates.jl` compares them with the NEST spikes of the same trial (Spearman of per-neuron rates,
criterion 0.9, and a per-class table of median rates). `examples/small_nll/` holds the descriptor, the Slurm file and the
measured results of one real network (`README.md`), see `examples/README.md`. Spike files are read in either layout, SONATA
(`/spikes/<pop>/node_ids`) or old BMTK (`/spikes/gids`, no population, ms assumed), detected automatically or asserted by the
descriptor's `inputs`.
