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
                                merge_classes = Dict("e4Nr5a1" => "L4_Exc", "e4Rorb" => "L4_Exc",
                                                     "e4Scnn1a" => "L4_Exc", "e4other" => "L4_Exc"));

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

A class is a value of the node-type column `class_column` (default `pop_name`); the optional
`merge_classes` map relabels values, so that several labels become one class. Every class is
one `GLIF` population named by its (relabelled) class; node types without that column are
classes of their own. The neurons of a class are in SONATA row order, and
`net.node_map[:class]` gives their SONATA node ids. For `small_nll` the 22 labels with the four
L4 excitatory labels merged give 19 populations.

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
- Precedence and weight functions: the per-edge `syn_weight` dataset wins over a `syn_weight` column of the
  edge-types table (which is used only for edges without the dataset). The `weight_function` of an edge type
  must be a built-in (`default_weight_fnc`, `set_syn_weight`, `wmax`: `syn_weight * nsyns`) or mapped with
  `weight_functions = Dict("weight_function_bkg" => :syn_weight)` (the per-edge `syn_weight` alone; `:syn_weight_nsyns`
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
- Edge-type groups: the group of an edge is the signature of its edge type, namely the synapse model, the
  entries of its dynamics file other than `receptor_type`, `delay`, `weight`, `syn_weight` and `nsyns` (per-edge
  quantities, and the file name, do not split groups), and the plasticity-like columns of the edge-types table
  (`tau_fac`, `U`, `Wmax`, ...). Other columns are metadata and are listed in the report
  (`ignored_edge_type_columns`). Edge types of one population pair with different signatures go to different
  objects (`...__g1`, `...__g2`); they are never merged. Only static synapse models are accepted (a plastic
  model is an error). With a weight function mapped to `:syn_weight`, an `nsyns` other than 1 is an error.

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
- The refractory period is `round(t_ref/dt)` steps in SNNModels and `ceil(t_ref/dt)` in
  NEST (a warning is given when they differ).
- State is Float32; the clock accumulates `dt` in Float32, so a spike time exactly on the
  grid can fall one step late at some `dt`.
- No plasticity, no noise.

## Scripts

`examples/glif_psc_import/run_small_nll.jl` times the stages of the import and the run on the
network `small_nll` (read, build, compile, steady simulation per simulated second, peak
RSS) and writes per-neuron rates and the spikes of the core neurons;
`compare_small_nll.jl` compares them with the NEST spikes of the same trial (Spearman of
per-neuron rates, criterion 0.9, and a per-class table of median rates). The Slurm file
`run_small_nll.sbatch` runs both with 8 or 1 thread. `examples/glif_psc_import/HANDOFF.md` says what to run on the cluster and what to report.
Spike files are read in either layout, SONATA (`/spikes/<pop>/node_ids`) or old BMTK (`/spikes/gids`, no
population, ms assumed), detected automatically.
