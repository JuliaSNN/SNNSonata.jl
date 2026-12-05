# Importing a NEST GLIF network from BMTK

`import_bmtk_config` reads a BMTK/PointNet run config and builds the network in SNNModels:
point neurons of the model `nest:glif_psc_double_alpha`, virtual spike sources (LGN,
background) and edges with the BMTK weight convention and the NEST delay rounding. This page
lists what the import does and what it does not.

```julia
net = import_bmtk_config("config.json"; dt = 0.25,
                         variables = Dict("LGNINPUT_DIR" => "inputs/lgn"))
monitor!(net.model.pop, [:fire])
sim!(net.model, 3000.0; dt = Float32(net.dt))
write_spikes("spikes.h5", net)
```

## Config

The run config holds the manifest, `components`, `networks`, `inputs` and `run` in one file
and no `circuit_config.json`. `$VARS` that the manifest leaves undefined (typically the
input directories) are given with `variables`. Inline `node_sets` are merged, and a node
set named like a node population selects that population.

## Neurons

`dynamics_params` are passed to `glif_parameter_from_nest` and give one SNNModels `GLIF`
population per node type (GLIF level from `spike_dependent_threshold`,
`after_spike_currents`, `adapting_threshold`). The arrays `tau_syn_fast`, `tau_syn_slow`
and `amp_slow` define the receptor ports: port `k` (1-based, as the NEST `receptor_type`)
is a pair of alpha currents, fast and slow, of an `AlphaCurrentSynapse`; the slow current
is weighted by `amp_slow[k]`. Missing arrays take the NEST defaults.

## Edges

- Weight: `nsyns * syn_weight`, with `nsyns` from the `nsyns` dataset or an edge-type
  column named exactly `nsyns` (the dataset wins), otherwise 1. A column `n_syns_` is
  ignored (and counted in the report), as in BMTK.
- Port: `receptor_type` of the edge type's dynamics file, an integer between 1 and the
  number of ports of the target type.
- Delay: the `delay` dataset or the edge-type column, converted to steps as NEST does
  (nearest multiple of `dt`, a half rounding up) with a minimum of one step; a delay below
  half a step is an error. The delay histogram in steps is in `net.report` under
  `"delay_steps"`.
- Repeated pairs (multapses) are merged into one synapse with the summed weight (an error
  if their delays differ); autapses are dropped. Both are counted in the report.
- Synapses are stored per (presynaptic population, postsynaptic population, port) block as
  two `SpikingSynapse`s (fast and slow). A block whose synapses share one delay uses the
  constant-delay path of SNNModels; a block with several delays stores one delay per
  synapse.

## Known differences from NEST

- Synaptic input enters the membrane as the mean over the step, NEST uses exact
  propagators; the difference is of order `(dt/tau)^2`.
- The refractory period is `round(t_ref/dt)` steps in SNNModels and `ceil(t_ref/dt)` in
  NEST (a warning is given when they differ).
- State is Float32; the clock accumulates `dt` in Float32, so a spike time exactly on the
  grid can fall one step late at some `dt`.
- Cost grows with the number of blocks (one pair of synapse objects each), not only with
  the number of synapses.

`examples/glif_psc_import/run_small_nll.jl` times the import and the run on the network
`small_nll` and compares the rates with the NEST spikes (see its header for the criterion).
