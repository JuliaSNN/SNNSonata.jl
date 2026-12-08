# small_nll: a BMTK/PointNet GLIF network imported into SNNModels

`small_nll` is a V1 network built with the Allen Institute builder and run with BMTK PointNet on NEST
(`glif_psc_double_alpha`): 16,728 simulated V1 neurons in 22 node-type labels (19 classes once the four L4 excitatory
labels are merged), driven by an LGN and a background spike source, with 12,324,430 synapses. This folder imports it with
SNNSonata, runs it in SNNModels and compares the rates with the NEST run. The package and the scripts in `examples/` are
general; everything specific to this dataset is in `small_nll.snn.yaml` and in `run.sbatch` (the ICM cluster).

## Files

| File | What it is |
|---|---|
| `small_nll.snn.yaml` | Import descriptor: class column `pop_name` and the L4 merge, receptor / weight / delay rules, the three `weight_function_*` names, edge-type grouping, spike file formats, `dt`, and the `analysis:` block (population `v1`, core = sqrt(x^2 + z^2) < 100 um, 500 ms transient). |
| `run.sbatch` | Slurm job of the ICM cluster: partition, memory, Julia depot, juliaup channel, proxy notes; runs `../run_import.jl` and, if NEST spikes are given, `../compare_rates.jl`. |
| `HANDOFF.md` | The checklist written before the first run on the real data (what to run, what to report). |

The generic scripts are `examples/run_import.jl` (import, run, timers, per-neuron rates) and `examples/compare_rates.jl`
(Spearman of the per-neuron rates of the core neurons against a NEST spike file, and a per-class table).

## What you need

- The network files: `v1_node_types.csv`, `v1_nodes.h5` (with the columns `x`, `z`), the LGN and background node files,
  `components/cell_models/*.json`, `components/synaptic_models/*.json`, the `*_edge_types.csv` and the edge files.
- The BMTK run config of a trial (`config_<k>.json`). Its `$LGNINPUT_DIR` and `$BKGINPUT_DIR` are not defined in its manifest:
  give them in a JSON file (`--vars`). The LGN spike file is in the SONATA layout (`/spikes/lgn/{node_ids,timestamps}`), the
  background file in the old BMTK layout (`/spikes/{gids,timestamps}`); the descriptor says which (`inputs:`).
- For the comparison: the NEST spike file of the same trial (SONATA, `/spikes/v1/...`, node ids 0..16727).
- SNNModels on the branch with `DoubleAlphaCurrentSynapse`, `Indexed` GLIF parameters and the multi-receptor
  `SpikingSynapse` (`feat/glif-network-support`, or a release that contains it), Julia 1.12.

## Run locally

```
julia --project=examples -t 8 examples/run_import.jl <config_0.json> --descriptor examples/small_nll/small_nll.snn.yaml \
    --vars vars.json --threads 8 --out run0
julia --project=examples examples/compare_rates.jl run0 <nest_spikes_trial0.h5>
```

`run_import.jl --smoke` runs the same code on the small synthetic fixture of the test suite. `{trial}` in `--vars` and
`--spikes` values is replaced by `--trial` (the trials have one spike file each).

## Run on Slurm (ICM)

Read the header of `run.sbatch` (one-time depot setup: the proxy only on the login node, the depot warmed on a compute
node). Then

```
export CONFIG=<config_0.json> VARS=<vars.json> NEST_SPIKES=<nest spikes trial 0> TRIAL=0 JULIA_DEPOT_PATH=<shared depot>
sbatch examples/small_nll/run.sbatch                # 8 threads
sleep 60; sbatch -c 1 examples/small_nll/run.sbatch # 1 thread
```

## What the descriptor decides

- Classes: one GLIF population per value of the node-type column `pop_name`; `e4Nr5a1, e4Rorb, e4Scnn1a, e4other` merge into
  `L4_Exc` (22 labels, 19 populations).
- Receptor: `receptor_type` of the synaptic dynamics file (base 1). Weight: `syn_weight`, signed, no `nsyns` factor
  (`multiply_by_nsyns: false`; an edge with `nsyns != 1` is an error); the per-edge dataset wins over the edge-type column.
  The three `weight_function_*` names return the per-edge `syn_weight` and are listed under `ignore_weight_function`. Delay:
  `delay`, rounded to the nearest 0.25 ms step as NEST does.
- Grouping: one synapse object per (pre class, post class); only `model_template` splits objects. The builder columns
  `PSP_correction`, `PSP_lognorm_scale`, `PSP_lognorm_shape` are ignored (with one warning that lists them).
- LGN pairs with several edges keep every edge. `dt` 0.25 ms; threading is tuned automatically (`neurons_per_thread: auto`).
- The analysis: population `v1`, core neurons within 100 um of the axis (4,090 neurons), 500 ms transient.

## Results (measured on the cluster, 3000 ms trials, `dt` 0.25 ms)

- Import: 12,324,430 synapses (exactly the number of edges) in 390 synapse objects (352 v1_to_v1 + 19 lgn_to_v1 + 19
  bkg_to_v1; 9 of the 361 class pairs have no edges).
- Activity: Spearman 0.9775 of the per-neuron rates of the core neurons against NEST, over 10 trials (criterion 0.9).
- Speed per simulated second: 2.11 s at 8 threads (neurons per thread chosen by the tuner, 256), 3.88 s at 1 thread; NEST
  5.0 s.
- `refractory_rounding: ceil` (the NEST refractory step count) gave Spearman 0.9771, not closer to NEST than `round`, so the
  descriptor keeps `round`.

## Known differences from NEST

See "Known differences from NEST" in `docs/src/glif_import.md`: synaptic input enters the membrane as the mean over the step
(NEST uses exact propagators), the refractory period is `round(t_ref/dt)` steps against NEST's `ceil`, state is Float32, no
plasticity, no noise.
