# Handoff: run the merged GLIF import of small_nll on ICM

Written 2026-12-06 by the SNNSonata session. Code: SNNSonata branch `feat/glif-psc-merged` (local, unpushed,
from `feat/glif-psc-import`), SNNModels branch `feat/glif-network-support` (head 839b3de). Nothing has been run on
the real small_nll data: this session had no copy of it. All numbers below that concern small_nll are still to be
measured.

## What the importer does (one paragraph)

`import_bmtk_config(config; dt = 0.25, variables, merge_classes)` builds one `GLIF` population per class (column
`pop_name` of `v1_node_types.csv`, the four L4 excitatory labels relabelled to `L4_Exc` through `merge_classes`: 19
populations, 16 728 neurons), with the 3 to 43 node-type parameter sets of each class as an `Indexed` table, one
`DoubleAlphaCurrentSynapse` with 10 ports per class (port polarity read from the sign of the edge weights), and one
multi-receptor `SpikingSynapse` per (pre class, post class) pair (receptor = `receptor_type` of the edge type, weight
= `syn_weight`, delay rounded to the nearest 0.25 ms step per synapse). LGN and background are `Identity` relays driven
by their spike files; LGN pairs with 2 to 4 edges keep all edges. Types of a class with different port kinetics are
refused.

## Inputs on ICM (paths from `small_nll_structure.md`)

- Network: `.../projects/V1_small_train/net_repo/small_nll` (the structure note abbreviates the prefix; locate it
  with `find /network/iss -maxdepth 7 -type d -name small_nll`): `v1_node_types.csv`, `v1_nodes.h5`,
  `components/cell_models/*.json`, `components/synaptic_models/*.json`, `*_edge_types.csv`,
  `v1_v1_edges_bio_trained.h5`, `bkg_v1_edges_bio_trained.h5`, the LGN edge file.
- Run config of the trial: the BMTK `config_<k>.json` of the NEST run (for example
  `configs/8dir_10trials_bio_trained/config_0.json`); its `$LGNINPUT_DIR` and `$BKGINPUT_DIR` are not defined in
  the manifest: put them in a json file (`SMALL_NLL_VARS`).
- LGN and background spike files of the trial, the files named by the config `inputs`. Checked layouts (V1 session):
  LGN is SONATA (`/spikes/lgn/node_ids` int64, `/spikes/lgn/timestamps` float64 ms, 310 430 spikes); background is the
  old BMTK layout (`/spikes/gids`, `/spikes/timestamps`, no population subgroup, no units attribute, ms assumed,
  75 112 spikes). `read_spikes` detects the layout; it errors with "unrecognised spike layout" for anything else. With
  the old layout the importer passes the virtual population name (`bkg`).
- NEST spikes of the same trial (job 4071890_0 for trial 0) for the comparison: `/spikes/v1/node_ids` +
  `/spikes/v1/timestamps`, sorting `none` (unsorted, read as is), ms, node ids = SONATA v1 ids 0..16727, 221 335 spikes.
- Reference rates: `metrics/Rates_DF_bio_trained.csv` (median 2.19 Hz, mean 4.38 Hz, 4 090 core neurons).

## Setup (once)

Follow the header of `examples/glif_psc_import/run_small_nll.sbatch`. Proxy only on the login node, and only to
fetch: Pkg on the login node with a multi-target `JULIA_CPU_TARGET` times out, so warm the depot on a compute node
first (`srun -p compute ... Pkg.precompile()`). Use Julia 1.12 (`JULIAUP_CHANNEL=1.12`; the cluster default is 1.13.2,
the sbatch sets it). Logs go to `logs/` of the submit directory (git-ignored). Copy both
repositories to ICM (they are not pushed): SNNSonata on `feat/glif-psc-merged` and SNNModels on
`feat/glif-network-support`, and `Pkg.develop` both in `examples/`.

## Weight functions of small_nll

The edge types carry `weight_function_recurrent`, `weight_function_lgn`, `weight_function_bkg`. In the Allen
`run_pointnet.py` they return the per-edge `syn_weight` (no `nsyns` factor, sign kept; NEST weight equals the h5
`/0/syn_weight` in 300/300 edges). The importer refuses unknown names unless they are mapped explicitly:
`weight_functions = Dict("weight_function_bkg" => :syn_weight)` (script flag `--weight-function NAME=syn_weight`,
repeatable; the descriptor lists the three names under `ignore_weight_function`, `WEIGHT_FUNCTIONS` overrides). The per-edge `syn_weight`
dataset always overrides a `syn_weight` column of the edge-types table (the bkg table has one, 9.8125, 13.25, ...);
the column is used only for edges without the dataset.

## What to run

    export SMALL_NLL_CONFIG=<config_0.json>  SMALL_NLL_VARS=<vars.json>  NEST_SPIKES=<nest spikes trial 0>  TRIAL=0
    export JULIA_DEPOT_PATH=<shared depot>
    sbatch examples/glif_psc_import/run_small_nll.sbatch                  # 8 threads, dt 0.25, 3000 ms
    sleep 60; sbatch -c 1 examples/glif_psc_import/run_small_nll.sbatch   # 1 thread
    # dt 0.1 (rounding differs from NEST): DT=0.1 sbatch ...

If the LGN/bkg spike files are not those named in the config (or live elsewhere), give them with
`SPIKE_ARGS="--spikes lgn=<file> --spikes bkg=<file>"` (the text `{trial}` is replaced by `TRIAL`). The pass criterion
(fixed before the run): Spearman >= 0.9 of the per-neuron rates of the core neurons (radius 100 um) against NEST,
spikes after 500 ms.

## What to report back

From `run_small_nll.json` and `compare.json` of each job:
1. `read_seconds`, `build_seconds`, `compile_seconds`, `steady_per_simulated_second`, `peak_rss_mib`,
   `rss_after_build_mib`, for 8 and 1 thread (NEST reference: build 62 s, 5.0 s per simulated second at 8 threads).
2. `populations` (expected 21: 19 GLIF + lgn + bkg; `simulated_populations` must be 19), `synapse_objects`
   (expected at most 361 recurrent + 19 LGN + 19 bkg = 399), `synapses_stored` (expected the number of edges
   in the files: 4 349 331 + 7 908 187 + 66 912 = 12 324 430; the importer keeps every edge, so a different number is a bug).
3. `spearman_rates_core` and the per-class table (SNN against NEST median rates). If below 0.9 report it as not matching.
4. Any warning of the import: polarity undeclared for a class (a port with weights of both signs), refractory
   `t_ref` not a multiple of dt, edge-type groups > 1 for an edge population (`edge_report`), `autapses` count.
5. The delay histogram (`delay_steps_histogram`) and the same run at `DT=0.1`.

## Questions that only the cluster answers

- Is `pop_name` the column that holds the 22 labels in `v1_node_types.csv` (the structure note says so), and are the
  labels exactly `e4Nr5a1`, `e4Rorb`, `e4Scnn1a`, `e4other`? Otherwise edit `nodes.v1.merge` in the descriptor.
- Do the synaptic dynamics files hold only `receptor_type`? Other keys are ignored unless `dynamics_params` is in
  `group_by` (the build warns when they differ).

## Import descriptor, edge-type groups and object count

The import is described by `examples/glif_psc_import/small_nll.snn.yaml` (the sbatch passes it with `--descriptor`;
`DESCRIPTOR` names another; schema and defaults in `docs/src/glif_import.md`, section "Import descriptor"). It holds the
class merge (`L4_Exc`), the receptor / weight / delay rules, `ignore_weight_function` names, the spike formats
(`lgn: sonata_spikes`, `bkg: bmtk_legacy_spikes`), `dt` and `neurons_per_thread`. Flags only override it
(`--dt`, `--neurons-per-thread`, `--merge`, `--weight-function`, `--threads`, `--trial`); the old sbatch defaults for
MERGE and WEIGHT_FUNCTIONS are gone (set them only to override). The schema is strict: a typo is an error.

Synapse objects are split only by the columns of `group_by` (here `[model_template]`). The Allen builder columns
`PSP_correction`, `PSP_lognorm_scale`, `PSP_lognorm_shape` are not listed: ignored, with one warning per edge
population that names them (and `ignored_edge_type_columns` in the JSON). Expected: `edge_type_groups` = 1 and
361 + 19 + 19 = 399 synapse objects. If the build says "the synaptic dynamics files differ beyond receptor_type but
dynamics_params is not in group_by", add `dynamics_params` to `group_by` only if those differences matter. With
`multiply_by_nsyns: false`, an edge with `nsyns != 1` raises (it would be lost); `n_syns_` (trailing underscore,
ignored by BMTK) != 1 is counted (`n_syns_not_one`) and warned. Please report the object count, the warnings and
`edge_type_groups` from the run.

## Refractory period

`small_nll.snn.yaml` sets `nodes.v1.refractory_rounding: ceil`: NEST counts `ceil(t_ref/dt)` refractory steps (integer
us tics), SNNModels `round(t_ref/dt)`, so the importer shifts each `t_ref` to `ceil_NEST(t_ref/dt)*dt` (no warning then).
The decay of the after-spike currents over the refractory period uses the shifted value (factor `exp(-k*shift)`, shift <
dt) while NEST uses the nominal one; see "Known differences from NEST" in `docs/src/glif_import.md`.

## Threading

`neurons_per_thread` defaults to 0 in SNNModels (threading off, `src/utils/threading.jl:11`): `-t 8` alone runs the
serial loops, so 1 and 8 threads give the same time and the same spikes. The run script has `--neurons-per-thread auto|N`
(sbatch `NPT`, else the descriptor's `simulation.neurons_per_thread`, else auto when threads > 1, = `set_optimal_neurons_per_thread!`, which times candidates 128..2048 and off)
and records the request, the value used, `julia_threads` and the tuning table in the JSON. Even when on, the delivery stays serial for an object when its target has
one chunk (`threading.jl:249-251`, `multi_receptor_synapse.jl:249-252`) or the spike operations of the step are below
`SYN_MIN_OPS = 8000` (`threading.jl:225`, `multi_receptor_synapse.jl:251,404`), per object. On a 19-class fixture
(399 objects, 18,828 neurons, 4.2M edges, 24 loaded session threads) the tuner measured us/step: off 311, 2048 340,
1024 362, 512 425, 256 435, 128 450: threading is slower at every setting and auto picks off. The delivery is serial
per object (not a library patch); a speedup needs far larger objects or an unloaded node. Check the tuning table in the JSON.

## Known strictness risks for real data (not changed; where a real file could be rejected)

- `src/build/synapses.jl:18,83-84`: edge `model_template` must be `snn:SpikingSynapse`, `static_synapse` or
  `nest:static_synapse` (or absent); any other name (a `static_synapse_hom_w` style name) raises.
- `src/build/inputs.jl:77-83`: every entry of the config `inputs` must be `input_type = "spikes"` with module
  `sonata`, `h5` or `hdf5`, even entries that a `spikes` override would replace; an extra input of another type
  (current clamp, movie) raises.
- `src/build/populations.jl:341-356` (`_per_node_parameters`, used for GLIF at line 273): a per-node HDF5 dataset
  `dynamics_params/<p>` that varies within one node type raises (the class table takes one set per node type).
- `src/build/populations.jl:49-50`: `model_type` must be `point_neuron`, `point_process` or `virtual`.
- `src/build/glif_synapses.jl:106-117`: every edge type needs a `dynamics_params` file with an integer
  `receptor_type >= 1`; other keys of that file are not interpreted, they split the edge type into a separate object.
- `src/templates/glif_double_alpha.jl` (`_glif_type_spec`): non-numeric or non-finite entries in the receptor
  arrays and `glif_parameter_from_nest` validation (e.g. `V_reset >= V_th`) raise.
- The non-GLIF (IF) edge path (`src/build/synapses.jl:_build_edge_population`) does not look at `weight_function`
  at all (silent acceptance, the opposite risk).
