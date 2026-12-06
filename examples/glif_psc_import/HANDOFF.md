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

Follow the header of `examples/glif_psc_import/run_small_nll.sbatch` (proxy only on the login node, depot on shared
storage with `JULIA_CPU_TARGET="sandybridge;haswell,clone_all"`, precompile on a compute node). Copy both
repositories to ICM (they are not pushed): SNNSonata on `feat/glif-psc-merged` and SNNModels on
`feat/glif-network-support`, and `Pkg.develop` both in `examples/`.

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
  labels exactly `e4Nr5a1`, `e4Rorb`, `e4Scnn1a`, `e4other`? Otherwise change `MERGE` in the sbatch environment.
- Do the synaptic dynamics files hold only `receptor_type`? Other keys split the edge type into extra objects
  (`__g2`) and are reported, they do not change the dynamics.
