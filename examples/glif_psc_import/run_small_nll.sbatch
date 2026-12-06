#!/bin/bash
# Run the SNNModels import of the BMTK network small_nll (19 GLIF populations) and compare it with NEST.
#
# One-time setup. Downloads need the proxy, so they run on the login node; but Pkg on the login node with a
# multi-target JULIA_CPU_TARGET times out: only fetch there, and warm (precompile) the depot on a compute node.
#     module load proxy
#     export JULIA_DEPOT_PATH=<shared depot, e.g. /network/iss/bacci/users/$USER/.julia_snnsonata>
#     export JULIAUP_CHANNEL=1.12
#     cd <SNNSonata checkout, branch feat/glif-psc-merged>
#     julia --project=examples -e 'using Pkg; Pkg.develop([PackageSpec(path="."), PackageSpec(path="<SNNModels clone>")]); Pkg.instantiate()'     # without JULIA_CPU_TARGET
#     (the SNNModels clone must be on branch feat/glif-network-support, or a release that contains it:
#      DoubleAlphaCurrentSynapse, Indexed GLIF parameters and the multi-receptor SpikingSynapse.)
#     srun -p compute -c 4 --mem=16G -t 00:30:00 julia --project=examples -e 'using Pkg; Pkg.precompile()'   # warm the depot on a compute node
# The jobs below do not load the proxy: they only read the depot and the network files.
#
# Submit (one job per thread count; stagger by a minute so that the depot is not precompiled twice):
#     export SMALL_NLL_CONFIG=<run config of the trial, BMTK json>
#     export SMALL_NLL_VARS=<json with the $VARS of the config that its manifest does not set>   # optional
#     export NEST_SPIKES=<NEST spikes of the same trial, SONATA h5>                              # optional
#     export TRIAL=0
#     sbatch examples/glif_psc_import/run_small_nll.sbatch               # 8 threads (default)
#     sleep 60; sbatch -c 1 examples/glif_psc_import/run_small_nll.sbatch # 1 thread
#
# Environment: SMALL_NLL_CONFIG (required), DESCRIPTOR (import descriptor, default examples/glif_psc_import/small_nll.snn.yaml
#          of the checkout: it holds the class merge, weight/delay/receptor rules, grouping, spike formats, dt and
#          neurons_per_thread), SMALL_NLL_VARS, SPIKE_ARGS (extra `--spikes POP=FILE` options, one string; the text
#          {trial} is replaced), NEST_SPIKES, TRIAL (default 0), JULIAUP_CHANNEL (default 1.12), OUT_ROOT (default
#          ./small_nll_runs), JULIA_DEPOT_PATH. Overrides of the descriptor, passed as flags only when set: NPT (neurons
#          per thread: auto or N), DT (ms), DURATION (ms; default run.tstop of the config), MERGE
#          (LABEL,LABEL=CLASS), WEIGHT_FUNCTIONS (names mapped to syn_weight).
# Outputs: $OUT_ROOT/<jobid>_c<cpus>/{run_small_nll.json,rates.tsv,spikes_core.h5,spikes_all.h5,compare.json};
#          logs in ./logs/ of the submit directory (git-ignored: submit from a directory outside the checkout
#          if you prefer).

#SBATCH --job-name=small_nll_snn
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
: "${SMALL_NLL_CONFIG:?set SMALL_NLL_CONFIG to the BMTK run config of the trial}"

mkdir -p logs

export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:?set JULIA_DEPOT_PATH to the shared Julia depot built on the login node}"
THREADS="${SLURM_CPUS_PER_TASK:-1}"
export JULIA_NUM_THREADS="$THREADS"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
OUT="${OUT_ROOT:-$REPO/small_nll_runs}/${SLURM_JOB_ID:-local}_c${THREADS}"
TRIAL="${TRIAL:-0}"
DESCRIPTOR="${DESCRIPTOR:-$REPO/examples/glif_psc_import/small_nll.snn.yaml}"
export JULIAUP_CHANNEL=1.12
#     cd <SNNSonata checkout, branch feat/glif-psc-merged>
#     julia --project=examples -e 'using Pkg; Pkg.develop([PackageSpec(path="."), PackageSpec(path="<SNNModels clone>")]); Pkg.instantiate()'     # without JULIA_CPU_TARGET
#     (the SNNModels clone must be on branch feat/glif-network-support, or a release that contains it:
#      DoubleAlphaCurrentSynapse, Indexed GLIF parameters and the multi-receptor SpikingSynapse.)
#     srun -p compute -c 4 --mem=16G -t 00:30:00 julia --project=examples -e 'using Pkg; Pkg.precompile()'   # warm the depot on a compute node
# The jobs below do not load the proxy: they only read the depot and the network files.
#
# Submit (one job per thread count; stagger by a minute so that the depot is not precompiled twice):
#     export SMALL_NLL_CONFIG=<run config of the trial, BMTK json>
#     export SMALL_NLL_VARS=<json with the $VARS of the config that its manifest does not set>   # optional
#     export NEST_SPIKES=<NEST spikes of the same trial, SONATA h5>                              # optional
#     export TRIAL=0
#     sbatch examples/glif_psc_import/run_small_nll.sbatch               # 8 threads (default)
#     sleep 60; sbatch -c 1 examples/glif_psc_import/run_small_nll.sbatch # 1 thread
#
# Environment: SMALL_NLL_CONFIG (required), DESCRIPTOR (import descriptor, default examples/glif_psc_import/small_nll.snn.yaml
#          of the checkout: it holds the class merge, weight/delay/receptor rules, grouping, spike formats, dt and
#          neurons_per_thread), SMALL_NLL_VARS, SPIKE_ARGS (extra `--spikes POP=FILE` options, one string; the text
#          {trial} is replaced), NEST_SPIKES, TRIAL (default 0), JULIAUP_CHANNEL (default 1.12), OUT_ROOT (default
#          ./small_nll_runs), JULIA_DEPOT_PATH. Overrides of the descriptor, passed as flags only when set: NPT (neurons
#          per thread: auto or N), DT (ms), DURATION (ms; default run.tstop of the config), MERGE
#          (LABEL,LABEL=CLASS), WEIGHT_FUNCTIONS (names mapped to syn_weight).
# Outputs: $OUT_ROOT/<jobid>_c<cpus>/{run_small_nll.json,rates.tsv,spikes_core.h5,spikes_all.h5,compare.json};
#          logs in ./logs/ of the submit directory (git-ignored: submit from a directory outside the checkout
#          if you prefer).

#SBATCH --job-name=small_nll_snn
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
: "${SMALL_NLL_CONFIG:?set SMALL_NLL_CONFIG to the BMTK run config of the trial}"

mkdir -p logs

export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:?set JULIA_DEPOT_PATH to the shared Julia depot built on the login node}"
THREADS="${SLURM_CPUS_PER_TASK:-1}"
export JULIA_NUM_THREADS="$THREADS"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
OUT="${OUT_ROOT:-$REPO/small_nll_runs}/${SLURM_JOB_ID:-local}_c${THREADS}"
TRIAL="${TRIAL:-0}"
MERGE_DEFAULT="e4Nr5a1,e4Rorb,e4Scnn1a,e4other=L4_Exc"
MERGE="${MERGE:-$MERGE_DEFAULT}"
# small_nll: the three weight functions of the Allen run_pointnet.py return the per-edge syn_weight.
WEIGHT_FUNCTIONS="${WEIGHT_FUNCTIONS:-weight_function_recurrent weight_function_lgn weight_function_bkg}"
export JULIAUP_CHANNEL="${JULIAUP_CHANNEL:-1.12}"      # the cluster juliaup default is 1.13.2

ARGS=("$SMALL_NLL_CONFIG" --descriptor "$DESCRIPTOR" --threads "$THREADS" --trial "$TRIAL" --out "$OUT")
[[ -n "${DT:-}" ]] && ARGS+=(--dt "$DT")
[[ -n "${NPT:-}" ]] && ARGS+=(--neurons-per-thread "$NPT")
[[ -n "${DURATION:-}" ]] && ARGS+=(--duration "$DURATION")
[[ -n "${SMALL_NLL_VARS:-}" ]] && ARGS+=(--vars "$SMALL_NLL_VARS")
[[ -n "${MERGE:-}" ]] && ARGS+=(--merge "$MERGE")
for name in ${WEIGHT_FUNCTIONS:-}; do ARGS+=(--weight-function "$name=syn_weight"); done
if [[ -n "${SPIKE_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    ARGS+=($SPIKE_ARGS)
fi

julia --project="$REPO/examples" -t "$THREADS" \
    "$REPO/examples/glif_psc_import/run_small_nll.jl" "${ARGS[@]}"

if [[ -n "${NEST_SPIKES:-}" ]]; then
    julia --project="$REPO/examples" \
        "$REPO/examples/glif_psc_import/compare_small_nll.jl" "$OUT" "${NEST_SPIKES//\{trial\}/$TRIAL}"
fi
