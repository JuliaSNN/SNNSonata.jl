#!/bin/bash
# Slurm job of the ICM cluster (Paris Brain Institute): import, run and (optionally) compare the BMTK network small_nll.
# Everything site-specific is here (partition, memory, Julia depot, juliaup channel, proxy module); the import itself is
# described by small_nll.snn.yaml and run by examples/run_import.jl.
#
# One-time setup. Downloads need the proxy, so they run on the login node. Pkg on the login node with a multi-target
# JULIA_CPU_TARGET times out, so only fetch there and warm (precompile) the depot on a compute node:
#     module load proxy
#     export JULIA_DEPOT_PATH=<shared depot, e.g. /network/iss/<lab>/users/$USER/.julia_snnsonata>
#     export JULIAUP_CHANNEL=1.12                      # the cluster juliaup default is newer than the package supports
#     cd <SNNSonata checkout>
#     julia --project=examples -e 'using Pkg; Pkg.develop([PackageSpec(path="."), PackageSpec(path="<SNNModels clone>")]); Pkg.instantiate()'     # without JULIA_CPU_TARGET
#     (the SNNModels clone must be on branch feat/glif-network-support, or a release that contains it:
#      DoubleAlphaCurrentSynapse, Indexed GLIF parameters and the multi-receptor SpikingSynapse.)
#     srun -p compute -c 4 --mem=16G -t 00:30:00 julia --project=examples -e 'using Pkg; Pkg.precompile()'   # warm the depot on a compute node
# The jobs do not load the proxy: they only read the depot and the network files.
#
# Submit (one job per thread count; stagger by a minute so that the depot is not precompiled twice):
#     export CONFIG=<run config of the trial, BMTK json>
#     export VARS=<json with the $VARS of the config that its manifest does not set>   # optional
#     export NEST_SPIKES=<NEST spikes of the same trial, SONATA h5>                    # optional: compare with NEST
#     export TRIAL=0                                                                   # replaces {trial} in VARS-free options
#     sbatch examples/small_nll/run.sbatch               # 8 threads (default)
#     sleep 60; sbatch -c 1 examples/small_nll/run.sbatch # 1 thread
#
# Environment: CONFIG (required), DESCRIPTOR (default examples/small_nll/small_nll.snn.yaml of the checkout), VARS,
#          SPIKE_ARGS (extra `--spikes POP=FILE` options, one string; the text {trial} is replaced), NEST_SPIKES (the text
#          {trial} is replaced), TRIAL (default 0), JULIAUP_CHANNEL (default 1.12), OUT_ROOT (default ./small_nll_runs),
#          JULIA_DEPOT_PATH (required). Overrides of the descriptor, passed as flags only when set: NPT (neurons per
#          thread: auto or N), DT (ms), DURATION (ms; default run.tstop of the config), MERGE (LABEL,LABEL=CLASS),
#          WEIGHT_FUNCTIONS (names mapped to syn_weight).
# Outputs: $OUT_ROOT/<jobid>_c<cpus>/{run.json,rates.tsv,spikes_core.h5,spikes_all.h5,compare.json};
#          logs in ./logs/ of the submit directory (git-ignored: submit from a directory outside the checkout if you prefer).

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
: "${CONFIG:?set CONFIG to the BMTK run config of the trial}"

mkdir -p logs

export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:?set JULIA_DEPOT_PATH to the shared Julia depot built on the login node}"
export JULIAUP_CHANNEL="${JULIAUP_CHANNEL:-1.12}"
THREADS="${SLURM_CPUS_PER_TASK:-1}"
export JULIA_NUM_THREADS="$THREADS"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
OUT="${OUT_ROOT:-$REPO/small_nll_runs}/${SLURM_JOB_ID:-local}_c${THREADS}"
TRIAL="${TRIAL:-0}"
DESCRIPTOR="${DESCRIPTOR:-$REPO/examples/small_nll/small_nll.snn.yaml}"

ARGS=("$CONFIG" --descriptor "$DESCRIPTOR" --threads "$THREADS" --trial "$TRIAL" --out "$OUT")
[[ -n "${DT:-}" ]] && ARGS+=(--dt "$DT")
[[ -n "${NPT:-}" ]] && ARGS+=(--neurons-per-thread "$NPT")
[[ -n "${DURATION:-}" ]] && ARGS+=(--duration "$DURATION")
[[ -n "${VARS:-}" ]] && ARGS+=(--vars "$VARS")
[[ -n "${MERGE:-}" ]] && ARGS+=(--merge "$MERGE")
for name in ${WEIGHT_FUNCTIONS:-}; do ARGS+=(--weight-function "$name=syn_weight"); done
if [[ -n "${SPIKE_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    ARGS+=($SPIKE_ARGS)
fi

julia --project="$REPO/examples" -t "$THREADS" "$REPO/examples/run_import.jl" "${ARGS[@]}"

if [[ -n "${NEST_SPIKES:-}" ]]; then
    julia --project="$REPO/examples" "$REPO/examples/compare_rates.jl" "$OUT" "${NEST_SPIKES//\{trial\}/$TRIAL}"
fi
