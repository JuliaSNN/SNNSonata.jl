#!/bin/bash
# Time the SNNModels import of the BMTK network small_nll and compare it with NEST.
#
# Submit from the SNNSonata repository, one job per thread count, submissions staggered by a
# minute so that the shared depot is not touched concurrently:
#     export SMALL_NLL_CONFIG=<run config of the trial>      # BMTK run config (json)
#     export SMALL_NLL_VARS=<json with the $VARS of the config not set by its manifest>
#     export NEST_SPIKES=<spikes.h5 written by NEST for the same trial>   # optional
#     sbatch examples/glif_psc_import/run_small_nll.sbatch            # 8 threads
#     sleep 60; sbatch -c 1 examples/glif_psc_import/run_small_nll.sbatch  # 1 thread
#
# Inputs (environment): SMALL_NLL_CONFIG (required), SMALL_NLL_VARS, NEST_SPIKES, DT (default
#          0.25), REPS (default 3), OUT_ROOT (default ./small_nll_runs), JULIA_DEPOT_PATH
#          (default $HOME/.julia_snnsonata, built once on the login node with
#          `julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate();
#          Pkg.precompile()'` after `module load proxy`).
# Outputs: $OUT_ROOT/<jobid>_c<cpus>/{spikes.h5,timings.json}; logs in ./logs/.

#SBATCH --job-name=small_nll_snn
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
: "${SMALL_NLL_CONFIG:?set SMALL_NLL_CONFIG to the BMTK run config of the trial}"

mkdir -p logs
module load proxy 2>/dev/null || true         # compute nodes reach the network only through it

export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-$HOME/.julia_snnsonata}"
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
OUT="${OUT_ROOT:-$REPO/small_nll_runs}/${SLURM_JOB_ID:-local}_c${JULIA_NUM_THREADS}"

ARGS=("$SMALL_NLL_CONFIG" --dt "${DT:-0.25}" --reps "${REPS:-3}" --out "$OUT")
[[ -n "${SMALL_NLL_VARS:-}" ]] && ARGS+=(--vars "$SMALL_NLL_VARS")
[[ -n "${NEST_SPIKES:-}" ]] && ARGS+=(--nest-spikes "$NEST_SPIKES")

julia --project="$REPO/examples" -t "$JULIA_NUM_THREADS" \
    "$REPO/examples/glif_psc_import/run_small_nll.jl" "${ARGS[@]}"
