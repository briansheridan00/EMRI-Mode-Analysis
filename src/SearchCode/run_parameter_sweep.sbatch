#!/bin/bash
#SBATCH --job-name=emri-mode-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=3500M
#SBATCH --time=60:00:00
#SBATCH --output=logs/sweep_%j.out
#SBATCH --error=logs/sweep_%j.err

# Runs the parallel parameter sweep on a single node. parameter_sweep.py splits
# the samples into one chunk per worker, each worker aggregates its chunk into a
# shard file, and the parent merges the shards into the final output.
#
# The worker count is taken from SLURM_CPUS_PER_TASK automatically, so no
# argument is needed. All configuration comes from
# src/ConfigFiles/configuration.toml; outputs land in ResultsData/SearchResults/.
#
# PREREQUISITE: the samples file (config: samples_file_name) must already exist in
# ResultsData/SearchResults/. Generate it first with script_sample_generation.py,
# which in turn needs the p0 interpolant (see ../Interpolant/README.md).
#
# --mem=0 requests all memory on the node: each worker builds its own FEW
# amplitude module, so memory scales with cpus-per-task. Lower it to a concrete
# value if sharing the node.
#
# Submit from this directory (so the relative logs/ path resolves):
#   mkdir -p logs && sbatch run_parameter_sweep.sbatch

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-few-kerr-amp-dev}"

# Activate the few environment. Adapt this block to the cluster (e.g. module load
# miniforge, or an apptainer exec wrapper as in few-amp-extended/slurm/).
# Conda's activate.d hooks reference unbound variables, so suspend -u.
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
set -u

# Pin threading libraries to 1 thread per process so that all parallelism comes
# from the multiprocessing pool, not from within individual workers.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# sbatch executes a spooled copy of this script, so $0 is useless for path
# resolution; SLURM_SUBMIT_DIR is the directory sbatch was invoked from.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

echo "=================================================="
echo "EMRI mode-selection parameter sweep"
echo "  conda env     : $CONDA_ENV"
echo "  cpus per task : ${SLURM_CPUS_PER_TASK:-1}"
echo "=================================================="

# parameter_sweep.py reads SLURM_CPUS_PER_TASK for its worker count.
python parameter_sweep.py

echo "[+] Sweep job complete."
