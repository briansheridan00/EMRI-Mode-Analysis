#!/bin/bash
#SBATCH --job-name=p0-interpolant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/interpolant_%j.out
#SBATCH --error=logs/interpolant_%j.err

# Runs the full p0-interpolant pipeline on a single node:
#   1. create_new_interpolant_mp.py  (parallel grid generation; heavy stage)
#   2. verify_interpolant_mp.py      (parallel cross-validation dataset)
#   3. plot_interpolant_checks.py    (serial contour plots)
#
# Both mp scripts pick up SLURM_CPUS_PER_TASK automatically, so no worker
# count argument is needed. All configuration comes from
# src/ConfigFiles/configuration_interpolant.toml; outputs land in
# src/OutputResults/InterpolantResults/.
#
# Submit from this directory (so the relative logs/ path resolves):
#   mkdir -p logs && sbatch run_interpolant_pipeline.sbatch
#
# Skip stages by exporting RUN_GENERATE/RUN_VERIFY/RUN_PLOT=0, e.g. to
# re-verify an existing grid only:
#   sbatch --export=ALL,RUN_GENERATE=0 run_interpolant_pipeline.sbatch

set -euo pipefail

RUN_GENERATE="${RUN_GENERATE:-1}"
RUN_VERIFY="${RUN_VERIFY:-1}"
RUN_PLOT="${RUN_PLOT:-1}"
CONDA_ENV="${CONDA_ENV:-few-kerr-amp-dev}"

# Activate the few environment. Adapt this block to the cluster
# (e.g. module load miniforge, or an apptainer exec wrapper as in
# few-amp-extended/slurm/run_amp_array.sbatch).
# Conda's activate.d hooks reference unbound variables, so suspend -u.
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
set -u

# Pin threading libraries to 1 thread per process so that all parallelism
# comes from the multiprocessing pool, not from within individual workers.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# sbatch executes a spooled copy of this script, so $0 is useless for path
# resolution; SLURM_SUBMIT_DIR is the directory sbatch was invoked from.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

echo "=================================================="
echo "p0-interpolant pipeline"
echo "  conda env     : $CONDA_ENV"
echo "  cpus per task : ${SLURM_CPUS_PER_TASK:-1}"
echo "  stages        : generate=$RUN_GENERATE verify=$RUN_VERIFY plot=$RUN_PLOT"
echo "=================================================="

if [ "$RUN_GENERATE" -eq 1 ]; then
    echo "--- Stage 1/3: grid generation ---"
    python create_new_interpolant_mp.py
fi

if [ "$RUN_VERIFY" -eq 1 ]; then
    echo "--- Stage 2/3: verification dataset ---"
    python verify_interpolant_mp.py
fi

if [ "$RUN_PLOT" -eq 1 ]; then
    echo "--- Stage 3/3: contour plots ---"
    python plot_interpolant_checks.py
fi

echo "[+] Pipeline complete."
