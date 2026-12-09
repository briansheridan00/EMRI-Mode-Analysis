### === p0 interpolant: cross-validation (parallel) ===
# Draws random test points over (log10 m1, log10 m2, a, e0), computes the true p0 and inspiral
# durations with FEW and compares them with the interpolant (absolute / relative errors).
#
# Configuration: src/ConfigFiles/configuration_interpolant.toml
# Output: src/OutputResults/InterpolantResults/<save_file_name>_verification.h5 (+ log)
#
# Usage:
#   python src/Interpolant/verify_interpolant_mp.py [NCPUS]

from datetime import datetime
from pathlib import Path
import tomllib
import os
import sys
sys.dont_write_bytecode = True # Does not generate __pycache__ file
import time
import multiprocessing as mp
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

# --- Dual Output Logger for Printing to both Console and File ---
class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# ==================== DYNAMIC PATH SYSTEM ====================
# Resolve directory hierarchy relative to this file:
# parents[0] = src/Interpolant
# parents[1] = src
# parents[2] = ~ (PROJECT ROOT)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Define source directories
CONFIG_DIR = PROJECT_ROOT / "src" / "ConfigFiles"
config_path = CONFIG_DIR / "configuration_interpolant.toml"

# Define output directories and ensure they exist
RESULTS_DIR = PROJECT_ROOT / "src" / "OutputResults" / "InterpolantResults"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Only the imports required by the workers live at module level: under the
# 'spawn' start method every worker re-imports this module.
from few.utils.utility import get_p_at_t
from few.trajectory.ode.flux import KerrEccEqFlux
from few.trajectory.inspiral import EMRIInspiral

SECONDS_PER_YEAR = 60.0 * 60.0 * 24.0 * 365.25

# =============================================================

# Per-worker trajectory object: EMRIInspiral is not picklable, so each worker
# process builds its own copy once via the Pool initializer.
_worker_traj = None

def init_worker():
    global _worker_traj
    _worker_traj = EMRIInspiral(func=KerrEccEqFlux)


def compute_test_point(args):
    """Compute the ground-truth p0 and inspiral durations for one random sample.

    The interpolated p0 is evaluated in the parent (vectorized); each worker
    performs the expensive root-find plus the two trajectory integrations.
    Returns NaNs for any quantity that fails to evaluate.
    """
    idx, m1, m2, a, e0, p0_interp, fixed_xI0, target_T = args

    traj = _worker_traj

    p0_true = np.nan
    t_true_yr = np.nan
    t_interp_yr = np.nan

    try:
        # Generate the ground truth p0 profile parameters
        traj_args = [m1, m2, a, e0, fixed_xI0]
        p0_true = get_p_at_t(
            traj, target_T, traj_args, traj_kwargs={}, xtol=1e-15, rtol=1e-15, bounds=None
        )

        # Calculate actual Inspiral Duration in Years from both True and Interp p0 values
        res_true = traj(m1, m2, a, p0_true, e0, fixed_xI0, T=target_T)
        res_interp = traj(m1, m2, a, p0_interp, e0, fixed_xI0, T=target_T)

        t_true_yr = res_true[0][-1] / SECONDS_PER_YEAR
        t_interp_yr = res_interp[0][-1] / SECONDS_PER_YEAR
    except Exception as e:
        print(f"Sample {idx+1} failed to evaluate: {e}", flush=True)

    return idx, p0_true, t_true_yr, t_interp_yr


if __name__ == "__main__":
    start_time = time.perf_counter()

    # Number of parallel workers: explicit arg > SLURM env > 1
    if len(sys.argv) > 2:
        print('Error: invalid number of arguments', file=sys.stderr)
        print('Usage: verify_interpolant_mp.py [NCPUS]', file=sys.stderr)
        sys.exit(1)
    elif len(sys.argv) == 2:
        NCPUS = int(sys.argv[1])
    else:
        NCPUS = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))

    # Load configuration safely
    with open(config_path, "rb") as file:
        config = tomllib.load(file)

    save_file_name = config["save_file_name"] 

    # Define log file output
    log_file_path = RESULTS_DIR / f"verification_output_log_{save_file_name}.txt"   

    # Redirect all print outputs to file in the src/OutputResults directory
    sys.stdout = DualLogger(log_file_path)

    # Import Few and print information
    import few
    print(rf"Few version: {few.__version__}")
    print(rf"Few module location: {few.__file__}")
    print(rf"Number of worker processes: {NCPUS}")

    testing_points_number = config.get("number_of_testing_points", 15)
    interpolant_method = config["interpolant_method"]

    interpolant_file_path = RESULTS_DIR / f"{save_file_name}.h5"
    verification_file_path = RESULTS_DIR / f"{save_file_name}_verification.h5"

    if testing_points_number <= 0:
        sys.exit("number_of_testing_points must be positive to build a verification dataset.")

    # --- Load the saved 4D interpolant data grid ---
    if not interpolant_file_path.exists():
        sys.exit(f"Interpolant file not found: {interpolant_file_path}. Run create_new_interpolant_mp.py first.")

    with h5py.File(interpolant_file_path, "r") as hf:
        log10_m1_range = hf["log10_m1_range"][:]
        log10_m2_range = hf["log10_m2_range"][:]
        a_range = hf["a_range"][:]
        e0_range = hf["e0_range"][:]
        p0_grid_4d = hf["p0_grid_4d"][:]

        global_target_T_value = hf.attrs["global_target_T_value"]
        # Fall back to config values for attrs absent from older interpolant files
        fixed_xI0 = hf.attrs.get("fixed_xI0", config["fixed_xI0"])
        interpolant_method = hf.attrs.get("interpolant_method", interpolant_method)

    print(f"[+] Loaded interpolant data grid from {interpolant_file_path}")

    # Reconstruct a single unified 4D interpolator over Log/Linear mixed space
    unified_interpolator = RegularGridInterpolator(
        (log10_m1_range, log10_m2_range, a_range, e0_range),
        p0_grid_4d,
        method=interpolant_method,
        bounds_error=False,
        fill_value=None
    )

    # --- Draw randomized cross-validation samples in the unified 4D space ---
    random_seed = 101
    np.random.seed(random_seed)

    m1_samples = np.empty(testing_points_number)
    m2_samples = np.empty(testing_points_number)
    a_samples = np.empty(testing_points_number)
    e0_samples = np.empty(testing_points_number)

    for idx in range(testing_points_number):
        # Generate fully continuous parameters in our domain space
        m1_samples[idx] = 10 ** np.random.uniform(log10_m1_range.min(), log10_m1_range.max())
        m2_samples[idx] = 10 ** np.random.uniform(log10_m2_range.min(), log10_m2_range.max())
        a_samples[idx] = np.random.uniform(a_range.min(), a_range.max())
        e0_samples[idx] = np.random.uniform(e0_range.min(), e0_range.max())

    # Query the unified 4D interpolator using log coordinates (vectorized)
    eval_coords = np.column_stack((
        np.log10(m1_samples), np.log10(m2_samples), a_samples, e0_samples
    ))
    p0_interp = unified_interpolator(eval_coords)

    # --- Evaluate the ground truth at every sample in parallel ---
    print(f"\n--- Evaluating Accuracy over {testing_points_number} Randomized Cross-Validation Samples ---")

    task_args = [
        (idx, m1_samples[idx], m2_samples[idx], a_samples[idx], e0_samples[idx],
         p0_interp[idx], fixed_xI0, global_target_T_value)
        for idx in range(testing_points_number)
    ]

    p0_true = np.full(testing_points_number, np.nan)
    t_true_yr = np.full(testing_points_number, np.nan)
    t_interp_yr = np.full(testing_points_number, np.nan)

    if NCPUS > 1:
        ctx = mp.get_context('spawn')
        with ctx.Pool(processes=NCPUS, initializer=init_worker) as pool:
            for idx, p0_val, t_true, t_interp in pool.imap_unordered(compute_test_point, task_args):
                p0_true[idx] = p0_val
                t_true_yr[idx] = t_true
                t_interp_yr[idx] = t_interp
    else:
        init_worker()
        for args in task_args:
            idx, p0_val, t_true, t_interp = compute_test_point(args)
            p0_true[idx] = p0_val
            t_true_yr[idx] = t_true
            t_interp_yr[idx] = t_interp

    abs_err = np.abs(p0_true - p0_interp)
    rel_err = abs_err / np.abs(p0_true)
    dt_yr = np.abs(t_true_yr - t_interp_yr)

    # --- Print the cross-validation table (in sample order) ---
    header_fmt = "{:<6} | {:<9} | {:<9} | {:<16} | {:<10} | {:<10} | {:<9} | {:<9} | {:<9} | {:<9} | {:<9}"
    row_fmt    = "{:<6} | {:.2e} |  {:.2f} |  ({:.2f}, {:.2f}) | {:<10.5f} | {:<10.5f} | {:.2e} | {:.2e} | {:<9.4f} | {:<9.4f} | {:.1e}"

    print(header_fmt.format(
        "Sample", "m1 (True)", "m2 (True)", "Coords (a, e0)", "True p0", "Interp p0", "Abs Err", "Rel Err", "True T(yr)", "Interp T", "dT (yr)"
    ))
    print("-" * 145)

    for idx in range(testing_points_number):
        if np.isnan(p0_true[idx]):
            print(f"{idx+1:<6} | Evaluation failed (see log above); stored as NaN.")
            continue
        print(row_fmt.format(
            idx+1, m1_samples[idx], m2_samples[idx], a_samples[idx], e0_samples[idx],
            p0_true[idx], p0_interp[idx], abs_err[idx], rel_err[idx],
            t_true_yr[idx], t_interp_yr[idx], dt_yr[idx]
        ))

    valid = ~np.isnan(p0_true)
    if np.any(valid):
        print("-" * 145)
        print(f"Mean Absolute Error : {np.nanmean(abs_err):.2e}  |  Mean Relative Error : {np.nanmean(rel_err):.2e}")
        print(f"Max Absolute Error  : {np.nanmax(abs_err):.2e}  |  Max Relative Error  : {np.nanmax(rel_err):.2e}")
        print(f"Mean Time Diff (yr) : {np.nanmean(dt_yr):.2e}  |  Max Time Diff (yr)  : {np.nanmax(dt_yr):.2e}")

    # --- Write the verification dataset to HDF5 (mirrors interpolant structure) ---
    with h5py.File(verification_file_path, "w") as hf:
        hf.attrs["description"] = "Randomized cross-validation dataset for the unified 4D EMRI p0 interpolant."
        hf.attrs["timestamp"] = datetime.now().isoformat()
        hf.attrs["source_interpolant_file"] = str(interpolant_file_path)
        hf.attrs["global_target_T_value"] = global_target_T_value
        hf.attrs["fixed_xI0"] = fixed_xI0
        hf.attrs["interpolant_method"] = interpolant_method
        hf.attrs["random_seed"] = random_seed
        hf.attrs["number_of_testing_points"] = testing_points_number
        hf.attrs["number_of_failed_points"] = int(np.sum(~valid))

        hf.create_dataset("m1_samples", data=m1_samples)
        hf.create_dataset("m2_samples", data=m2_samples)
        hf.create_dataset("log10_m1_samples", data=np.log10(m1_samples))
        hf.create_dataset("log10_m2_samples", data=np.log10(m2_samples))
        hf.create_dataset("a_samples", data=a_samples)
        hf.create_dataset("e0_samples", data=e0_samples)

        hf.create_dataset("p0_true", data=p0_true)
        hf.create_dataset("p0_interp", data=p0_interp)
        hf.create_dataset("abs_err", data=abs_err)
        hf.create_dataset("rel_err", data=rel_err)

        hf.create_dataset("t_true_yr", data=t_true_yr)
        hf.create_dataset("t_interp_yr", data=t_interp_yr)
        hf.create_dataset("dt_yr", data=dt_yr)

    print(f"\n[+] Verification dataset written hierarchically to {verification_file_path}")

    end_time = time.perf_counter()
    print(f"[+] All standard prints archived smoothly inside log path: {log_file_path}")
    print(f"[+] Total elapsed time = {end_time - start_time:.1f} secs")
