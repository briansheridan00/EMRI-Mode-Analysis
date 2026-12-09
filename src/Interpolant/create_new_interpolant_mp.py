### === p0 interpolant: grid generation (parallel) ===
# Builds the 4D grid of initial semi-latus rectum p0 over (log10 m1, log10 m2, a, e0) giving an
# inspiral of fixed duration T, one worker task per fixed (m1, m2) slice. Failed points in the
# extreme (high a, high e0) corner are patched by nearest-neighbour filling per 2D slice.
#
# Configuration: src/ConfigFiles/configuration_interpolant.toml
# Output: src/OutputResults/InterpolantResults/<save_file_name>.h5 (+ log)
#
# Usage:
#   python src/Interpolant/create_new_interpolant_mp.py [NCPUS]
#   (NCPUS: explicit argument > SLURM_CPUS_PER_TASK > 1)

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
from scipy.interpolate import griddata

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
# Path(__file__) is '.../ParameterSearchDirectory/src/Interpolant/create_new_interpolant_mp.py'
# parents[0] = src/Interpolant
# parents[1] = src
# parents[2] = ~ (PROJECT ROOT)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Add PROJECT_ROOT to sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Define source directories
CONFIG_DIR = PROJECT_ROOT / "src" / "ConfigFiles"
config_path = CONFIG_DIR / "configuration_interpolant.toml"

# Define output directories and ensure they exist
RESULTS_DIR = PROJECT_ROOT / "src" / "OutputResults" / "InterpolantResults"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Only the imports required by the grid-generation workers live at module
# level: under the 'spawn' start method every worker re-imports this module,
# so heavy parent-only imports (matplotlib) are deferred to __main__.
from few.utils.utility import get_p_at_t
from few.trajectory.ode.flux import KerrEccEqFlux
from few.trajectory.inspiral import EMRIInspiral

# =============================================================

# Per-worker trajectory object: EMRIInspiral is not picklable, so each worker
# process builds its own copy once via the Pool initializer and reuses it for
# every slice it is handed.
_worker_traj = None

def init_worker():
    global _worker_traj
    _worker_traj = EMRIInspiral(func=KerrEccEqFlux)


def compute_slice(args):
    """Compute one (a, e0) 2D slice of the p0 grid at fixed (m1, m2).

    Intended for use with multiprocessing.Pool. Returns the slice indices,
    the (patched) 2D results array, and the number of NaN slots patched.
    """
    idx1, idx2, m1_val, m2_val, a_range, e0_range, fixed_xI0, target_T = args

    traj = _worker_traj

    results_arr = np.full((len(a_range), len(e0_range)), np.nan)

    for i, a in enumerate(a_range):
        for j, e0 in enumerate(e0_range):
            try:
                traj_args = [m1_val, m2_val, a, e0, fixed_xI0]
                p0_val = get_p_at_t(
                    traj,
                    target_T,
                    traj_args,
                    traj_kwargs={},
                    xtol=1e-15,
                    rtol=1e-15,
                    bounds=None,
                )
                results_arr[i, j] = p0_val
            except Exception:
                continue

    # Patch missing NaN elements at the 2D slice level before returning
    failed_runs = np.argwhere(np.isnan(results_arr))
    if len(failed_runs) > 0:
        A_idx, E0_idx = np.meshgrid(np.arange(len(a_range)), np.arange(len(e0_range)), indexing='ij')
        is_valid = ~np.isnan(results_arr)
        valid_coords = np.column_stack((A_idx[is_valid], E0_idx[is_valid]))
        failed_coords = np.column_stack((A_idx[~is_valid], E0_idx[~is_valid]))
        valid_values = results_arr[is_valid]

        filled_values = griddata(points=valid_coords, values=valid_values, xi=failed_coords, method='nearest')
        results_arr[~is_valid] = filled_values

    return idx1, idx2, results_arr, len(failed_runs)


if __name__ == "__main__":
    start_time = time.perf_counter()

    # Number of parallel workers: explicit arg > SLURM env > 1
    if len(sys.argv) > 2:
        print('Error: invalid number of arguments', file=sys.stderr)
        print('Usage: create_new_interpolant_mp.py [NCPUS]', file=sys.stderr)
        sys.exit(1)
    elif len(sys.argv) == 2:
        NCPUS = int(sys.argv[1])
    else:
        NCPUS = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))

    # Load configuration safely
    with open(config_path, "rb") as file:
        config = tomllib.load(file)

    # Extract configuration contents
    save_file_name = config["save_file_name"] 

    # Define log file output
    log_file_path = RESULTS_DIR / f"generation_output_log_{save_file_name}.txt"

    # Redirect all print outputs to file in the src/OutputResults directory
    sys.stdout = DualLogger(log_file_path)

    # Import Few and print information
    import few
    print(rf"Few version: {few.__version__}")
    print(rf"Few module location: {few.__file__}")
    print(rf"Number of worker processes: {NCPUS}")

    # Extract m1 configuration parameter properties
    m1_bounds = tuple(config["m1_bounds"])
    m1_number_points = config["m1_number_points"]
    m1_range_skew_exponent = config["m1_range_skew_exponent"]

    # Extract m2 configuration parameter properties
    m2_bounds = tuple(config["m2_bounds"])
    m2_number_points = config["m2_number_points"]
    m2_range_skew_exponent = config["m2_range_skew_exponent"]

    # Extract spin configuration parameter properties
    a_bounds = tuple(config["a_bounds"])
    a_number_points = config["a_number_points"]
    a_range_skew_exponent = config["a_range_skew_exponent"]

    # Extract e0 configuration parameter properties
    e0_bounds = tuple(config["e0_bounds"])
    e0_number_points = config["e0_number_points"]
    e0_range_skew_exponent = config["e0_range_skew_exponent"]

    # Extract additional settings
    fixed_xI0 = config["fixed_xI0"]
    global_target_T_value = config["global_target_T_value"]

    interpolant_method = config["interpolant_method"]

    # Build output destinations within src/OutputResults/InterpolantResults
    save_file_path = RESULTS_DIR / f"{save_file_name}.h5"

    # =============================================================

    # Create skewed ranges in log10() space for masses.
    try:
        log10_m1_range = m1_bounds[0] + (
            m1_bounds[1] - m1_bounds[0]) * ( np.linspace(0,1,m1_number_points)**(m1_range_skew_exponent) )

        log10_m2_range = m2_bounds[0] + (
            m2_bounds[1] - m2_bounds[0]) * ( np.linspace(0,1,m2_number_points)**(m2_range_skew_exponent) )

    except Exception as err:
        sys.exit(f"The mass format is not recognised with error: {err}.")


    # Create skewed ranges for spin and initial eccentricity.
    try:
        a_range = a_bounds[0] + (
            (a_bounds[1] - a_bounds[0])
            * (np.linspace(0, 1, a_number_points) ** a_range_skew_exponent)
        )
        e0_range = e0_bounds[0] + (
            (e0_bounds[1] - e0_bounds[0])
            * (np.linspace(0, 1, e0_number_points) ** e0_range_skew_exponent)
        )
    except Exception as err:
        sys.exit(f"The spin or eccentricity format is not recognised with error: {err}.")


    # Create interpolant
    total_length = len(log10_m1_range) * len(log10_m2_range) * len(a_range) * len(e0_range)
    print(rf"Total number of 4D grid points across all configurations: {total_length}")

    # Prepare a single 4D numpy array to store values locally before saving
    # Shape ordering: (log10_m1, log10_m2, a, e0)
    p0_grid_4d = np.full((len(log10_m1_range), len(log10_m2_range), len(a_range), len(e0_range)), np.nan)

    # One task per fixed-(m1, m2) slice; each worker fills its own (a, e0) plane
    task_args = [
        (idx1, idx2, 10 ** log10_m1_val, 10 ** log10_m2_val,
         a_range, e0_range, fixed_xI0, global_target_T_value)
        for idx1, log10_m1_val in enumerate(log10_m1_range)
        for idx2, log10_m2_val in enumerate(log10_m2_range)
    ]

    print(f"\n--- Starting 4D Data Grid Generation Loop ({len(task_args)} slices across {NCPUS} worker(s)) ---")

    completed = 0
    total_patched = 0
    if NCPUS > 1:
        ctx = mp.get_context('spawn')
        with ctx.Pool(processes=NCPUS, initializer=init_worker) as pool:
            for idx1, idx2, results_arr, n_patched in pool.imap_unordered(compute_slice, task_args):
                p0_grid_4d[idx1, idx2, :, :] = results_arr
                completed += 1
                total_patched += n_patched
                m1_val = 10 ** log10_m1_range[idx1]
                m2_val = 10 ** log10_m2_range[idx2]
                patch_note = f" | patched {n_patched} NaN slots" if n_patched > 0 else ""
                print(f"[{completed}/{len(task_args)}] Completed slice: m1={m1_val:.2e} ({idx1+1}/{len(log10_m1_range)}) | m2={m2_val:.2f} ({idx2+1}/{len(log10_m2_range)}){patch_note}")
    else:
        init_worker()
        for args in task_args:
            idx1, idx2, results_arr, n_patched = compute_slice(args)
            p0_grid_4d[idx1, idx2, :, :] = results_arr
            completed += 1
            total_patched += n_patched
            m1_val = 10 ** log10_m1_range[idx1]
            m2_val = 10 ** log10_m2_range[idx2]
            patch_note = f" | patched {n_patched} NaN slots" if n_patched > 0 else ""
            print(f"[{completed}/{len(task_args)}] Completed slice: m1={m1_val:.2e} ({idx1+1}/{len(log10_m1_range)}) | m2={m2_val:.2f} ({idx2+1}/{len(log10_m2_range)}){patch_note}")

    grid_time = time.perf_counter()
    print(f"\n[+] Grid generation finished in {grid_time - start_time:.1f} secs ({total_patched} NaN slots patched in total)")

    # Write out the complete 4D structure cleanly into HDF5
    with h5py.File(save_file_path, "w") as hf:
        hf.attrs["description"] = "Unified 4D EMRI p0 interpolant data grid."
        hf.attrs["timestamp"] = datetime.now().isoformat()
        hf.attrs["global_target_T_value"] = global_target_T_value
        hf.attrs["fixed_xI0"] = fixed_xI0
        hf.attrs["interpolant_method"] = interpolant_method
        hf.attrs["a_bounds"] = [a_range.min(), a_range.max()]
        hf.attrs["e0_bounds"] = [e0_range.min(), e0_range.max()]

        hf.create_dataset("log10_m1_range", data=log10_m1_range)
        hf.create_dataset("log10_m2_range", data=log10_m2_range)
        hf.create_dataset("a_range", data=a_range)
        hf.create_dataset("e0_range", data=e0_range)

        hf.create_dataset("m1_array", data=10**(log10_m1_range) )
        hf.create_dataset("m2_array", data=10**(log10_m2_range) )

        hf.create_dataset("p0_grid_4d", data=p0_grid_4d)

    print(f"\n[+] Unified 4D dataset written hierarchically to {save_file_path}")

    end_time = time.perf_counter()
    print(f"[+] All standard prints archived smoothly inside log path: {log_file_path}")
    print(f"[+] Total elapsed time = {end_time - start_time:.1f} secs")
    print(f"[+] Next steps: run verify_interpolant_mp.py to build the verification dataset,")
    print(f"    then plot_interpolant_checks.py to produce the contour visualizations.")
