### === p0 interpolant: contour plots ===
# Loads the saved interpolant (and the verification summary, if present) and plots p0 over
# (a, e0) for a grid of (m1, m2) values.
#
# Configuration: src/ConfigFiles/configuration_interpolant.toml
# Output: src/OutputResults/InterpolantResults/interpolated_values_plot.png (+ log)
#
# Usage:
#   python src/Interpolant/plot_interpolant_checks.py

from pathlib import Path
import tomllib
import sys
sys.dont_write_bytecode = True # Does not generate __pycache__ file
import time
import h5py
import matplotlib.pyplot as plt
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

# =============================================================

if __name__ == "__main__":
    start_time = time.perf_counter()

    # Load configuration safely
    with open(config_path, "rb") as file:
        config = tomllib.load(file)

    save_file_name = config["save_file_name"]

    # Define log file output
    log_file_path = RESULTS_DIR / f"plotting_output_log_{save_file_name}.txt"

    # Redirect all print outputs to file in the src/OutputResults directory
    sys.stdout = DualLogger(log_file_path)

    interpolant_method = config["interpolant_method"]
    contour_grids_shape = config["contour_grids_shape"]

    interpolant_file_path = RESULTS_DIR / f"{save_file_name}.h5"
    verification_file_path = RESULTS_DIR / f"{save_file_name}_verification.h5"
    save_image_path = RESULTS_DIR / f"interpolated_values_plot_{save_file_name}.png"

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
        # Fall back to config value for attrs absent from older interpolant files
        interpolant_method = hf.attrs.get("interpolant_method", interpolant_method)

    print(f"[+] Loaded interpolant data grid from {interpolant_file_path}")

    # --- Summarize verification dataset when available ---
    if verification_file_path.exists():
        with h5py.File(verification_file_path, "r") as hf:
            n_points = hf.attrs["number_of_testing_points"]
            n_failed = hf.attrs["number_of_failed_points"]
            abs_err = hf["abs_err"][:]
            rel_err = hf["rel_err"][:]
            dt_yr = hf["dt_yr"][:]
        print(f"[+] Verification dataset found ({n_points} samples, {n_failed} failed):")
        print(f"    Mean Absolute Error : {np.nanmean(abs_err):.2e}  |  Mean Relative Error : {np.nanmean(rel_err):.2e}")
        print(f"    Max Absolute Error  : {np.nanmax(abs_err):.2e}  |  Max Relative Error  : {np.nanmax(rel_err):.2e}")
        print(f"    Mean Time Diff (yr) : {np.nanmean(dt_yr):.2e}  |  Max Time Diff (yr)  : {np.nanmax(dt_yr):.2e}")
    else:
        print(f"[!] No verification dataset at {verification_file_path} (run verify_interpolant_mp.py to create one).")

    # Reconstruct a single unified 4D interpolator over Log/Linear mixed space
    unified_interpolator = RegularGridInterpolator(
        (log10_m1_range, log10_m2_range, a_range, e0_range),
        p0_grid_4d,
        method=interpolant_method,
        bounds_error=False,
        fill_value=None
    )

    # --- Generate Subplot Matrix of Contours (Rows = m1, Cols = m2) ---
    print("\n--- Constructing Plot Subplot Grid Matrix ---")

    # Extract subplot dimensions from config
    nrows, ncols = contour_grids_shape

    # Choose a clean linspace of log10 mass evaluation points based on data bounds
    plot_log10_m1_vals = np.linspace(log10_m1_range.min(), log10_m1_range.max(), nrows)
    plot_log10_m2_vals = np.linspace(log10_m2_range.min(), log10_m2_range.max(), ncols)

    # Set up dense grid for the physical coordinates (a, e0)
    a_dense = np.linspace(a_range.min(), a_range.max(), 100)
    e0_dense = np.linspace(e0_range.min(), e0_range.max(), 100)
    A, E = np.meshgrid(a_dense, e0_dense, indexing="ij")

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False, sharex=True, sharey=True)

    for idx1 in range(nrows):
        for idx2 in range(ncols):
            ax = axes[idx1, idx2]

            fixed_log10_m1 = plot_log10_m1_vals[idx1]
            fixed_log10_m2 = plot_log10_m2_vals[idx2]

            pts_grid_4d = np.column_stack((
                np.full(A.size, fixed_log10_m1),
                np.full(A.size, fixed_log10_m2),
                A.ravel(),
                E.ravel()
            ))

            P = unified_interpolator(pts_grid_4d).reshape(A.shape)

            contour = ax.contourf(A, E, P, levels=20, cmap="viridis")
            fig.colorbar(contour, ax=ax, label="$p_0$")

            if idx1 == 0:
                ax.set_title(f"$m_2 = {10**fixed_log10_m2:.2f}$", fontsize=11, fontweight='bold')

            if idx2 == 0:
                ax.set_ylabel(f"$m_1 = {10**fixed_log10_m1:.1e}$\n\n$e_{0}$", fontsize=11, fontweight='bold')
            else:
                ax.set_ylabel("$e_{0}$")

            # Set x-axis labels on the bottom row
            if idx1 == nrows - 1:
                ax.set_xlabel("$a$")

    plt.suptitle(f"EMRI 4D Interpolation Maps ($T = {global_target_T_value}$ yr)", fontsize=14, y=0.99, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_image_path, dpi=300, bbox_inches='tight')
    plt.close()

    end_time = time.perf_counter()
    print(f"[+] Multi-panel contour visualization layout saved to {save_image_path}")
    print(f"[+] All standard prints archived smoothly inside log path: {log_file_path}")
    print(f"[+] Total elapsed time = {end_time - start_time:.1f} secs")
