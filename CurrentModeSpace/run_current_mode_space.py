### === Current mode space: generate data and make the figures ===
# Analyses which modes of the current FEW (KerrEccEq) mode space are selected over the
# parameter space, and whether they are contained in the old (reduced) mode space.
#
# Steps:
#   1. Generate (only if not already saved) the a / e0 parameter-sweep data and the random
#      (a, e0, dp0, theta) sample data. FEW is only set up if some data has to be generated.
#   2. Mode Number over Parameter Variation -> mode_space_sweeps_isolated.pdf
#   3. (optional) Diagnostics of the random samples.
#   4. Parameter Space Sweep -> modal_space_clean.pdf
#
# Data-file locations and FEW settings are set in CurrentModeSpace/config.toml.
#
# Usage (from any directory):
#   python CurrentModeSpace/run_current_mode_space.py

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import few

from src.AnalysisCode.global_utility_functions import config_path, load_config, save_figure
from src.AnalysisCode.plotting_functions import apply_plot_style
from CurrentModeSpace.current_mode_space_data_gen import (
    load_few_modules,
    generate_parameter_sweeps,
    generate_random_samples,
)
from CurrentModeSpace.current_mode_space_analysis import (
    load_sweep_runs,
    build_sweep_maps,
    load_sample_params,
    print_sample_diagnostics,
    passes_containment_filter,
    analyse_samples,
    interpolate_containment,
    build_threshold_maps,
)
from CurrentModeSpace.current_mode_space_plots import (
    plot_mode_space_sweeps,
    plot_sample_diagnostics,
    plot_modal_space_clean,
)


### === Settings ===
# --- Saved data files (generated below if missing) and FEW settings: config.toml ---
CONFIG = load_config(Path(__file__).with_name("config.toml"))
DATA_DIR = "Data/current-mode-space-results"  # Default location of the saved data files
SWEEP_FILE = config_path(CONFIG["data"].get("sweep_file"),
                         default=f"{DATA_DIR}/parameter_sweeps.h5")                     # Mode-space sweeps over a and e0
SAMPLES_FILE = config_path(CONFIG["data"].get("samples_file"),
                           default=f"{DATA_DIR}/CurrentSpaceModalInclusionSamples.h5")  # Random (a, e0, dp0, theta) samples
FIG_DIR = config_path(CONFIG["output"].get("figures_dir"), default="Data/Figures/CurrentModeSpace")
OVERWRITE = bool(CONFIG["output"].get("overwrite", False))  # replace existing figures
AMPLITUDE_FILE = CONFIG["few"].get("amplitude_file") or None  # None -> FEW default
FEW_LOG_LEVEL = CONFIG["few"].get("log_level", "info")

RUN_DIAGNOSTICS = False  # Print/plot diagnostics of the random samples
SHOW_PLOTS = True        # plt.show() at the end (figures are saved regardless)

# --- a / e0 sweep data ---
# Baseline parameters (each sweep varies one of a, e0 about these)
SWEEP_BASE = dict(
    base_a=0.65, base_e0=0.25, base_dp0=4.0,
    base_m1=1e6, base_m2=10.0,
    base_theta=0.95 * np.pi / 2.0,
    xI0=1.0, phi=np.pi / 2.0, max_T=10.0,
)
SWEEPS = {
    "a_sweep":  [0.0, 0.2, 0.35, 0.55, 0.75, 0.85, 0.95, 0.998],
    "e0_sweep": [0.0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8],
}
TH_SELECTION = 1e-5  # Relative power threshold passed to selected_modes()

# --- Random (a, e0, dp0, theta) sample data ---
# NOTE: some samples in the saved file were hand-placed with specific values that were not
# recorded. A high number of samples over the ranges below should return the same result.
SAMPLE_SETTINGS = dict(
    m1=1e6, m2=10.0, xI0=1.0, phi=np.pi / 2.0, max_T=25.0,
    a_range=np.linspace(0.0, 0.998, 50),
    e_range=np.linspace(0.0, 0.81, 50),
    dp_range=np.linspace(1.25, 1.75, 50),
    theta_range=np.linspace(1.2, 1.8, 50),
    num_samples=5_000,  # saved file has ~1250 samples with some hand-placed.
)

# Thresholds for the mode-occurrence maps (a), (b)
THRESHOLDS = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
# Thresholds tested for the containment contour (c), ascending -> index 0 is the smallest
THRESHOLD_LIST_ASC = np.sort(np.array([1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5, 5e-6, 1e-6]))

# Containment: runs near (dp0, theta) = (1.5, pi/2) with e0 <= 0.8 must have all
# selected modes within l < L_MAX, |m| < M_MAX, |n| < N_MAX
DP0_TARGET, THETA_TARGET = 1.5, np.pi / 2.0
CONTAINMENT_FILTER = dict(
    e0_max=0.801,
    dp0_target=DP0_TARGET, dp0_tol=0.15 * DP0_TARGET,
    theta_target=THETA_TARGET, theta_tol=0.15 * THETA_TARGET,
)
L_MAX, M_MAX, N_MAX = 10, 10, 55


def main():
    print(f"Few version: {few.__version__}")
    print(f"Few module location: {few.__file__}")
    SWEEP_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    ### --- 1. Data generation (only for missing files) ---
    # FEW modules are only needed if some data has to be (re)generated
    if not (SWEEP_FILE.exists() and SAMPLES_FILE.exists()):
        traj, mode_selector, all_modes = load_few_modules(
            log_level=FEW_LOG_LEVEL, amplitude_file=AMPLITUDE_FILE
        )
    else:
        print("Saved data found for all plots; FEW modules not loaded.")

    # Generate the a / e0 sweep data (only if not already saved; ~40 s)
    if not SWEEP_FILE.exists():
        generate_parameter_sweeps(SWEEP_FILE, traj, mode_selector, all_modes, SWEEPS, **SWEEP_BASE)
    else:
        print(f"Using saved data: {SWEEP_FILE}")

    # Generate random (a, e0, dp0, theta) samples (only if not already saved)
    if not SAMPLES_FILE.exists():
        generate_random_samples(SAMPLES_FILE, traj, mode_selector, all_modes, **SAMPLE_SETTINGS)
    else:
        print(f"Using saved data: {SAMPLES_FILE}")

    ### --- 2. Mode Number over Parameter Variation ---
    full_modes, section1_runs, section2_runs = load_sweep_runs(SWEEP_FILE)
    sweep_maps = build_sweep_maps(full_modes, section1_runs, section2_runs, th_selection=TH_SELECTION)
    fig = plot_mode_space_sweeps(sweep_maps)
    save_figure(fig, FIG_DIR / "mode_space_sweeps_isolated.pdf", overwrite=OVERWRITE)   # dpi/bbox/pad come from rcParams

    ### --- 3. Parameter Space Sweep - Diagnostics: parameters used over the sweep (run order) ---
    if RUN_DIAGNOSTICS:
        attrs, P = load_sample_params(SAMPLES_FILE)
        print(attrs)
        print_sample_diagnostics(P)
        containment_mask = passes_containment_filter(P[:, 1], P[:, 2], P[:, 3], **CONTAINMENT_FILTER)
        plot_sample_diagnostics(P, containment_mask)

    ### --- 4. Parameter Space Sweep - Analysis ---
    full_modes, modes_by_thresh, pairs, z_vals = analyse_samples(
        SAMPLES_FILE, THRESHOLDS, THRESHOLD_LIST_ASC, CONTAINMENT_FILTER, L_MAX, M_MAX, N_MAX
    )
    A, E0, Z_interp = interpolate_containment(pairs, z_vals)
    threshold_maps = build_threshold_maps(full_modes, modes_by_thresh, THRESHOLDS)
    fig = plot_modal_space_clean(threshold_maps, A, E0, Z_interp, z_vals, THRESHOLD_LIST_ASC)
    save_figure(fig, FIG_DIR / "modal_space_clean.pdf", dpi=300, bbox_inches="tight", overwrite=OVERWRITE)

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
