### === Mismatch at kappa = 0 versus SNR ===
# Mismatch between the waveform using all modes of the full mode set (~11,000) and the waveform
# with the modes selected at power threshold kappa = 0, against the full SNR and coloured by
# spin a. Mismatches at or below MM_floor (machine precision) are drawn at MM_floor in red.
# Requires a waveform data file containing the threshold kappa = 0 (e.g. the v3 runs,
# waveform_sweep_results_taper_random_v3.h5, thresholds [0, 1e-6]).
#
# Data file and taper cycles from Waveforms/config.toml ([waveform_snr_runs] kappa0_data_file /
# kappa0_data_file_name, taper_cycles; -1 = no taper), or from the command line.
#
# Usage (from any directory):
#   python Waveforms/mismatch_kappa0_vs_snr.py [--data-file path/to/file.h5] [--taper 2]

from pathlib import Path
import argparse
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import save_figure
from src.AnalysisCode.plotting_functions import PRD_COL_W, apply_plot_style
from Waveforms.config import FIGURES_ROOT, KAPPA0_DATA_FILE, OVERWRITE, TAPER_CYCLES
from Waveforms.waveform_data_analysis import (
    find_taper_index,
    find_threshold_index,
    has_threshold,
    report_extremes,
    resolve_data_file,
)


### === Settings ===
FIG_DIR = FIGURES_ROOT / "MismatchKappa0"
SHOW_PLOTS = True  # plt.show() at the end (the figure is saved regardless)

# Mismatch at kappa = 0: values at or below this floor are machine precision
MM_floor = 1e-17


### === Plot ===
# Scattered here is the mismatch of waveforms using all modes from the full dataset
# (~11,000) against the waveform selected at threshold kappa = 0. We see negligible
# disagreement.
def plot_mismatch_kappa0_vs_snr(
    file_location,
    taper_idx=1,
    mm_floor=1e-17,
    figsize=(PRD_COL_W, 0.75 * PRD_COL_W),
):
    """Mismatch at kappa = 0 vs full SNR, coloured by spin a. Mismatches at or below
    mm_floor (machine precision) are drawn at mm_floor in red."""
    kappa0_idx = find_threshold_index(file_location, 0.0)
    with h5py.File(file_location, "r") as f:
        parameters = np.array(f["parameters"])
        taper_cycles = np.array(f["taper_cycles"])
        mismatch_by_taper = np.array(f["mismatch_by_taper"])
        snr_full_by_taper = np.array(f["snr_full_by_taper"])

    spins = parameters[:, 0]
    snrs = snr_full_by_taper[:, taper_idx]
    mismatches = mismatch_by_taper[:, taper_idx, kappa0_idx]

    machine_precision_values = mismatches <= mm_floor
    vmin, vmax = spins.min(), spins.max()
    n_floor, n_above = np.sum(machine_precision_values), len(machine_precision_values) - np.sum(machine_precision_values)

    print(f"\n=== Mismatch at kappa = 0 vs SNR | taper idx {taper_idx} "
          f"({taper_cycles[taper_idx]:g} cycles) ===")
    print(f"  Samples with mismatch <= {mm_floor:g} (machine precision): {n_floor}")
    print(f"  Samples with mismatch >  {mm_floor:g}: {n_above}")
    above = ~machine_precision_values & np.isfinite(mismatches)
    if np.any(above):
        report_extremes("mismatch (> floor)", mismatches[above], parameters[above],
                        sample_idx=np.where(above)[0])

    floor_exp = int(np.round(np.log10(mm_floor)))

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)

    ax.scatter(
        snrs[machine_precision_values],
        np.full(n_floor, mm_floor),
        c="tab:red", s=3, edgecolors="none", rasterized=True, zorder=3,
        label=rf"$\mathcal{{M}} \leq 10^{{{floor_exp}}}$ ({n_floor})")

    sc = ax.scatter(
        snrs[~machine_precision_values],
        mismatches[~machine_precision_values],
        c=spins[~machine_precision_values],
        cmap="viridis",
        vmin=vmin, vmax=vmax, s=3, edgecolors="none", rasterized=True, zorder=2,
        label=rf"$\mathcal{{M}} > 10^{{{floor_exp}}} ({n_above})$")

    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.06, aspect=25)
    cbar.set_label(r"$a$")
    cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    cbar.ax.tick_params(which="both", direction="in", width=plt.rcParams["ytick.major.width"])
    cbar.ax.minorticks_on()
    sc.set_alpha(0.85)

    ax.set_xscale("log", base=10)
    ax.set_yscale("log", base=10)
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"$\mathcal{M}$")
    ax.tick_params(which="both", top=True, right=True)
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle=":", lw=0.4, alpha=0.5)

    leg = ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="none",
                    handlelength=1.0, borderaxespad=0.3, markerscale=2.5)
    leg.legend_handles[1].set_color(plt.cm.viridis(0.6))

    return fig, ax


### === Main ===
def main(argv=None):
    parser = argparse.ArgumentParser(description="Mismatch at kappa = 0 versus SNR.")
    parser.add_argument("--data-file", type=Path, default=None,
                        help="Waveform runs with kappa = 0 (overrides config.toml).")
    parser.add_argument("--taper", type=float, default=TAPER_CYCLES,
                        help="Taper cycles (value in the file's taper_cycles; -1 = no taper). "
                             "Default: taper_cycles in config.toml.")
    args = parser.parse_args(argv)

    # kappa = 0 waveform runs: --data-file, else [waveform_snr_runs] kappa0_data_file(_name)
    snr_run_location = resolve_data_file(args.data_file if args.data_file is not None else KAPPA0_DATA_FILE)
    if not has_threshold(snr_run_location, 0.0):
        with h5py.File(snr_run_location, "r") as f:
            thresholds = np.array(f["thresholds"])
        raise ValueError(f"Threshold kappa = 0 not in {snr_run_location} (thresholds: {thresholds}); "
                         "use a data file with kappa = 0 results (e.g. the v3 runs).")
    taper_idx = find_taper_index(snr_run_location, args.taper)

    apply_plot_style("prd")
    fig, ax = plot_mismatch_kappa0_vs_snr(snr_run_location, taper_idx=taper_idx, mm_floor=MM_floor)
    save_figure(fig, FIG_DIR / f"mismatch_th0_vs_snr_taper{args.taper:g}.pdf", overwrite=OVERWRITE)

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
