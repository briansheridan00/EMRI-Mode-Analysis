### === Waveform data analysis ===
# Analysis of a waveform sweep results file (random parameter samples, several taper cycle
# counts and power thresholds kappa), comparing waveforms built from the old mode set
# (l <= 10, |n| <= 55: "10,55") with the full (extended) mode set:
#
#   1. Parameter summary of the samples, taper cycles and thresholds.
#   2. Contour of 1 - SNR_10,55 / SNR_full over (a, e0), on a shared colour scale per taper.
#   3. Samples within a window of SNR_new / SNR_old, and samples moving across an SNR
#      detection threshold between the old and new mode sets.
#   4. Full SNR versus primary mass m1 (coloured by p0).
#   5. Mismatch versus power threshold kappa (per sample, with the median).
#   6. Mismatch of the old (10,55) mode set versus p0, coloured by e0.
#   7. (Mismatch at kappa = 0 versus SNR: in its own script, Waveforms/mismatch_kappa0_vs_snr.py.)
#   8. Fraction of retained modes at kappa = 0 versus SNR.
#   9. Effective SNR versus waveform SNR, with a residual panel (eff - wf) / wf, for the full
#      mode set (snr_eff_full vs snr_full_by_taper) and the l <= 10, |n| <= 55 box (snr_eff_10_55
#      vs snr_10_55_by_taper). The effective SNR (mode-power proxy) is read from the effective
#      SNR file (or the main file) for the same parameter samples, so the comparison is
#      one-to-one (the parameter points are checked to match). Each comparison runs only if
#      its dataset exists.
#
# Data files (Waveforms/config.toml [waveform_snr_runs], all in Data/waveform_data/):
#   * main waveform runs (data_file_name, thresholds 1e-5 ... 1e-1): sections 1-6 and 9,
#   * kappa = 0 waveform runs (kappa0_data_file_name): section 8,
#   * effective SNRs (effective_snr_file_name): section 9.
# Sections 1-6 use the non-zero thresholds only.
# Taper cycles are chosen by value (taper_cycles dataset); -1 means no taper is used.
#
# Everything printed is also written to a text file of results.
# Expected datasets in the waveform files: parameters [a, e0, p0, theta, m1, m2],
# taper_cycles, thresholds, full_modes, num_modes_kept, snr_full_by_taper, snr_10_55_by_taper,
# mismatch_by_taper and l10_n55_mismatch_by_taper; in the effective SNR file: parameters,
# snr_eff_full / snr_eff_10_55. Waveform files are written by
# Waveforms/waveform_sweep_over_parameters.py.
#
# Usage (from any directory):
#   python Waveforms/waveform_data_analysis.py [--data-file path/to/main_waveform_runs.h5]
# Without --data-file, the main waveform file from config.toml is used.

from pathlib import Path
import argparse
import contextlib
import sys

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy.interpolate import griddata
from scipy.stats import binned_statistic_2d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import can_write, config_path, load_config, save_figure
from src.AnalysisCode.plotting_functions import PRD_COL_W, apply_plot_style
from Waveforms.config import (
    EFFECTIVE_SNR_DATASETS,
    EFFECTIVE_SNR_FILE,
    KAPPA0_DATA_FILE,
    WAVEFORM_DATA_FILE,
    WAVEFORM_DATA_FILE_NAME,
    WAVEFORM_SNR_DATASETS,
)


### === Settings ===
# Data locations and taper choices are read from Waveforms/config.toml
CONFIG = load_config(Path(__file__).with_name("config.toml"))

# Default data locations (Data/ folder in the project root), used when config.toml entries are empty
DEFAULT_FAILED_MASK_FILE = "Data/p0_solver/failed_mask_results.npy"

# Waveform sweep results file (HDF5), written by waveform_sweep_over_parameters.py:
# --data-file, else config data_file, else Data/waveform_data/<data_file_name>
# (WAVEFORM_DATA_FILE and WAVEFORM_DATA_FILE_NAME from Waveforms/config.py).

OUTPUT_DIR = config_path(CONFIG["output"].get("root_dir"), default="Data/waveform_results") / "WaveformDataAnalysis"
FIG_DIR = config_path(CONFIG["output"].get("figures_dir"), default="Data/Figures/Waveforms") / "WaveformDataAnalysis"
RESULTS_FILE = OUTPUT_DIR / "waveform_analysis_results.txt"
OVERWRITE = bool(CONFIG["output"].get("overwrite", False))  # replace existing figures / results file
SHOW_PLOTS = True  # plt.show() at the end (figures are saved regardless)

# --- Taper cycles (by value, from the file's taper_cycles; -1 = no taper) ---
TAPER_CYCLES = float(CONFIG["waveform_snr_runs"].get("taper_cycles", 2))  # SNR selections, retained modes
PLOT_TAPER_CYCLES = tuple(CONFIG["waveform_snr_runs"].get("plot_taper_cycles", [2]))  # one figure per taper cycle, e.g. (-1, 2)

# p0 solver failure region over (a, e0) for hatching (p0_solver.py). Missing file -> no hatching.
failed_mask_file = config_path(CONFIG["p0_solver"].get("failed_mask_file"),
                               default=DEFAULT_FAILED_MASK_FILE)

# SNR ratio contour
CONTOUR_KWARGS = dict(binning=True, param_bin_sizes={"a": 0.1, "e0": 0.05})
CONTOUR_LEVELS = 20

# SNR selections
SNR_RATIO_LOWER = 1.25  # lower bound on SNR_new / SNR_old
SNR_RATIO_UPPER = 2.0  # upper bound on SNR_new / SNR_old
SNR_DETECTION = 10  # 5.0  # assumed detection threshold

# Minimum full SNR of the samples in the mismatch plots (None -> no cut)
snr_min_mismatch_vs_threshold = None  # e.g. 0.0
snr_min_l10_n55 = None  # e.g. 0.1

# Fraction of retained modes at kappa = 0: offset added to num_modes_kept
# (samples with num_modes_kept = -1 then give a fraction of 0)
RETAINED_MODES_OFFSET = 1

# Effective SNR vs waveform SNR (section 9), per mode set ("full": all modes, "10_55":
# l <= 10, |n| <= 55); a mode set whose effective SNR dataset is missing is skipped.
# Dataset names from Waveforms/config.py (EFFECTIVE_SNR_DATASETS, WAVEFORM_SNR_DATASETS).
SNR_COMPARISON_MODE_SETS = ("full", "10_55")
SNR_COMPARISON_COLOR_PARAM = CONFIG["waveform_snr_runs"].get("snr_comparison_color_param", "a")
REL_DIFF_TOL = 0.10  # samples with |eff - wf| / wf above this are listed
PLOT_10_PERCENT_DISTINCTION = False  # True: distinguish > REL_DIFF_TOL with triangles + legend; False: uniform dots only


### === Helpers: printing and labels ===
# Axis labels for the parameter columns [a, e0, p0, theta, m1, m2]
PARAM_NAMES = ["a", "e0", "p0", "theta", "m1", "m2"]
PARAM_LABELS = {
    "a": r"$a$",
    "e0": r"$e_0$",
    "p0": r"$p_0$",
    "theta": r"$\theta$",
    "m1": r"$m_1\,[M_\odot]$",
    "m2": r"$m_2\,[M_\odot]$",
}


class _Tee:
    """Write to several streams at once (console + results text file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def _format_params(p):
    """One-line 'name=value' summary of a parameter row [a, e0, p0, theta, m1, m2]."""
    return ", ".join(f"{n}={v:.4g}" for n, v in zip(PARAM_NAMES, p))


def _print_header(title, file_location, taper_idx):
    with h5py.File(file_location, "r") as f:
        cycles = np.array(f["taper_cycles"])[taper_idx]
    print(f"\n=== {title} | taper idx {taper_idx} ({cycles:g} cycles) ===")


def report_extremes(name, values, params, sample_idx=None, fmt=".4e", indent="  "):
    """Print the min and max of `values` (ignoring non-finite entries) together with
    the sample index and full parameter row at which each occurs."""
    values = np.asarray(values)
    if sample_idx is None:
        sample_idx = np.arange(len(values))
    finite = np.where(np.isfinite(values))[0]
    if len(finite) == 0:
        print(f"{indent}{name}: no finite values")
        return
    for label, pick in (("min", np.argmin), ("max", np.argmax)):
        i = finite[pick(values[finite])]
        print(f"{indent}{name} {label} = {values[i]:{fmt}}  "
              f"[sample {sample_idx[i]}: {_format_params(params[i])}]")


def _sci_label(value, sig=2):
    """Format a positive value as m x 10^k (or 10^k when m = 1) in mathtext."""
    if not np.isfinite(value) or value <= 0:
        return ""
    exponent = int(np.floor(np.log10(value) + 1e-9))
    mantissa_str = f"{value / 10.0**exponent:.{sig}g}"
    if mantissa_str == "10":
        exponent += 1
        mantissa_str = "1"
    if mantissa_str == "1":
        return rf"$10^{{{exponent}}}$"
    return rf"${mantissa_str}\times10^{{{exponent}}}$"


def _log_colorbar_ticks(zmin, zmax, max_ticks=6):
    """Major/minor tick positions (in log10 space) for a colorbar of log10 values.

    Majors sit on whole decades when the range spans at least two of them,
    otherwise on 1, 2, 5 x 10^k. Minors sit on 2..9 x 10^k.
    """
    k_lo, k_hi = int(np.floor(zmin)), int(np.ceil(zmax))
    decades = np.arange(k_lo, k_hi + 1)
    in_range = lambda t: (t >= zmin - 1e-9) & (t <= zmax + 1e-9)

    major = decades[in_range(decades)].astype(float)
    if len(major) >= 2:
        step = int(np.ceil(len(major) / max_ticks))
        major = major[::step]
    else:
        cand = np.log10(np.outer([1, 2, 5], 10.0**decades).ravel())
        major = np.sort(cand[in_range(cand)])

    minor = np.log10(np.outer(np.arange(2, 10), 10.0**decades).ravel())
    minor = np.sort(minor[in_range(minor)])
    return major, minor


def has_threshold(file_location, kappa=0.0):
    """Whether the power threshold kappa is in the file's thresholds."""
    with h5py.File(file_location, "r") as f:
        thresholds = np.array(f["thresholds"])
    return bool(np.any(np.isclose(thresholds, kappa, rtol=0.0, atol=1e-30)))


def find_threshold_index(file_location, kappa=0.0):
    """Index of the power threshold kappa in the file's thresholds (raises if missing)."""
    with h5py.File(file_location, "r") as f:
        thresholds = np.array(f["thresholds"])
    match = np.where(np.isclose(thresholds, kappa, rtol=0.0, atol=1e-30))[0]
    if len(match) == 0:
        raise ValueError(f"Threshold kappa = {kappa:g} not found in {file_location} "
                         f"(thresholds: {thresholds}).")
    return int(match[0])


def find_taper_index(file_location, cycles=2):
    """Index of the taper cycle count `cycles` in the file's taper_cycles (-1 = no taper).
    Raises if the file does not contain it."""
    with h5py.File(file_location, "r") as f:
        taper_cycles = np.array(f["taper_cycles"])
    match = np.where(np.isclose(taper_cycles, cycles))[0]
    if len(match) == 0:
        raise ValueError(f"Taper cycles = {cycles:g} not found in {file_location} "
                         f"(taper_cycles: {taper_cycles}; -1 = no taper).")
    return int(match[0])


### === 1. Parameter summary ===
def print_parameter_summary(file_location):
    """Unique parameter values, their ranges, the taper cycles and the thresholds."""
    with h5py.File(file_location, "r") as f:
        parameters = np.array(f["parameters"])
        taper_cycles = np.array(f["taper_cycles"])
        thresholds = np.array(f["thresholds"])

    print(f"{'=' * 25}" + " Unique Parameter Values " + f"{'=' * 25}")
    for i in range(parameters.shape[1]):
        print(f"{np.sort(np.unique(parameters[:, i]))}")
    print("")
    print(f"There are {np.shape(parameters)} parameters")
    for i, name in enumerate(PARAM_NAMES):
        vals = parameters[:, i]
        print(f"Parameter {name} has min: {np.min(vals)}, max: {np.max(vals)}")
    print("")
    print(f"Unique taper cycles: {taper_cycles}")
    print("")
    print(f"thresholds: {thresholds}")
    return taper_cycles, thresholds


### === 2. Contour plot of SNR ratio ===
def compute_snr_ratio_log_diff(file_location, taper_idx):
    """Return a, e0 and z = log10(1 - SNR_10,55 / SNR_full) for one taper index."""
    with h5py.File(file_location, "r") as f:
        params = f["parameters"][()]  # [a, e0, p0, theta, m1, m2]
        snr_10_55 = f["snr_10_55_by_taper"][:, taper_idx]
        snr_full = f["snr_full_by_taper"][:, taper_idx]

    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.log10(1.0 - snr_10_55 / snr_full)
    return params[:, 0], params[:, 1], z


def compute_snr_ratio_grid(
    file_location,
    taper_idx,
    binning=False,
    param_bin_sizes=None,
    bounds_a=(-1.0, 1.0),
    bounds_e0=(0.0, 0.8),
    grid_resolution=200,
):
    """Interpolate z = log10(1 - SNR_10,55 / SNR_full) onto a uniform (a, e0) grid
    covering the full bounds. Returns A, E0, Z and the (binned) sample points.
    """
    if param_bin_sizes is None:
        param_bin_sizes = {"a": 0.1, "e0": 0.05}

    # 1. Load data and compute log10(1 - ratio)
    a, e0, z = compute_snr_ratio_log_diff(file_location, taper_idx)

    # 2. Filter valid finite values (1 - ratio <= 0 gives non-finite logs)
    valid_mask = np.isfinite(a) & np.isfinite(e0) & np.isfinite(z)
    a_valid = a[valid_mask]
    e0_valid = e0[valid_mask]
    z_valid = z[valid_mask]

    # 3. Optional 2D binning (maximum value per cell)
    if binning:
        da = param_bin_sizes.get("a", 0.1)
        de0 = param_bin_sizes.get("e0", 0.05)

        a_bins = np.arange(a_valid.min(), a_valid.max() + da, da)
        e0_bins = np.arange(e0_valid.min(), e0_valid.max() + de0, de0)

        stat, x_edges, y_edges, _ = binned_statistic_2d(
            a_valid, e0_valid, z_valid, statistic="max", bins=[a_bins, e0_bins],
        )

        a_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        e0_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        A_grid_bin, E0_grid_bin = np.meshgrid(a_centers, e0_centers, indexing="ij")

        bin_mask = np.isfinite(stat)
        a_valid = A_grid_bin[bin_mask]
        e0_valid = E0_grid_bin[bin_mask]
        z_valid = stat[bin_mask]

    # 4. Interpolate onto a uniform grid extending to the full bounds
    grid_a = np.linspace(bounds_a[0], bounds_a[1], grid_resolution)
    grid_e0 = np.linspace(bounds_e0[0], bounds_e0[1], grid_resolution)
    A_full, E0_full = np.meshgrid(grid_a, grid_e0)

    # Linear interpolation inside the convex hull ...
    Z_full = griddata((a_valid, e0_valid), z_valid, (A_full, E0_full), method="linear")
    # ... and nearest-neighbour extrapolation outside it to reach the boundaries
    Z_nearest = griddata((a_valid, e0_valid), z_valid, (A_full, E0_full), method="nearest")
    nan_mask = np.isnan(Z_full)
    Z_full[nan_mask] = Z_nearest[nan_mask]

    return A_full, E0_full, Z_full, (a_valid, e0_valid)


def compute_shared_zlim(file_location, taper_idxs, **contour_kwargs):
    """Common colour scale across several tapers so the figures can be compared directly.
    Taken from the gridded surfaces actually drawn, snapped outwards to half decades."""
    Z_grids = [compute_snr_ratio_grid(file_location, i, **contour_kwargs)[2] for i in taper_idxs]
    shared_zlim = (
        np.floor(2 * min(np.nanmin(Z) for Z in Z_grids)) / 2,
        np.ceil(2 * max(np.nanmax(Z) for Z in Z_grids)) / 2 + 0.0,  # + 0.0 avoids "-0"
    )
    print(f"Shared colour range: 1 - ratio in [{10**shared_zlim[0]:.1e}, {10**shared_zlim[1]:.1e}]")
    return shared_zlim


def _report_snr_ratio_extremes(file_location, taper_idx, A_full, E0_full, Z_full,
                               e0_bin_edges=np.round(np.arange(0.0, 0.8 + 1e-9, 0.1), 10)):
    """Print extremes of 1 - SNR_10,55/SNR_full for the raw samples and the drawn grid."""
    _print_header("1 - SNR_10,55/SNR_full over (a, e0)", file_location, taper_idx)
    with h5py.File(file_location, "r") as f:
        params = f["parameters"][()]
        diff = 1.0 - f["snr_10_55_by_taper"][:, taper_idx] / f["snr_full_by_taper"][:, taper_idx]

    n_nonpos = int(np.sum(diff <= 0))
    print(f"  Raw samples ({np.sum(np.isfinite(diff))} finite; {n_nonpos} with 1 - ratio <= 0, "
          f"not shown on the log scale):")
    report_extremes("1 - ratio", diff, params, indent="    ")
    pos = diff > 0
    report_extremes("1 - ratio (> 0 only)", diff[pos], params[pos],
                    sample_idx=np.where(pos)[0], indent="    ")

    print("  Plotted surface (binned max, interpolated):")
    for label, pick in (("min", np.nanargmin), ("max", np.nanargmax)):
        j = np.unravel_index(pick(Z_full), Z_full.shape)
        print(f"    1 - ratio {label} = {10.0**Z_full[j]:.4e}  "
              f"[a={A_full[j]:.4g}, e0={E0_full[j]:.4g}]")

    # Maximum of 1 - ratio within each e0 bin (last bin includes its upper edge)
    e0 = params[:, 1]
    print("  Maximum of 1 - ratio per e0 bin:")
    n_bins = len(e0_bin_edges) - 1
    for k in range(n_bins):
        lo, hi = e0_bin_edges[k], e0_bin_edges[k + 1]
        upper = (e0 <= hi) if k == n_bins - 1 else (e0 < hi)
        in_bin = (e0 >= lo) & upper & np.isfinite(diff)
        bracket = "]" if k == n_bins - 1 else ")"
        tag = f"e0 in [{lo:.1f}, {hi:.1f}{bracket}"

        # Raw samples: max with full parameter row
        if not np.any(in_bin):
            print(f"    {tag}: no finite samples")
        else:
            idx = np.where(in_bin)[0]
            i = idx[np.argmax(diff[idx])]
            print(f"    {tag} ({len(idx)} samples): raw max = {diff[i]:.4e}  "
                  f"[sample {i}: {_format_params(params[i])}]")

        # Plotted surface: max within the same e0 band
        grid_upper = (E0_full <= hi) if k == n_bins - 1 else (E0_full < hi)
        grid_in = (E0_full >= lo) & grid_upper & np.isfinite(Z_full)
        if np.any(grid_in):
            Zb = np.where(grid_in, Z_full, -np.inf)
            j = np.unravel_index(np.argmax(Zb), Z_full.shape)
            print(f"    {' ' * len(tag)}  surface max = {10.0**Z_full[j]:.4e}  "
                  f"[a={A_full[j]:.4g}, e0={E0_full[j]:.4g}]")


def plot_snr_ratio_contour_a_e0(
    file_location,
    taper_idx=1,
    figsize=(PRD_COL_W, 0.75 * PRD_COL_W),
    cmap="viridis",
    levels=15,
    zlim=None,
    show_data_points=False,
    binning=False,
    param_bin_sizes=None,
    failed_mask_file=None,
    hatch_style="////",
    hatch_color="darkred",
    hatch_linewidth=0.5,
    bounds_a=(-1.0, 1.0),  # Full target bounds for 'a'
    bounds_e0=(0.0, 0.8),  # Full target bounds for 'e0'
    grid_resolution=200,  # Grid resolution for full boundary interpolation
    print_extremes=True,
):
    """Filled contour of 1 - SNR_10,55 / SNR_full over (a, e0), interpolated to the
    full bounds. Sized for a single revtex4-2 column; fonts come from rcParams.

    Contours are computed in log10 space, but the colorbar is labelled with the
    actual values of 1 - ratio in scientific notation.

    Parameters
    ----------
    levels : int
        Number of contour levels.
    zlim : (float, float) or None
        Colour range in log10 space. Pass the same zlim to several calls to put
        them on a common colour scale (values outside are shown via extend arrows).
    print_extremes : bool
        Print the min/max of 1 - ratio over the raw samples (with their parameters)
        and over the plotted (binned + interpolated) surface (with their a, e0).
    """
    # 1-4. Load, (optionally) bin and interpolate onto the full (a, e0) grid
    A_full, E0_full, Z_full, (a_valid, e0_valid) = compute_snr_ratio_grid(
        file_location, taper_idx, binning=binning, param_bin_sizes=param_bin_sizes,
        bounds_a=bounds_a, bounds_e0=bounds_e0, grid_resolution=grid_resolution,
    )

    if print_extremes:
        _report_snr_ratio_extremes(file_location, taper_idx, A_full, E0_full, Z_full)

    # 5. Contour levels (log10 space)
    if zlim is None:
        zlim = (np.nanmin(Z_full), np.nanmax(Z_full))
    level_edges = np.linspace(zlim[0], zlim[1], levels + 1)
    extend = {
        (False, False): "neither", (True, False): "min",
        (False, True): "max", (True, True): "both",
    }[(np.nanmin(Z_full) < zlim[0] - 1e-12, np.nanmax(Z_full) > zlim[1] + 1e-12)]

    # 6. Plot
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)

    cntr = ax.contourf(
        A_full, E0_full, Z_full, levels=level_edges, cmap=cmap, extend=extend
    )
    ax.contour(
        A_full, E0_full, Z_full, levels=level_edges,
        colors="k", linewidths=0.25, alpha=0.4,
    )

    # 7. Failure-region hatching
    if failed_mask_file is not None and Path(failed_mask_file).exists():
        failed_mask = np.load(failed_mask_file)

        a_vals = np.linspace(0.0, 0.998, failed_mask.shape[0])
        e0_vals = np.linspace(0.0, 0.8, failed_mask.shape[1])
        A_fail_grid, E_fail_grid = np.meshgrid(a_vals, e0_vals, indexing="ij")

        with plt.rc_context({"hatch.color": hatch_color, "hatch.linewidth": hatch_linewidth}):
            ax.contourf(
                A_fail_grid, E_fail_grid, failed_mask.astype(int),
                levels=[0.5, 1.5], hatches=[hatch_style], colors="none", zorder=10,
            )

    # Optional scatter overlay showing the (binned) point coverage
    if show_data_points:
        ax.scatter(a_valid, e0_valid, c="black", s=1, alpha=0.3,
                   edgecolors="none", rasterized=True)

    # 8. Colorbar labelled with 1 - ratio in scientific notation
    cbar = fig.colorbar(cntr, ax=ax, pad=0.02, fraction=0.06, aspect=25)
    major, minor = _log_colorbar_ticks(zlim[0], zlim[1])
    cbar.ax.yaxis.set_major_locator(FixedLocator(major))
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: _sci_label(10.0**t)))
    cbar.ax.yaxis.set_minor_locator(FixedLocator(minor))
    cbar.set_label(r"$1 - \mathrm{SNR}_{10,55}/\mathrm{SNR}_{\mathrm{full}}$")
    cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    cbar.ax.tick_params(which="both", direction="in",
                        width=plt.rcParams["ytick.major.width"])
    cbar.ax.tick_params(which="minor", length=1.5)

    # 9. Axes
    ax.set_xlim(bounds_a)
    ax.set_ylim(bounds_e0)
    ax.set_xlabel(PARAM_LABELS["a"])
    ax.set_ylabel(PARAM_LABELS["e0"])
    ax.tick_params(which="both", top=True, right=True)
    ax.minorticks_on()

    return fig, ax


### === 3. Extracting parameters with specific SNR ratios ===
def _load_old_new_snrs(file_location, taper_idx):
    """Parameters [a, e0, p0, theta, m1, m2], SNR_old (l<=10, n<=55 modes), SNR_new
    (full mode set) and the taper cycle count for one taper index."""
    with h5py.File(file_location, "r") as f:
        params = f["parameters"][()]
        snr_old = f["snr_10_55_by_taper"][:, taper_idx]
        snr_new = f["snr_full_by_taper"][:, taper_idx]
        cycles = np.array(f["taper_cycles"])[taper_idx]
    return params, snr_old, snr_new, cycles


def _print_snr_table(idx, params, snr_old, snr_new):
    """One row per sample index: parameters, SNR_old, SNR_new and SNR_new/SNR_old."""
    header = (f"  {'sample':>6}  {'a':>8} {'e0':>7} {'p0':>7} {'theta':>6} "
              f"{'m1':>10} {'m2':>7}  {'SNR_old':>10} {'SNR_new':>10} {'new/old':>8}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i in idx:
        a, e0, p0, theta, m1, m2 = params[i]
        print(f"  {i:>6}  {a:>8.4f} {e0:>7.4f} {p0:>7.3f} {theta:>6.3f} "
              f"{m1:>10.4e} {m2:>7.2f}  {snr_old[i]:>10.4g} {snr_new[i]:>10.4g} "
              f"{snr_new[i] / snr_old[i]:>8.4f}")


def _selection_dict(idx, params, snr_old, snr_new):
    return {
        "sample_idx": idx,
        "parameters": params[idx],
        "snr_old": snr_old[idx],
        "snr_new": snr_new[idx],
        "ratio": snr_new[idx] / snr_old[idx],
    }


def extract_snr_ratio_window(
    file_location,
    ratio_lower=1.5,
    ratio_upper=2.0,
    taper_idx=1,
    print_results=True,
):
    """Select samples with ratio_lower <= SNR_new / SNR_old <= ratio_upper, where
    SNR_old uses the l10_n55 mode set and SNR_new the full mode set.

    Returns a dict with the sample indices, parameter rows [a, e0, p0, theta, m1, m2],
    SNR_old, SNR_new and the ratio SNR_new / SNR_old, sorted by ratio.
    """
    params, snr_old, snr_new, cycles = _load_old_new_snrs(file_location, taper_idx)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = snr_new / snr_old
    finite = np.isfinite(ratio)
    idx = np.where(finite & (ratio >= ratio_lower) & (ratio <= ratio_upper))[0]
    idx = idx[np.argsort(ratio[idx])]

    if print_results:
        print(f"=== SNR_new/SNR_old in [{ratio_lower:g}, {ratio_upper:g}] | "
              f"taper idx {taper_idx} ({cycles:g} cycles) ===")
        print(f"  {len(idx)} of {finite.sum()} finite samples selected "
              f"(SNR_new/SNR_old range in data: [{np.min(ratio[finite]):.4f}, "
              f"{np.max(ratio[finite]):.4f}])")
        if len(idx) == 0:
            print("  No samples in this window - adjust ratio_lower / ratio_upper "
                  "to overlap the range above.")
        else:
            _print_snr_table(idx, params, snr_old, snr_new)
            print(f"  Mean SNR_new of the selected samples: {np.mean(snr_new[idx]):.4g}")

    return _selection_dict(idx, params, snr_old, snr_new)


def extract_detection_crossings(
    file_location,
    snr_detection=5.0,
    taper_idx=1,
    print_results=True,
):
    """Select samples that are undetectable with the old mode set but detectable
    with the new one: SNR_old < snr_detection <= SNR_new.

    Also reports how many samples cross in the opposite direction
    (SNR_new < snr_detection <= SNR_old). Returns the same dict layout as
    extract_snr_ratio_window, sorted by SNR_new / SNR_old (largest first).
    """
    params, snr_old, snr_new, cycles = _load_old_new_snrs(file_location, taper_idx)

    finite = np.isfinite(snr_old) & np.isfinite(snr_new) & (snr_old > 0)
    up = finite & (snr_old < snr_detection) & (snr_new >= snr_detection)
    down = finite & (snr_new < snr_detection) & (snr_old >= snr_detection)
    idx = np.where(up)[0]
    idx = idx[np.argsort(snr_new[idx] / snr_old[idx])[::-1]]

    if print_results:
        print(f"=== SNR_old < {snr_detection:g} <= SNR_new | "
              f"taper idx {taper_idx} ({cycles:g} cycles) ===")
        print(f"  {len(idx)} of {finite.sum()} finite samples move from undetectable "
              f"to detectable ({down.sum()} move the other way)")
        print(f"  Detectable with old modes: {np.sum(finite & (snr_old >= snr_detection))}, "
              f"with new modes: {np.sum(finite & (snr_new >= snr_detection))}")
        if len(idx) > 0:
            _print_snr_table(idx, params, snr_old, snr_new)

    return _selection_dict(idx, params, snr_old, snr_new)


### === 4. SNR versus primary mass ===
def plot_snr_taper_vs_primary_mass(
    file_location,
    taper_idx=1,
    color_param="p0",
    figsize=(PRD_COL_W, 0.75 * PRD_COL_W),
    marker_size=3,
    alpha=0.6,
    log_x=True,
    log_y=True,
    xlim=None,
    ylim=None,
    print_extremes=True,
):
    """Full SNR (for one taper cycle index) vs. primary mass m1, coloured by
    color_param (log scaling for p0). Sized for a single revtex4-2 column.
    """
    # 1. Load data
    with h5py.File(file_location, "r") as f:
        params = f["parameters"][()]  # [a, e0, p0, theta, m1, m2]
        snr_plot = f["snr_full_by_taper"][:, taper_idx]

    if print_extremes:
        _print_header("Full SNR vs m1", file_location, taper_idx)
        report_extremes("SNR_full", snr_plot, params, fmt=".4g")

    m1_plot = params[:, PARAM_NAMES.index("m1")]
    color_plot = params[:, PARAM_NAMES.index(color_param)]

    # 2. Colormap / norm
    if color_param == "p0":
        cmap, norm = "viridis_r", LogNorm()
    else:
        cmap, norm = "viridis", None

    # 3. Plot
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)

    # Scatter WITHOUT alpha first so the colorbar stays fully opaque
    scatter = ax.scatter(
        m1_plot, snr_plot, c=color_plot, cmap=cmap, norm=norm,
        s=marker_size, edgecolors="none", rasterized=True,
    )

    cbar = fig.colorbar(scatter, ax=ax, pad=0.02, fraction=0.06, aspect=25)
    cbar.set_label(PARAM_LABELS.get(color_param, color_param))
    cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    cbar.ax.tick_params(which="both", direction="in",
                        width=plt.rcParams["ytick.major.width"])

    # Readable p0 ticks within the data range
    if color_param == "p0":
        p_min, p_max = color_plot.min(), color_plot.max()
        candidate_ticks = [0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 15, 20, 50, 100, 200]
        ticks = [t for t in candidate_ticks if p_min <= t <= p_max]
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([f"{t:g}" for t in ticks])
        cbar.ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())

    # Transparency on the points only, after the colorbar is built
    scatter.set_alpha(alpha)

    # 4. Axes
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_xlabel(PARAM_LABELS["m1"])
    ax.set_ylabel(r"$\mathrm{SNR}_{\mathrm{full}}$")
    ax.tick_params(which="both", top=True, right=True)
    ax.grid(True, which="major", ls=":", lw=0.4, alpha=0.5)

    return fig, ax


### === 5. Mismatch versus power threshold ===
def plot_mismatch_vs_threshold(
    file_location,
    taper_idx=1,
    snr_min=None,
    figsize=(PRD_COL_W, 0.8 * PRD_COL_W),
    sample_color="tab:green",
    sample_alpha=0.05,
    median_color="tab:blue",
    xlim=None,
    ylim=None,
    print_extremes=True,
):
    """Per-sample mismatch vs. power threshold for one taper cycle index, with the
    median and the 1:1 line. Sized for a single revtex4-2 column.
    Thresholds kappa <= 0 (e.g. kappa = 0) cannot be drawn on the log axis and are
    left out here; the mismatch at kappa = 0 has its own plot
    (plot_mismatch_kappa0_vs_snr in Waveforms/mismatch_kappa0_vs_snr.py).
    """
    with h5py.File(file_location, "r") as f:
        params = np.array(f["parameters"])
        mismatch_by_taper = np.array(f["mismatch_by_taper"])
        thresholds = np.array(f["thresholds"])
        snr_full_by_taper = np.array(f["snr_full_by_taper"])

    # Positive thresholds only (log axis)
    pos_th = thresholds > 0
    thresholds = thresholds[pos_th]
    mismatch_array = mismatch_by_taper[:, taper_idx, :][:, pos_th]

    keep = np.ones(len(mismatch_array), dtype=bool)
    if snr_min is not None:
        keep &= snr_full_by_taper[:, taper_idx] >= snr_min
    keep &= ~np.isnan(mismatch_array).all(axis=1)  # drop entirely-NaN samples

    sample_idx = np.where(keep)[0]
    mismatch_array = mismatch_array[keep]
    params = params[keep]
    median_mismatch = np.nanmedian(mismatch_array, axis=0)

    if print_extremes:
        snr_note = f", SNR >= {snr_min}" if snr_min is not None else ""
        _print_header(f"Mismatch vs threshold ({len(sample_idx)} samples{snr_note})",
                      file_location, taper_idx)
        for k, kappa in enumerate(thresholds):
            print(f"  kappa = {kappa:.0e}: median = {median_mismatch[k]:.4e}")
            report_extremes("mismatch", mismatch_array[:, k], params,
                            sample_idx=sample_idx, indent="    ")

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)

    # Individual samples as one rasterized LineCollection (fast, small PDF)
    segments = [np.column_stack([thresholds, row]) for row in mismatch_array]
    ax.add_collection(LineCollection(
        segments, colors=sample_color, alpha=sample_alpha,
        linewidths=0.4, rasterized=True, zorder=2,
    ))

    ax.plot(thresholds, median_mismatch, "-o", color=median_color,
            linewidth=1.2, markersize=2.5, label="Median", zorder=4)
    ax.plot(thresholds, thresholds, color="k", linestyle="--",
            linewidth=0.8, label="1:1", zorder=5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.autoscale_view()
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$\mathcal{M}$")
    ax.tick_params(which="both", top=True, right=True)
    ax.grid(True, which="major", linestyle=":", lw=0.4, alpha=0.5)
    ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="none",
              handlelength=1.6, borderaxespad=0.3)

    return fig, ax


### === 6. Mismatch versus primary mass and p0 ===
def _print_binned_extremes(bin_param, bin_vals, bin_edges, y_vals, other_param,
                           other_vals, sample_idx, y_name="mismatch"):
    """Table of the min/max of y_vals within each bin of bin_vals."""
    print(f"  Binned over {bin_param}:")
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        last = hi == bin_edges[-1]
        in_bin = (bin_vals >= lo) & ((bin_vals <= hi) if last else (bin_vals < hi))
        rng = f"[{lo:.3g}, {hi:.3g}{']' if last else ')'}"
        if not in_bin.any():
            print(f"    {bin_param} in {rng:<13} N=0")
            continue
        idx = np.where(in_bin)[0]
        i_min, i_max = idx[np.argmin(y_vals[idx])], idx[np.argmax(y_vals[idx])]
        fmt = lambda i: (f"{y_vals[i]:.3e} ({bin_param}={bin_vals[i]:.3g}, "
                         f"{other_param}={other_vals[i]:.3g}, sample {sample_idx[i]})")
        print(f"    {bin_param} in {rng:<13} N={len(idx):<5} "
              f"min {y_name} = {fmt(i_min)}   max {y_name} = {fmt(i_max)}")


def plot_l10_n55_mismatch_vs_param(
    file_location,
    taper_idx=1,
    x_param="p0",
    color_param="e0",
    snr_min=None,
    max_clip=None,
    figsize=(PRD_COL_W, 0.75 * PRD_COL_W),
    cmap="viridis",
    marker_size=3,
    alpha=0.85,
    xlim=None,
    ylim=None,
    print_extremes=True,
    x_bin_width=2.0,
    color_bin_width=0.1,
):
    """l10_n55 mismatch vs. x_param, coloured by color_param, for one taper cycle
    index. Sized for a single revtex4-2 column.

    With print_extremes=True, prints the overall min/max mismatch (with full
    parameters) and the min/max mismatch within bins of x_param (width
    x_bin_width) and of color_param (width color_bin_width).
    """
    with h5py.File(file_location, "r") as f:
        parameters = np.array(f["parameters"])
        l10_n55_mismatch_by_taper = np.array(f["l10_n55_mismatch_by_taper"])
        snr_full_by_taper = np.array(f["snr_full_by_taper"])

    x_vals = parameters[:, PARAM_NAMES.index(x_param)]
    y_vals = l10_n55_mismatch_by_taper[:, taper_idx]
    color_vals = np.clip(parameters[:, PARAM_NAMES.index(color_param)], a_min=None, a_max=max_clip)
    snr_full = snr_full_by_taper[:, taper_idx]

    valid_mask = ~np.isnan(x_vals) & ~np.isnan(y_vals) & ~np.isnan(color_vals)
    if snr_min is not None:
        valid_mask &= ~np.isnan(snr_full) & (snr_full >= snr_min)

    if print_extremes:
        snr_note = f", SNR >= {snr_min}" if snr_min is not None else ""
        _print_header(f"l10_n55 mismatch vs {x_param}, coloured by {color_param} "
                      f"({valid_mask.sum()} samples{snr_note})", file_location, taper_idx)
        sample_idx = np.where(valid_mask)[0]
        y_ok, x_ok = y_vals[valid_mask], x_vals[valid_mask]
        c_ok = parameters[valid_mask, PARAM_NAMES.index(color_param)]  # unclipped
        report_extremes("mismatch", y_ok, parameters[valid_mask],
                        sample_idx=sample_idx)
        for name, vals, width, other_name, other_vals in (
            (x_param, x_ok, x_bin_width, color_param, c_ok),
            (color_param, c_ok, color_bin_width, x_param, x_ok),
        ):
            edges = np.arange(np.floor(vals.min() / width) * width,
                              vals.max() + width, width)
            edges = edges[: np.searchsorted(edges, vals.max(), side="left") + 1]
            _print_binned_extremes(name, vals, edges, y_ok, other_name, other_vals,
                                   sample_idx)

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)

    sc = ax.scatter(
        x_vals[valid_mask], y_vals[valid_mask], c=color_vals[valid_mask],
        cmap=cmap, s=marker_size, edgecolors="none", rasterized=True,
    )

    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.06, aspect=25,
                        extend="max" if max_clip is not None else "neither")
    cbar.set_label(PARAM_LABELS.get(color_param, color_param))
    cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    cbar.ax.tick_params(which="both", direction="in",
                        width=plt.rcParams["ytick.major.width"])
    sc.set_alpha(alpha)  # after the colorbar so it stays opaque

    ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_xlabel(PARAM_LABELS.get(x_param, x_param))
    ax.set_ylabel(r"$\mathcal{M}_{10,55}$")
    ax.tick_params(which="both", top=True, right=True)
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle=":", lw=0.4, alpha=0.5)

    return fig, ax


### === 7. Mismatch at kappa = 0 versus SNR ===
# Moved to its own script: Waveforms/mismatch_kappa0_vs_snr.py


### === 8. Fraction of retained modes at kappa = 0 ===
def compute_retained_mode_fraction(file_location, offset=1, print_results=True):
    """Fraction of the full mode set retained at kappa = 0 for every sample:
    (num_modes_kept + offset) / len(full_modes)."""
    kappa0_idx = find_threshold_index(file_location, 0.0)
    with h5py.File(file_location, "r") as f:
        full_modes = np.array(f["full_modes"])
        num_modes_kept = np.array(f["num_modes_kept"])
        thresholds = np.array(f["thresholds"])

    frac_kept = (num_modes_kept[:, kappa0_idx] + offset) / len(full_modes)

    if print_results:
        print("\n=== Fraction of retained modes at kappa = 0 ===")
        print(f"  Thresholds list: {thresholds}")
        print(f"  Shape of num modes kept: {np.shape(num_modes_kept)}")
        print(f"  Total modes in set: {len(full_modes)}")
        print(f"  Offset added to num_modes_kept: {offset}")
        print(f"  Samples with num_modes_kept = -1: {np.sum(num_modes_kept[:, kappa0_idx] == -1)}")
        print(f"  Minimum: {np.min(frac_kept)}")
        print(f"  Maximum: {np.max(frac_kept)}")
        print(f"  Mean: {np.mean(frac_kept)}")
        print(f"  Std: {np.std(frac_kept)}")

    return frac_kept


def plot_retained_mode_fraction_vs_snr(
    file_location,
    frac_kept,
    taper_idx=1,
    figsize=(PRD_COL_W, 0.75 * PRD_COL_W),
):
    """Fraction of retained modes at kappa = 0 vs full SNR (log-log)."""
    with h5py.File(file_location, "r") as f:
        snr_full_by_taper = np.array(f["snr_full_by_taper"])

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.scatter(snr_full_by_taper[:, taper_idx], frac_kept, s=5,
               edgecolors="none", rasterized=True)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("Fraction of retained modes")
    ax.set_title(r"Fraction of retained modes at $\kappa=0$")
    ax.tick_params(which="both", top=True, right=True)

    return fig, ax


### === 9. Effective SNR versus waveform SNR ===
# The effective SNR (mode-power proxy) and the waveform SNR are stored for the same parameter
# samples, so each sample is compared with itself (one-to-one match).
COLOR_LABELS = {
    "a": r"$a$",
    "e0": r"$e_0$",
    "p0": r"$p_0$",
    "theta": r"$\theta$",
    "m1": r"$m_1\,[M_\odot]$",
    "m2": r"$m_2\,[M_\odot]$",
}


def _summary(name, x):
    q = np.percentile(x, [5, 25, 50, 75, 95])
    print(f"  {name:<32} min={x.min():.4g}  p5={q[0]:.4g}  p25={q[1]:.4g}  median={q[2]:.4g}  "
          f"p75={q[3]:.4g}  p95={q[4]:.4g}  max={x.max():.4g}  mean={x.mean():.4g}")


def load_snr_comparison(file_location, taper_idx, effective_snr_dataset="snr_eff_full",
                        waveform_snr_dataset="snr_full_by_taper", effective_snr_file=None):
    """Parameters, waveform SNR (waveform_snr_dataset at taper_idx, e.g. snr_full_by_taper or
    snr_10_55_by_taper) and effective SNR of the same mode set.
    The effective SNR is read from effective_snr_file (None -> file_location); its parameter
    points must match those of the waveform file.
    The effective SNR dataset may be 1D (n_samples,) or per taper (n_samples, n_taper).
    Returns (params, wf_snr, eff_snr)."""
    if effective_snr_file is None:
        effective_snr_file = file_location
    with h5py.File(file_location, "r") as f:
        params = f["parameters"][()]  # [a, e0, p0, theta, m1, m2]
        wf_snr = f[waveform_snr_dataset][:, taper_idx]
        n_taper = len(f["taper_cycles"])
    with h5py.File(effective_snr_file, "r") as f:
        if "parameters" in f:
            params_eff = f["parameters"][()]
            if params_eff.shape != params.shape or not np.allclose(params_eff, params):
                raise ValueError(f"The parameter points of {effective_snr_file} and "
                                 f"{file_location} differ: the SNRs cannot be compared one-to-one.")
        eff_ds = f[effective_snr_dataset]
        if eff_ds.ndim == 1:
            eff_snr = eff_ds[()]
        elif eff_ds.ndim == 2 and eff_ds.shape[1] == n_taper:
            eff_snr = eff_ds[:, taper_idx]
        else:
            raise ValueError(f"Effective SNR dataset '{effective_snr_dataset}' has shape {eff_ds.shape}; "
                             f"expected ({len(params)},) or ({len(params)}, {n_taper}).")
    if len(eff_snr) != len(wf_snr):
        raise ValueError(f"Effective SNR ({len(eff_snr)}) and waveform SNR ({len(wf_snr)}) "
                         "have different numbers of samples.")
    return params, wf_snr, eff_snr


def report_snr_comparison(params, wf_snr, eff_snr, rel_diff_tol=0.10):
    """Statistics of the two SNRs and the samples differing by more than rel_diff_tol.
    Returns (valid, rel_diff, large) with large the indices sorted by |rel_diff| (largest first)."""
    valid = (np.isfinite(wf_snr) & (wf_snr > 0) & np.isfinite(eff_snr) & (eff_snr > 0))
    print(f"  {valid.sum():,} of {len(wf_snr):,} samples have a finite waveform and effective SNR "
          f"({np.sum(~np.isfinite(wf_snr))} waveform SNRs are NaN)")
    if not np.any(valid):
        return valid, np.full(len(wf_snr), np.nan), np.array([], dtype=int)

    rel_diff = np.full(len(wf_snr), np.nan)
    rel_diff[valid] = (eff_snr[valid] - wf_snr[valid]) / wf_snr[valid]

    print("  Statistics over valid samples:")
    _summary("Waveform SNR", wf_snr[valid])
    _summary("Effective SNR", eff_snr[valid])
    _summary("Effective / waveform", eff_snr[valid] / wf_snr[valid])
    _summary("|eff - wf| / wf", np.abs(rel_diff[valid]))

    large = np.where(valid & (np.abs(rel_diff) > rel_diff_tol))[0]
    large = large[np.argsort(np.abs(rel_diff[large]))[::-1]]
    print(f"\n  {len(large)} of {valid.sum():,} samples ({100 * len(large) / valid.sum():.2f}%) "
          f"differ by more than {100 * rel_diff_tol:g}% (|eff - wf| / wf), largest first:")
    if len(large) > 0:
        header = (f"  {'sample':>6}  {'a':>8} {'e0':>7} {'p0':>7} {'theta':>6} "
                  f"{'m1':>10} {'m2':>7}  {'wf_SNR':>10} {'eff_SNR':>10} {'rel_diff':>9}")
        print(header)
        print("  " + "-" * (len(header) - 2))
        for i in large:
            a, e0, p0, theta, m1, m2 = params[i]
            print(f"  {i:>6}  {a:>8.4f} {e0:>7.4f} {p0:>7.3f} {theta:>6.3f} "
                  f"{m1:>10.4e} {m2:>7.2f}  {wf_snr[i]:>10.4g} {eff_snr[i]:>10.4g} {rel_diff[i]:>9.4f}")
    return valid, rel_diff, large


def plot_waveform_vs_effective_snr(
    params,
    wf_snr,
    eff_snr,
    valid,
    large=None,
    color_param="a",
    rel_diff_tol=0.10,
    plot_10_percent_distinction=False,
    figsize=(PRD_COL_W, 1.15 * PRD_COL_W),
):
    """Scatter: waveform SNR vs effective SNR, coloured by a parameter, with the 1:1 line and a
    bottom residual panel (eff - wf) / wf, i.e. the fractional offset from the 1:1 line."""
    if large is None:
        large = np.array([], dtype=int)

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)

    color_vals = params[:, PARAM_NAMES.index(color_param)]
    cmap = "viridis"
    norm = mpl.colors.LogNorm() if color_param in ("m1", "m2") else None
    # Fixed colour range for spin; otherwise the range of the plotted samples
    if color_param == "a":
        vmin, vmax = (-1.0, 1.0)
    elif norm is not None:  # LogNorm (masses): range set on the norm itself
        vmin, vmax = None, None
        norm.vmin, norm.vmax = color_vals[valid].min(), color_vals[valid].max()
    else:
        vmin, vmax = color_vals[valid].min(), color_vals[valid].max()

    if plot_10_percent_distinction:
        ok = valid & ~np.isin(np.arange(len(wf_snr)), large)
        sc = ax.scatter(wf_snr[ok], eff_snr[ok], c=color_vals[ok], cmap=cmap, norm=norm,
                        vmin=vmin, vmax=vmax, s=7, marker="o", edgecolors="none", rasterized=True, zorder=2)
        sc_large = None
        if len(large) > 0:
            sc_large = ax.scatter(wf_snr[large], eff_snr[large], c=color_vals[large], cmap=cmap,
                                  norm=norm, vmin=vmin, vmax=vmax, s=9, marker="^", edgecolors="none",
                                  rasterized=True, zorder=3)
    else:
        ok = valid
        sc = ax.scatter(wf_snr[valid], eff_snr[valid], c=color_vals[valid], cmap=cmap, norm=norm,
                        vmin=vmin, vmax=vmax, s=7, marker="o", edgecolors="none", rasterized=True, zorder=2)
        sc_large = None

    # Residual panel below the main panel, sharing the x axis
    divider = make_axes_locatable(ax)
    ax_res = divider.append_axes("bottom", size="35%", pad=0.08, sharex=ax)

    residual = np.full(len(wf_snr), np.nan)
    residual[valid] = (eff_snr[valid] - wf_snr[valid]) / wf_snr[valid]
    res_sets = ([(ok, "o", 7, 2), (large, "^", 9, 3)] if plot_10_percent_distinction
                else [(valid, "o", 7, 2)])
    for sel, marker, size, z in res_sets:
        ax_res.scatter(wf_snr[sel], residual[sel], c=color_vals[sel], cmap=cmap, norm=norm,
                       vmin=vmin, vmax=vmax, s=size, marker=marker, edgecolors="none",
                       rasterized=True, zorder=z, alpha=0.85)
    ax_res.axhline(0.0, color="k", ls="--", lw=0.8, zorder=4)
    median_residual = np.median(residual[valid])  # = median(eff / wf) - 1
    ax_res.axhline(median_residual, color="tab:red", ls="--", lw=0.8, zorder=5)
    print(f"  Median residual (eff - wf) / wf = {median_residual:.4f} ({100 * median_residual:+.1f}%)")
    if plot_10_percent_distinction:
        for sgn in (-1, 1):
            ax_res.axhline(sgn * rel_diff_tol, color="0.4", ls=":", lw=0.7, zorder=4)

    # Colorbar built before transparency is applied so it stays fully opaque
    cax = divider.append_axes("right", size="6%", pad=0.05)
    cbar = fig.colorbar(sc, cax=cax)
    if color_param == "a":
        cbar.set_ticks(np.linspace(-1.0, 1.0, 9))
        cbar.set_ticklabels([f"{v:.2f}" for v in np.linspace(-1.0, 1.0, 9)])
    cbar.set_label(COLOR_LABELS.get(color_param, color_param))
    cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    cbar.ax.tick_params(which="both", direction="in", width=plt.rcParams["ytick.major.width"])

    sc.set_alpha(0.85)
    if sc_large is not None:
        sc_large.set_alpha(0.85)

    lims = [min(wf_snr[valid].min(), eff_snr[valid].min()),
            max(wf_snr[valid].max(), eff_snr[valid].max())]
    ax.plot(lims, lims, "k--", lw=0.8, zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_ylabel(r"$\rho_{\mathrm{eff}}$")
    ax.tick_params(which="both", top=True, right=True, labelbottom=False)
    ax.grid(True, which="major", linestyle=":", lw=0.4, alpha=0.5)

    ax_res.set_xlabel(r"$\rho_{\mathrm{wf}}$")
    ax_res.set_ylabel(r"$\Delta\rho / \rho_{\mathrm{wf}}$")
    ax_res.tick_params(which="both", top=True, right=True)
    ax_res.grid(True, which="major", linestyle=":", lw=0.4, alpha=0.5)

    handles = [
        Line2D([], [], color="k", ls="--", lw=0.8, label="1:1"),
        Line2D([], [], color="tab:red", ls="--", lw=0.8, label=rf"Median residual (${100 * median_residual:+.1f}\%$)"),
    ]
    if plot_10_percent_distinction:
        handles = [
            Line2D([], [], ls="none", marker="o", ms=3.5, mfc="0.45", mec="none",
                   label=rf"$\leq {100 * rel_diff_tol:g}\%$ difference ({ok.sum()})"),
            Line2D([], [], ls="none", marker="^", ms=4, mfc="0.45", mec="none",
                   label=rf"$> {100 * rel_diff_tol:g}\%$ difference ({len(large)})"),
            Line2D([], [], color="0.4", ls=":", lw=0.7, label=rf"$\pm {100 * rel_diff_tol:g}\%$ (residual)"),
        ] + handles
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.9, edgecolor="none",
              fontsize=8.5, handlelength=1.6, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.3)

    return fig, (ax, ax_res)


def run_snr_comparison(file_location, taper_idx, taper_cycles_value, mode_set="full",
                       effective_snr_file=None):
    """Section 9: statistics and figure for one mode set ("full" or "10_55"), skipped if its
    effective SNR dataset is missing. The effective SNR is read from effective_snr_file
    (None -> file_location)."""
    if effective_snr_file is None:
        effective_snr_file = file_location
    eff_dataset = EFFECTIVE_SNR_DATASETS[mode_set]
    wf_dataset = WAVEFORM_SNR_DATASETS[mode_set]
    has_eff = Path(effective_snr_file).exists()
    if has_eff:
        with h5py.File(effective_snr_file, "r") as f:
            has_eff = eff_dataset in f
    with h5py.File(file_location, "r") as f:
        has_wf = wf_dataset in f
    print(f"\n=== Effective SNR ('{eff_dataset}') vs waveform SNR ('{wf_dataset}') | taper "
          f"{taper_cycles_value:g} cycles (one-to-one samples) ===")
    print(f"  Effective SNR file: {effective_snr_file}")
    if not (has_eff and has_wf):
        missing = [d for d, ok in ((eff_dataset, has_eff), (wf_dataset, has_wf)) if not ok]
        print(f"  Dataset(s) {missing} not found: skipping the '{mode_set}' comparison "
              "(set effective_snr_file_name in Waveforms/config.toml, or run "
              "waveform_sweep_over_parameters.py with calculate_eff_snr = true).")
        return

    params, wf_snr, eff_snr = load_snr_comparison(file_location, taper_idx, eff_dataset, wf_dataset,
                                                  effective_snr_file=effective_snr_file)
    valid, rel_diff, large = report_snr_comparison(params, wf_snr, eff_snr, rel_diff_tol=REL_DIFF_TOL)
    if not np.any(valid):
        print("  No valid samples to plot.")
        return

    fig, axes = plot_waveform_vs_effective_snr(
        params, wf_snr, eff_snr, valid, large=large,
        color_param=SNR_COMPARISON_COLOR_PARAM,
        rel_diff_tol=REL_DIFF_TOL,
        plot_10_percent_distinction=PLOT_10_PERCENT_DISTINCTION,
    )
    save_figure(fig, FIG_DIR / f"waveform_snr_vs_effective_snr_{mode_set}_taper{taper_cycles_value:g}_{SNR_COMPARISON_COLOR_PARAM}.pdf", overwrite=OVERWRITE)


### === Run ===
def resolve_data_file(cli_path=None):
    """Waveform data file from the command line or WAVEFORM_DATA_FILE (raises if missing)."""
    data_file = cli_path if cli_path is not None else WAVEFORM_DATA_FILE
    if data_file is None:
        raise ValueError(
            "No waveform data file given: pass --data-file path/to/file.h5 or set "
            "[waveform_snr_runs] data_file / data_file_name in Waveforms/config.toml."
        )
    data_file = Path(data_file)
    if not data_file.exists():
        # The waveform runs are not generated here: they come from a long (GPU) run of
        # Waveforms/waveform_sweep_over_parameters.py, so the file has to be provided.
        raise FileNotFoundError(
            f"Waveform data file not found: {data_file}. Generate it with "
            "Waveforms/waveform_sweep_over_parameters.py (saved to this path), copy it into "
            "Data/waveform_data/ (matching [waveform_snr_runs] data_file_name in "
            "Waveforms/config.toml) or pass --data-file path/to/file.h5."
        )
    print(f"[data] Using waveform data file: {data_file}")
    return data_file


def ensure_failed_mask(mask_file=None):
    """Use the saved p0 solver failure mask if present, otherwise compute it with
    ParameterSweepAnalysis/p0_solver.py (FEW grid search over the (a, e0) grid set in
    ParameterSweepAnalysis/config.toml) and save it to mask_file."""
    if mask_file is None:
        print("[data] No p0 solver failure mask configured; hatching disabled.")
        return
    from ParameterSweepAnalysis.data_checks import ensure_failed_mask as _ensure_failed_mask
    _ensure_failed_mask(mask_file)


def run_analysis(snr_run_location):
    """All analyses and figures; everything printed goes to the console (and results file)."""
    print(f"Waveform data file: {snr_run_location}\n")

    # 1. Parameter summary
    taper_cycles, _ = print_parameter_summary(snr_run_location)

    # Taper cycles -> indices into the *_by_taper datasets (-1 = no taper)
    taper_idx_main = find_taper_index(snr_run_location, TAPER_CYCLES)
    plot_taper_idxs = [find_taper_index(snr_run_location, c) for c in PLOT_TAPER_CYCLES]
    print(f"\nTaper cycles used: {TAPER_CYCLES:g} (idx {taper_idx_main}); per-taper plots: "
          f"{[f'{taper_cycles[i]:g}' for i in plot_taper_idxs]} (-1 = no taper)")

    # 2. Contour plot of SNR ratio (common colour scale across the tapers)
    print("")
    shared_zlim = compute_shared_zlim(snr_run_location, plot_taper_idxs, **CONTOUR_KWARGS)
    for taper_idx in plot_taper_idxs:
        print(f"Taper index {taper_idx}: {taper_cycles[taper_idx]:g} cycles")
        fig, ax = plot_snr_ratio_contour_a_e0(
            file_location=snr_run_location,
            taper_idx=taper_idx,
            **CONTOUR_KWARGS,
            failed_mask_file=failed_mask_file,  # Enables hatching overlay
            levels=CONTOUR_LEVELS,
            zlim=shared_zlim,
        )
        save_figure(fig, FIG_DIR / f"snr_ratio_contour_a_e0_taper{taper_cycles[taper_idx]:g}.pdf", overwrite=OVERWRITE)

    # 3. Extracting parameters with specific SNR ratios
    print("")
    extract_snr_ratio_window(
        snr_run_location,
        ratio_lower=SNR_RATIO_LOWER,
        ratio_upper=SNR_RATIO_UPPER,
        taper_idx=taper_idx_main,
    )
    print("")
    extract_detection_crossings(
        snr_run_location,
        snr_detection=SNR_DETECTION,
        taper_idx=taper_idx_main,
    )

    # 4. SNR versus primary mass
    for taper_idx in plot_taper_idxs:
        fig, ax = plot_snr_taper_vs_primary_mass(
            file_location=snr_run_location,
            taper_idx=taper_idx,
            color_param="p0",
        )
        save_figure(fig, FIG_DIR / f"snr_full_vs_m1_taper{taper_cycles[taper_idx]:g}.pdf", overwrite=OVERWRITE)

    # 5. Mismatch versus power threshold
    for taper_idx in plot_taper_idxs:
        fig, ax = plot_mismatch_vs_threshold(
            file_location=snr_run_location,
            taper_idx=taper_idx,
            snr_min=snr_min_mismatch_vs_threshold,
        )
        save_figure(fig, FIG_DIR / f"mismatch_vs_threshold_taper{taper_cycles[taper_idx]:g}.pdf", overwrite=OVERWRITE)

    # 6. Mismatch of the old mode set versus p0, coloured by e0
    for taper_idx in plot_taper_idxs:
        fig, ax = plot_l10_n55_mismatch_vs_param(
            file_location=snr_run_location,
            taper_idx=taper_idx,
            x_param="p0",
            color_param="e0",
            snr_min=snr_min_l10_n55,
        )
        save_figure(fig, FIG_DIR / f"l10_n55_mismatch_vs_p0_taper{taper_cycles[taper_idx]:g}.pdf", overwrite=OVERWRITE)

    # 9. Effective SNR versus waveform SNR (one-to-one samples; skipped if the dataset is missing)
    for mode_set in SNR_COMPARISON_MODE_SETS:
        run_snr_comparison(snr_run_location, taper_idx_main, taper_cycles[taper_idx_main], mode_set=mode_set,
                           effective_snr_file=EFFECTIVE_SNR_FILE)

    # 8. kappa = 0 analysis, from the kappa = 0 waveform runs (KAPPA0_DATA_FILE; the main file
    # is used if it contains kappa = 0 itself). Skipped if neither has that power threshold.
    # (7. Mismatch at kappa = 0 versus SNR: Waveforms/mismatch_kappa0_vs_snr.py)
    kappa0_location = snr_run_location
    if not has_threshold(kappa0_location, 0.0):
        kappa0_location = KAPPA0_DATA_FILE
    if not (Path(kappa0_location).exists() and has_threshold(kappa0_location, 0.0)):
        print("\nThreshold kappa = 0 not in the waveform data files: skipping the fraction of "
              "retained modes analysis (set kappa0_data_file_name in Waveforms/config.toml).")
        return
    print(f"\nkappa = 0 waveform data file: {kappa0_location}")
    taper_idx_kappa0 = find_taper_index(kappa0_location, TAPER_CYCLES)

    # 8. Fraction of retained modes at kappa = 0
    frac_kept = compute_retained_mode_fraction(kappa0_location, offset=RETAINED_MODES_OFFSET)
    fig, ax = plot_retained_mode_fraction_vs_snr(kappa0_location, frac_kept, taper_idx=taper_idx_kappa0)
    save_figure(fig, FIG_DIR / f"retained_mode_fraction_kappa0_vs_snr_taper{TAPER_CYCLES:g}.pdf", overwrite=OVERWRITE)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analysis of a waveform sweep results file.")
    parser.add_argument("--data-file", type=Path, default=None,
                        help="Waveform sweep results HDF5 file (overrides config.toml).")
    args = parser.parse_args(argv)
    # Check the input data are in place (generate what can be generated)
    snr_run_location = resolve_data_file(args.data_file)
    ensure_failed_mask(failed_mask_file)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    # Everything printed is also written to the results text file (unless it already exists
    # and overwrite is false, in which case the results are only printed)
    if can_write(RESULTS_FILE, OVERWRITE):
        with open(RESULTS_FILE, "w") as fh, contextlib.redirect_stdout(_Tee(sys.stdout, fh)):
            run_analysis(snr_run_location)
        print(f"\nResults written to {RESULTS_FILE}")
    else:
        run_analysis(snr_run_location)

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
