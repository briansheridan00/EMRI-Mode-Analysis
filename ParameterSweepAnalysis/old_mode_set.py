### === Old mode set (old modal range) ===
# Repeats the containment analysis for the old mode set, i.e. the modes of the sweep mode list
# (full_modes_reference) within the old modal range
#     OLD_L_MIN <= l <= OLD_L_MAX  and  OLD_N_MIN <= n <= OLD_N_MAX,
# instead of the containment modes from creating_containment_mask.py:
#
#   1. Sample containment ("Old modal range containment"): for every exploratory sample and
#      every power threshold (flat PSD) / luminosity distance (LISA PSD), whether all of its
#      selected modes lie strictly inside the old mode set. Cached as .npz.
#   2. Binned parameter space coverage: 2x1 single-column plot of the minimum contained
#      threshold / distance over (a, e0) and (a, log10_m1), one figure per PSD.
#   3. Validation statistics: Clopper-Pearson upper bounds on the breach rate of the old mode
#      set for the validation samples of each region, written to a text file.
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/old_mode_set.py

from pathlib import Path
import sys
import time

import h5py
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.stats import beta, binned_statistic_2d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import (
    can_write,
    is_lisa_key,
    save_figure,
    load_eps_array,
    load_parameter_data,
)
from src.AnalysisCode.plotting_functions import (
    PRD_COL_W,
    apply_plot_style,
    format_sci_label,
    get_param_label,
)
from ParameterSweepAnalysis.occurrence_coverage_computation import (
    evaluate_all_eps_containment_strict,
    get_concatenated_sample_containment_all_levels,
    load_failed_mask,
    mask_hash,
)
from ParameterSweepAnalysis.validation_statistics import write_validation_report
from ParameterSweepAnalysis.config import (
    EXPLORATORY_SECTION,
    FIGURES_ROOT,
    OUTPUT_ROOT,
    OVERWRITE,
    SWEEP_FILES,
    VALIDATION_SECTION,
)
from ParameterSweepAnalysis.data_checks import ensure_inputs


### === Settings ===
sweep_res_locations = SWEEP_FILES  # new mode set results, one file per region (config.toml)
section_name = EXPLORATORY_SECTION  # Options: "exploratory", "validation"
PSD_KEYS = ("flat", "LISA_SNR")  # Options: "flat", "LISA", "LISA_SNR"
CHUNK_SIZE = 5000

# Old modal range
OLD_L_MIN = 2
OLD_L_MAX = 10
OLD_N_MIN = -55
OLD_N_MAX = 55

# Binned parameter space coverage plot
param_bin_sizes = {
    "a": 0.025,
    "p0": 0.05,
    "e0": 0.025,
    "log10_m1": 0.025,
    "log10_m2": 0.05,
}
subgrid_pairs = [("a", "e0"), ("a", "log10_m1")]  # ("p0", "e0")],
bin_statistic = "max"
# Panel labels per PSD figure (the LISA figure is shown without labels)
panel_labels_by_psd = {"flat": ("(a)", "(b)"), "LISA_SNR": None}

# Validation statistics (each region is evaluated separately)
validation_section_name = VALIDATION_SECTION
validation_psd_keys = ["flat", "LISA_SNR"]
validation_confidence_levels = [0.95, 0.99]  # [0.95, 0.97, 0.99, 0.999, 0.9999],

# --- Output / cache locations ---
OUTPUT_DIR = OUTPUT_ROOT / "OldModeSet"
FIG_DIR = FIGURES_ROOT / "OldModeSet"
VALIDATION_FILE = OUTPUT_DIR / "old_range_validation_statistics.txt"
SHOW_PLOTS = True  # plt.show() at the end (figures are saved regardless)


### === 1. Old mode set and sample containment ===
def get_old_mode_mask(sweep_file, l_min=OLD_L_MIN, l_max=OLD_L_MAX, n_min=OLD_N_MIN, n_max=OLD_N_MAX):
    """Boolean mask over the sweep file's full_modes_reference selecting the old modal range."""
    with h5py.File(sweep_file, "r") as f:
        full_modes_reduced = np.array(f["full_modes_reference"])

    print(f"Shape of full modes: {np.shape(full_modes_reduced)}")

    old_mask = (
        (full_modes_reduced.T[0] >= l_min) & (full_modes_reduced.T[0] <= l_max)
        & (full_modes_reduced.T[3] >= n_min) & (full_modes_reduced.T[3] <= n_max)
    )
    old_modes = full_modes_reduced[old_mask]
    print(f"Old mode set ({l_min} <= l <= {l_max}, {n_min} <= n <= {n_max}): "
          f"{len(old_modes)} of {len(full_modes_reduced)} modes")
    return old_mask


def files_tag(file_locations):
    """e.g. 'region1-region2-region3-region4-region5' from the HDF5 file names."""
    return "-".join(Path(loc).stem.replace("paper_results_", "") for loc in file_locations)


def load_or_compute_sample_containment(
    file_locations,
    mode_mask,
    psd_key,
    section_name="exploratory",
    prefix="old_range",
    save_dir=OUTPUT_DIR,
    chunk_size=5000,
):
    """Loads the (n_samples, n_levels) containment array and eps array from
    `save_dir` if present, otherwise computes them with
    get_concatenated_sample_containment_all_levels and saves them."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / (
        f"{prefix}_sample_containment_{psd_key}_{section_name}_"
        f"{files_tag(file_locations)}_mask{mask_hash(mode_mask)}.npz"
    )

    st_time = time.time()
    if path.exists():
        print(f"Loading sample containment from {path}")
        with np.load(path, allow_pickle=False) as f:
            containment = f["global_sample_containment"]
            eps_arr = f["eps_arr"]
    else:
        containment, eps_arr = get_concatenated_sample_containment_all_levels(
            file_locations=file_locations,
            global_merged_union_mask=mode_mask,
            psd_key=psd_key,
            section_name=section_name,
            chunk_size=chunk_size,
        )
        if can_write(path, OVERWRITE):
            np.savez_compressed(path, global_sample_containment=containment, eps_arr=eps_arr)
            print(f"Saved sample containment to {path}")
    print(f"[{psd_key}] took {time.time() - st_time:.1f} seconds")

    print(f"Resulting 2D boolean array shape: {containment.shape}")
    print(f"Array dtype: {containment.dtype}")
    print(f"Evaluated threshold/distance array shape: {eps_arr.shape}")
    return containment, eps_arr


### === 2. Binned parameter space coverage ===
# ==========================================================
# BINNED PARAMETER SPACE CONTAINMENT (2x1) PLOTTING FUNCTION
# ==========================================================
def plot_containment_binned_2x1(
    file_locations,
    global_sample_containment,
    param_bin_sizes=None,  # defaults to {"a": 0.05, "e0": 0.02, "p0": 0.5}
    subgrid_pairs=None,  # defaults to [("a", "e0"), ("p0", "e0")]
    psd_key="LISA_SNR",
    section_name="exploratory",
    matching_indices=None,
    grid_a=None,
    grid_e0=None,
    failed_mask=None,
    bin_statistic="max",
    figsize=None,  # defaults to (PRD_COL_W, 4.6), single column
    cmap_name="viridis",
    show_titles=False,  # titles repeat the axis labels; use the caption instead
    panel_labels=("(a)", "(b)"),
    show_grid=False,
):
    """Generates a 2x1 single-column (revtex4-2) figure of binned modal containment
    over 2D parameter subgrid pairs (the bottom row of the former
    plot_modes_and_containment_2x2_binned).

    Each panel shows, per parameter bin, the `bin_statistic` of the minimum contained
    threshold / distance of the samples in that bin. Empty bins are filled from their
    neighbours. If grid_a, grid_e0 and failed_mask are given, failed regions are
    hatched on any (a, e0) panel.
    Font sizes are inherited from the global rcParams.
    Returns (fig, axes).
    """
    if isinstance(file_locations, (str, Path)):
        file_locations = [file_locations]
    if param_bin_sizes is None:
        param_bin_sizes = {"a": 0.05, "e0": 0.02, "p0": 0.5}
    if subgrid_pairs is None:
        subgrid_pairs = [("a", "e0"), ("p0", "e0")]
    if figsize is None:
        figsize = (PRD_COL_W, 4.6)

    # Share the x-axis when both panels use the same x parameter
    same_x = len(subgrid_pairs) > 1 and subgrid_pairs[0][0] == subgrid_pairs[1][0]
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=same_x, constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.02)

    if is_lisa_key(psd_key):
        cbar_label = "Min. sufficient distance (Gpc)"
    else:
        cbar_label = "Min. sufficient threshold"
    eps_arr = load_eps_array(file_locations[0], psd_key)

    global_sample_containment = np.asarray(global_sample_containment)
    if global_sample_containment.ndim == 2 and global_sample_containment.shape[1] != len(eps_arr):
        raise ValueError(
            f"Containment array has {global_sample_containment.shape[1]} levels but "
            f"psd_key='{psd_key}' has {len(eps_arr)} levels. Pass the containment "
            f"array computed with the same psd_key (flat: thresholds, LISA_SNR: distances)."
        )
    if global_sample_containment.ndim == 2:
        eps_masked = np.where(global_sample_containment, eps_arr, np.inf)
        min_contained_val = np.min(eps_masked, axis=1)
        min_contained_val[min_contained_val == np.inf] = np.nan
    else:
        min_contained_val = np.where(
            global_sample_containment, eps_arr[0], np.nan
        )

    # Per-sample parameters across all files (with log10_m1 / log10_m2)
    param_data_dict = load_parameter_data(file_locations, section_name)

    total_samples = len(min_contained_val)
    if matching_indices is not None:
        eval_indices = np.asarray(matching_indices, dtype=int)
        eval_indices = eval_indices[eval_indices < total_samples]
    else:
        eval_indices = np.arange(total_samples)

    c_vals = min_contained_val[eval_indices]
    valid_mask = ~np.isnan(c_vals)

    all_unique_eps = np.sort(np.unique(eps_arr))
    if np.any(valid_mask):
        min_occ = np.min(c_vals[valid_mask])
        max_occ = np.max(c_vals[valid_mask])
        unique_eps = all_unique_eps[
            (all_unique_eps >= min_occ) & (all_unique_eps <= max_occ)
        ]
    else:
        unique_eps = all_unique_eps

    n_levels = len(unique_eps)
    cmap = plt.get_cmap(cmap_name, n_levels)
    norm = mcolors.BoundaryNorm(np.arange(-0.5, n_levels + 0.5, 1), n_levels)

    if psd_key == "flat":
        cbar_tick_labels = [format_sci_label(th) for th in unique_eps]
    else:
        cbar_tick_labels = [f"{th:g}" for th in unique_eps]

    has_failed_grid = (
        grid_a is not None
        and grid_e0 is not None
        and failed_mask is not None
        and np.any(failed_mask)
    )
    if has_failed_grid:
        if np.ndim(grid_a) == 1 and np.ndim(grid_e0) == 1:
            A_grid, E_grid = np.meshgrid(grid_a, grid_e0, indexing="ij")
        else:
            A_grid, E_grid = grid_a, grid_e0

    pm = None
    for p_i, (ax, (p_x, p_y)) in enumerate(zip(axes, subgrid_pairs[:2])):
        x_vals = param_data_dict[p_x][eval_indices]
        y_vals = param_data_dict[p_y][eval_indices]

        if isinstance(param_bin_sizes, dict):
            dx = param_bin_sizes.get(p_x, 0.1)
            dy = param_bin_sizes.get(p_y, 0.05)
        elif isinstance(param_bin_sizes, (list, tuple)):
            dx, dy = param_bin_sizes[0], param_bin_sizes[1]
        else:
            dx = dy = param_bin_sizes

        if p_x == "a":
            x_min, x_max = -1.0, 1.0
        else:
            x_min, x_max = np.min(x_vals), np.max(x_vals)
        y_min, y_max = np.min(y_vals), np.max(y_vals)

        x_edges = (
            np.arange(x_min, x_max + dx, dx)
            if x_max > x_min
            else np.array([x_min - dx / 2, x_min + dx / 2])
        )
        y_edges = (
            np.arange(y_min, y_max + dy, dy)
            if y_max > y_min
            else np.array([y_min - dy / 2, y_min + dy / 2])
        )

        stat, _, _, _ = binned_statistic_2d(
            x_vals[valid_mask],
            y_vals[valid_mask],
            c_vals[valid_mask],
            statistic=bin_statistic,
            bins=[x_edges, y_edges],
        )

        # Fill empty bins from their neighbours
        if np.any(np.isnan(stat)) and np.any(~np.isnan(stat)):
            while np.any(np.isnan(stat)):
                stat_no_nan = np.where(np.isnan(stat), -np.inf, stat)
                max_neighbors = maximum_filter(stat_no_nan, size=3, mode="nearest")
                fillable = np.isnan(stat) & (max_neighbors > -np.inf)
                if not np.any(fillable):
                    break
                stat[fillable] = max_neighbors[fillable]

        stat_flat = stat.ravel()
        nan_mask = np.isnan(stat_flat)
        stat_mapped_flat = np.full_like(stat_flat, np.nan)
        if np.any(~nan_mask):
            stat_mapped_flat[~nan_mask] = np.searchsorted(
                unique_eps, stat_flat[~nan_mask]
            )
        stat_mapped = stat_mapped_flat.reshape(stat.shape)

        pm = ax.pcolormesh(
            x_edges, y_edges, stat_mapped.T,
            cmap=cmap, norm=norm, shading="flat",
            rasterized=True,  # keeps the vector PDF small
        )

        if has_failed_grid and (p_x, p_y) in [("a", "e0"), ("e0", "a")]:
            x_grid = A_grid if p_x == "a" else E_grid
            y_grid = E_grid if p_x == "a" else A_grid
            with plt.rc_context({"hatch.color": "darkred", "hatch.linewidth": 0.5}):
                ax.contourf(
                    x_grid, y_grid, failed_mask.astype(int),
                    levels=[0.5, 1.5], hatches=["////"], colors="none", zorder=10,
                )

        if not (same_x and p_i == 0):
            ax.set_xlabel(get_param_label(p_x))
        ax.set_ylabel(get_param_label(p_y))
        if show_titles:
            ax.set_title(
                f"Binned containment ({get_param_label(p_x)} vs {get_param_label(p_y)})",
                pad=3,
            )
        if panel_labels and p_i < len(panel_labels):
            ax.text(0.03, 0.95, panel_labels[p_i], transform=ax.transAxes,
                    ha="left", va="top", zorder=11,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        ax.tick_params(which="both", top=True, right=True)
        if show_grid:
            ax.grid(True, linestyle=":", linewidth=0.3, alpha=0.5)

    if pm is not None:
        cbar = fig.colorbar(
            pm,
            ax=axes.tolist(),
            ticks=mticker.FixedLocator(np.arange(n_levels)),
            format=mticker.FixedFormatter(cbar_tick_labels),
            fraction=0.05,
            pad=0.02,
            aspect=50,  # thin bar spanning both panels
        )
        cbar.ax.minorticks_off()
        cbar.ax.tick_params(length=2)
        cbar.set_label(cbar_label)

    return fig, axes


### === 3. Validation statistics ===
def validation_stats_from_containment(combined_contained, eps_vals, confidence_levels):
    """Clopper-Pearson exact upper bounds on the breach rate for each eps level.

    combined_contained: (N_samples, n_eps) bool array, True = contained.
    """
    N_samples, n_eps = combined_contained.shape

    # Failure (X=1) means contained is False (uncontained mode)
    failures = np.sum(~combined_contained, axis=0)  # shape: (n_eps,)

    stats_records = []
    for e_idx in range(n_eps):
        k = failures[e_idx]
        N = N_samples
        row_data = {"eps_val": eps_vals[e_idx], "failures": k, "total_samples": N}

        for c in confidence_levels:
            # Clopper-Pearson exact upper bound using Beta distribution quantile
            # p_upper = BetaQuantile(C; k + 1, N - k)
            # Note: scipy's beta.ppf takes parameters (a, b, loc, scale)
            p_upper = beta.ppf(c, k + 1, N - k)
            row_data[f"p_upper_C_{c}"] = p_upper
            # Coverage percentage: 100 * (1 - p_upper) (as in validation_statistics.py)
            row_data[f"coverage_pct_C_{c}"] = 100 * (1 - p_upper)

        stats_records.append(row_data)

    return pd.DataFrame(stats_records)


def run_validation_per_region_cached(
    validation_mask,
    file_locations,
    section_name="validation",
    psd_keys=None,
    confidence_levels=None,
    chunk_size=5000,
    save_dir=OUTPUT_DIR,
    prefix="old_range",
):
    """Strict containment of the validation samples of each region separately, followed by
    the Clopper-Pearson statistics.

    Only the containment arrays are cached; the Clopper-Pearson statistics are
    recomputed from them, so changing the confidence levels needs no re-run.
    Returns (validation_containment_dict, validation_results_dict) keyed by region name.
    """
    if psd_keys is None:
        psd_keys = ["flat", "LISA_SNR"]
    if confidence_levels is None:
        confidence_levels = [0.95, 0.97, 0.99, 0.999, 0.9999, 0.99999]
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    validation_containment_dict = {}
    validation_results_dict = {}

    for loc in file_locations:
        region_name = Path(loc).stem.split("_")[-1]  # e.g. "region1"
        print(f"\n===== Running analysis for Region {region_name} =====")
        validation_path = save_dir / (
            f"{prefix}_validation_{files_tag([loc])}_{'-'.join(psd_keys)}"
            f"_mask{mask_hash(validation_mask)}.npz"
        )
        st_time = time.time()

        if validation_path.exists():
            print(f"Loading validation containment from {validation_path}")
            with np.load(validation_path, allow_pickle=False) as f:
                result_containment = {k: f[f"containment_{k}"] for k in psd_keys}
                eps_by_psd = {k: f[f"eps_{k}"] for k in psd_keys}
        else:
            result_containment, eps_by_psd = {}, {}
            for k in psd_keys:
                result_containment[k] = evaluate_all_eps_containment_strict(
                    sweep_res_loc=loc,
                    section_name=section_name,
                    global_merged_union_mask=validation_mask,
                    psd_key=k,
                    chunk_size=chunk_size,
                )
                # Threshold (flat) or distance (LISA) levels
                eps_by_psd[k] = load_eps_array(loc, k)
            save_dict = {}
            for k in psd_keys:
                save_dict[f"containment_{k}"] = result_containment[k]
                save_dict[f"eps_{k}"] = eps_by_psd[k]
            if can_write(validation_path, OVERWRITE):
                np.savez_compressed(validation_path, **save_dict)
                print(f"Saved validation containment to {validation_path}")
        print(f"Region {region_name} took {time.time() - st_time:.1f} seconds")

        validation_containment_dict[region_name] = result_containment
        validation_results_dict[region_name] = {
            k: validation_stats_from_containment(
                result_containment[k], eps_by_psd[k], confidence_levels
            )
            for k in psd_keys
        }

    return validation_containment_dict, validation_results_dict


### === Run ===
def main():
    # Check the input data are in place (generate what can be generated)
    ensure_inputs(sweep_files=True, failed_mask=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    # 1. Old mode set over the sweep mode list
    old_mask = get_old_mode_mask(sweep_res_locations[0])

    # Sample containment over all thresholds / distances (~3 min each, then cached)
    old_containment = {}
    for psd_key in PSD_KEYS:
        old_containment[psd_key], _ = load_or_compute_sample_containment(
            file_locations=sweep_res_locations,
            mode_mask=old_mask,
            psd_key=psd_key,
            section_name=section_name,
            chunk_size=CHUNK_SIZE,
        )

    # 2. Binned parameter space coverage (one 2x1 figure per PSD)
    # Load array back of failed parameter region for hatching (None -> no hatching)
    grid_a, grid_e0, failed_mask = load_failed_mask()
    for plot_psd_key in PSD_KEYS:
        fig, axes = plot_containment_binned_2x1(
            file_locations=sweep_res_locations,
            global_sample_containment=old_containment[plot_psd_key],
            param_bin_sizes=param_bin_sizes,
            subgrid_pairs=subgrid_pairs,
            psd_key=plot_psd_key,
            section_name=section_name,
            bin_statistic=bin_statistic,
            figsize=None,  # default (PRD_COL_W, 4.6), single column
            cmap_name="viridis",
            grid_a=grid_a,
            grid_e0=grid_e0,
            failed_mask=failed_mask,
            panel_labels=panel_labels_by_psd.get(plot_psd_key, ("(a)", "(b)")),
        )
        save_figure(fig, FIG_DIR / f"old_range_containment_binned_2x1_{plot_psd_key}.pdf", overwrite=OVERWRITE)  # dpi/bbox/pad from rcParams

    # 3. Validation statistics of the old mode set
    _, validation_results_dict = run_validation_per_region_cached(
        old_mask,
        sweep_res_locations,
        section_name=validation_section_name,
        psd_keys=validation_psd_keys,
        confidence_levels=validation_confidence_levels,
        chunk_size=CHUNK_SIZE,
    )
    for region_name, stats_by_psd in validation_results_dict.items():
        for psd_key, df in stats_by_psd.items():
            print(f"\n[{region_name}] {psd_key}")
            print(df.to_string(index=False))

    write_validation_report(
        validation_results_dict,
        VALIDATION_FILE,
        header_lines=(
            "Mode set: old modal range "
            f"({OLD_L_MIN} <= l <= {OLD_L_MAX}, {OLD_N_MIN} <= n <= {OLD_N_MAX}), "
            f"{int(np.sum(old_mask))} modes",
            f"Section: {validation_section_name}",
            f"Confidence levels: {validation_confidence_levels}",
        ),
        overwrite=OVERWRITE,
    )

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
