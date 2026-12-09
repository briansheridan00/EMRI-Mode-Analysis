### === Further plotting (appendix figures) ===
#   1. Parameter density over mode space: for every reference mode, the number of parameter
#      samples that select it (at any of the target thresholds (flat PSD) / luminosity
#      distances (LISA PSD)), shown as heatmaps over (l, m) and (l, n)
#      -> plot_mode_counts_summary_panel(). The counts are cached as .npz.
#   2. Effective SNR versus primary mass m1, coloured by a secondary parameter
#      -> plot_snr_vs_primary_mass().
#   3. Average retained mode number over theta, one line per power threshold
#      -> plot_mean_modes_vs_theta_multi_threshold().
#      Read directly from the sweep file(s); nothing is cached.
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/further_plotting.py

from pathlib import Path
import sys
import time

import h5py
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator, MultipleLocator
from scipy.stats import binned_statistic

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import can_write, csr_offsets, save_figure
from src.AnalysisCode.plotting_functions import PRD_COL_W, PRD_TEXT_W, apply_plot_style
from ParameterSweepAnalysis.config import EXPLORATORY_SECTION, FIGURES_ROOT, OUTPUT_ROOT, OVERWRITE, SWEEP_FILES
from ParameterSweepAnalysis.data_checks import ensure_inputs


### === Settings ===
sweep_res_locations = SWEEP_FILES  # new mode set results, one file per region (config.toml)
section_name = EXPLORATORY_SECTION

OUTPUT_DIR = OUTPUT_ROOT / "FurtherPlotting"
FIG_DIR = FIGURES_ROOT / "FurtherPlotting"
SHOW_PLOTS = True  # plt.show() at the end (figures are saved regardless)

# --- Parameter density over mode space ---
# The counts are computed (~2-3 min) only if counts_file is missing, or if RECOMPUTE_COUNTS.
RECOMPUTE_COUNTS = False
counts_file = OUTPUT_DIR / "paper_data_mode_parameter_counts.npz"
COUNTS_PSD_KEYS = ("flat", "LISA_SNR")
MIN_COUNT_THRESHOLD = 1e-5  # flat PSD: count thresholds >= this
MIN_COUNT_DISTANCE_GPC = 0.25  # LISA PSD: count distances >= this
# Parameter bounds (optional)
param_bounds = {
    #"m1": (0.0, 1e7),
}

# --- Effective SNR versus primary mass ---
snr_color_param = "p0"
# (min, max) per parameter; None on either side means no cut there
snr_bounds = {
    "a": (None, None),
    "e0": (None, None),
    "p0": (0, 35),
    "theta": (1.35, 1.85),
    "m1": (None, None),
    "m2": (None, None),
}
snr_dist_idx = 5  # Index 5 corresponds to d = 1.0 Gpc
snr_ylim = (1e-1, 1e3)  # Custom y-axis limits

# --- Average retained mode number over theta ---
# Sweep file(s) used, chosen by region name from sweep_res_locations (paper: region 5 only)
theta_modes_regions = ("region5",)
theta_bounds = {
    #"m1" : (0.0, 1e7),
    "e0": (0.0, 0.8),
    #"a": (0.75, 0.998),
    #"p0": (1.0, 32.0),
    #"theta": (1.39, 1.8),
}
theta_psd_key = "flat"
theta_n_bins = 35  # 18
theta_relative = True  # Normalized (0 to 1 peak)


### === 1. Parameter density over mode space: computation ===
def get_matching_indices(per_sample_group, bounds_dict):
    """Indices of samples in an HDF5 `per_sample` group whose parameters satisfy
    bounds_dict. Specs: (min, max) tuple, {"min": .., "max": ..}, {"val": .., "atol": ..},
    {"val": .., "log10_tol": ..} or a scalar (np.isclose). Empty/None -> all samples.
    """
    n_samples = len(per_sample_group["a"])
    if not bounds_dict:
        return np.arange(n_samples)

    match_mask = np.ones(n_samples, dtype=bool)
    for param_name, spec in bounds_dict.items():
        vals = per_sample_group[param_name][()]
        if isinstance(spec, (tuple, list)):
            low, high = spec
            match_mask &= (vals >= low) & (vals <= high)
        elif isinstance(spec, dict):
            if "val" in spec and "log10_tol" in spec:
                match_mask &= np.abs(np.log10(vals) - np.log10(spec["val"])) <= spec["log10_tol"]
            elif "val" in spec and "atol" in spec:
                match_mask &= np.abs(vals - spec["val"]) <= spec["atol"]
            else:
                if "min" in spec:
                    match_mask &= vals >= spec["min"]
                if "max" in spec:
                    match_mask &= vals <= spec["max"]
        else:
            match_mask &= np.isclose(vals, spec)
    return np.where(match_mask)[0]


def _extract_ranges_vectorized(disk_slice, rel_starts, valid_cnts, valid_rows):
    """Vectorized extraction of slices from disk_slice and mapping to sample_ids (0 Python loops)."""
    n_total = np.sum(valid_cnts)
    if n_total == 0:
        return np.empty(0, dtype=disk_slice.dtype), np.empty(0, dtype=np.int32)

    # 1. Expand sample IDs using np.repeat
    sample_ids = np.repeat(valid_rows, valid_cnts)

    # 2. Generate flat relative indices into disk_slice
    offsets = np.cumsum(valid_cnts)
    idx = np.ones(n_total, dtype=np.int64)
    idx[0] = rel_starts[0]
    if len(rel_starts) > 1:
        idx[offsets[:-1]] = rel_starts[1:] - (
            rel_starts[:-1] + valid_cnts[:-1] - 1
        )

    rel_indices = np.cumsum(idx)
    mode_ids = disk_slice[rel_indices]

    return mode_ids, sample_ids


def compute_mode_parameter_counts(
    file_locations,
    param_bounds=None,
    psd_keys=("flat", "LISA_SNR"),
    target_idxs_dict=None,
    section_name="exploratory",
    chunk_size=20000,
    verbose=True,
):
    """For every reference mode, count the parameter samples that select it in at
    least one of the target columns of any of the psd_keys.

    Faster version: per chunk, the (sample, mode) pairs are marked in a boolean
    (n_chunk_samples, n_modes) array and counted with np.count_nonzero, which replaces
    the old bit-packing + np.unique sort (~80% of the run time) with an O(n) scatter.
    Results are identical to the previous implementation.
    Memory per chunk is roughly chunk_size * n_modes bytes (~225 MB for 20000 x 11206).
    """
    # 1. Read metadata from first file
    with h5py.File(file_locations[0], "r") as f:
        num_total_modes = len(f["full_modes_reference"])

    mode_counts = np.zeros(num_total_modes, dtype=np.int64)
    total_samples_evaluated = 0

    # 2. Process file by file
    for loc in file_locations:
        t_file = time.time()
        with h5py.File(loc, "r") as f:
            sec_per_sample = f[section_name]["per_sample"]

            # Filter sample indices matching bounds
            matching_indices = get_matching_indices(sec_per_sample, param_bounds)
            n_matches = len(matching_indices)
            total_samples_evaluated += n_matches

            if n_matches == 0:
                continue

            # Pre-load per-sample counts and offsets for each PSD key
            psd_data = {}
            for psd_key in psd_keys:
                counts_key = f"selected_mode_number_{psd_key}"
                indices_key = f"selected_mode_indices_{psd_key}"

                if counts_key not in sec_per_sample:
                    continue

                counts = sec_per_sample[counts_key][()]  # (n_samples, n_cols)
                n_cols = counts.shape[1]

                if target_idxs_dict and psd_key in target_idxs_dict:
                    target_idxs = np.asarray(target_idxs_dict[psd_key])
                else:
                    target_idxs = np.arange(n_cols)

                if len(target_idxs) == 0:
                    continue

                flat_counts, offsets = csr_offsets(counts)

                psd_data[psd_key] = {
                    "flat_counts": flat_counts,
                    "offsets": offsets,
                    "indices_ds": sec_per_sample[indices_key],
                    "n_cols": n_cols,
                    "target_idxs": target_idxs,
                }

            if not psd_data:
                continue

            # Reusable (sample, mode) marker array for the chunks of this file
            seen = np.zeros((min(chunk_size, n_matches), num_total_modes), dtype=bool)

            # Process in sample chunks
            for start_i in range(0, n_matches, chunk_size):
                chunk_samples = matching_indices[start_i : start_i + chunk_size]
                n_chunk = len(chunk_samples)
                seen_chunk = seen[:n_chunk]
                seen_chunk[:] = False

                for data in psd_data.values():
                    # Map chunk samples to flattened (sample, column) positions
                    flat_positions = (
                        chunk_samples[:, None] * data["n_cols"] + data["target_idxs"][None, :]
                    )
                    starts = data["offsets"][flat_positions]
                    cnts = data["flat_counts"][flat_positions]

                    valid_rows, valid_cols = np.where(cnts > 0)
                    if len(valid_rows) == 0:
                        continue

                    valid_starts = starts[valid_rows, valid_cols]
                    valid_cnts = cnts[valid_rows, valid_cols]

                    # One contiguous read covering every needed range in this chunk
                    min_s = np.min(valid_starts)
                    max_e = np.max(valid_starts + valid_cnts)
                    disk_slice = data["indices_ds"][min_s:max_e]

                    modes, samples = _extract_ranges_vectorized(
                        disk_slice, valid_starts - min_s, valid_cnts, valid_rows
                    )

                    # Union over columns and PSD keys: duplicates simply re-set True
                    seen_chunk[samples, modes] = True

                mode_counts += np.count_nonzero(seen_chunk, axis=0)

        if verbose:
            print(f"  {Path(loc).name}: {n_matches:,} samples in {time.time() - t_file:.1f} s")

    return mode_counts, total_samples_evaluated


def load_or_compute_mode_counts(
    file_locations,
    counts_file=counts_file,
    recompute=False,
    param_bounds=None,
    psd_keys=("flat", "LISA_SNR"),
    min_threshold=1e-5,
    min_distance_gpc=0.25,
    section_name="exploratory",
):
    """Generate (or reload) the per-mode parameter counts.
    Returns (full_modes, mode_counts, total_eval_samples)."""
    # 1. Read metadata from first file
    with h5py.File(file_locations[0], "r") as f:
        full_modes = np.array(f["full_modes_reference"])
        thresholds = np.array(f["thresholds"])
        distances = np.array(f["snr_distances_gpc"])

    # 2. Define target threshold/distance indices
    target_idxs_dict = {
        "flat": np.where(thresholds >= min_threshold)[0],
        "LISA_SNR": np.where(distances >= min_distance_gpc)[0],
    }

    counts_file = Path(counts_file)
    if recompute or not counts_file.exists():
        # 3. Compute counts across all files
        st_counts = time.time()
        mode_counts, total_eval_samples = compute_mode_parameter_counts(
            file_locations=file_locations,
            param_bounds=param_bounds,
            psd_keys=psd_keys,
            target_idxs_dict=target_idxs_dict,
            section_name=section_name,
            chunk_size=20000,
        )
        print(f"Counts computed in {time.time() - st_counts:.1f} s")

        if can_write(counts_file, OVERWRITE):
            np.savez_compressed(
                counts_file,
                mode_counts=mode_counts,
                total_eval_samples=total_eval_samples,
            )
            print(f"Successfully saved to '{counts_file}'")
    else:
        # Reload previously computed arrays
        loaded_data = np.load(counts_file)
        mode_counts = loaded_data["mode_counts"]
        total_eval_samples = int(loaded_data["total_eval_samples"])
        print(f"Loaded {len(mode_counts)} mode counts from '{counts_file}'.")

    # 4. Summary Output
    print(f"Total Evaluated Samples: {total_eval_samples:,}")
    print(f"Modes with >0 parameters: {np.sum(mode_counts > 0)} / {len(full_modes)}")

    # Print top 5 most frequent modes [l, m, k, n]
    top_indices = np.argsort(mode_counts)[::-1][:5]
    for idx in top_indices:
        mode_lmkn = full_modes[idx]
        count = mode_counts[idx]
        pct = (count / total_eval_samples) * 100 if total_eval_samples > 0 else 0
        print(
            f"Mode (l={mode_lmkn[0]}, m={mode_lmkn[1]}, k={mode_lmkn[2]}, n={mode_lmkn[3]}): "
            f"{count} parameters ({pct:.2f}%)"
        )

    return full_modes, mode_counts, total_eval_samples


### === 1. Parameter density over mode space: plot ===
### Code for plotting the parameter space occurrences over modal space.
def plot_mode_counts_summary_panel(
    full_modes,
    mode_counts,
    total_samples=None,
    agg_func="max",
    log_scale=True,
    layout="column",
    figsize=None,
    height_ratios=(1.0, 1.3),
    cmap="viridis",
    exist_color="0.85",
    tick_steps=None,
):
    """Heatmaps of parameter counts per mode in (l, m) and (l, n) space with one shared
    colorbar, for a revtex4-2 article. Fonts come from rcParams.

    layout="column" stacks the panels (2x1, shared l axis) to fit a single column;
    layout="row" puts them side by side (1x2) for a full-width figure*.

    Parameters
    ----------
    full_modes : np.ndarray
        2D array of shape (N, 4) with columns [l, m, k, n].
    mode_counts : np.ndarray
        1D array of shape (N,) with parameter count for each reference mode.
    total_samples : int, optional
        Total evaluated parameter samples (printed, not drawn).
    layout : {"column", "row"}
        Panel arrangement (see above).
    figsize : tuple or None
        Defaults to (PRD_COL_W, 4.4) for "column" and (PRD_TEXT_W, 2.6) for "row".
    height_ratios : (float, float)
        Relative heights of the (l, m) and (l, n) panels for layout="column".
    agg_func : str, default "max"
        Aggregation across modes projected onto the same cell: "max" or "sum".
    log_scale : bool, default True
        Logarithmic colour scale (LogNorm) for the wide dynamic range of counts.
    exist_color : color
        Fill for modes that exist in the reference set but are never selected.
    tick_steps : (int, int, int) or None
        Major tick spacing for l, m and n. None picks integer spacings automatically.
    """
    full_modes = np.asarray(full_modes)
    mode_counts = np.asarray(mode_counts, dtype=float)

    if full_modes.ndim != 2 or full_modes.shape[1] != 4:
        raise ValueError("full_modes must be a 2D array of shape (N, 4)")
    if len(mode_counts) != len(full_modes):
        raise ValueError("mode_counts length must match full_modes length")

    l_vals = full_modes[:, 0].astype(int)
    m_vals = full_modes[:, 1].astype(int)
    n_vals = full_modes[:, 3].astype(int)

    l_min, l_max = int(l_vals.min()), int(l_vals.max())
    m_min, m_max = int(m_vals.min()), int(m_vals.max())
    n_min, n_max = int(n_vals.min()), int(n_vals.max())

    def build_grids(x_vals, y_vals, counts, x_min, x_max, y_min, y_max):
        """Existence grid (1 where a reference mode exists, NaN elsewhere) and
        active grid (aggregated counts > 0, NaN elsewhere)."""
        shape = (y_max - y_min + 1, x_max - x_min + 1)
        exist_counts = np.zeros(shape, dtype=float)
        active_grid = np.full(shape, np.nan, dtype=float)

        x_idx = x_vals - x_min
        y_idx = y_vals - y_min

        np.add.at(exist_counts, (y_idx, x_idx), 1)
        exist_mask = np.where(exist_counts > 0, 1.0, np.nan)

        active_pos = counts > 0
        if np.any(active_pos):
            act_x, act_y, act_vals = x_idx[active_pos], y_idx[active_pos], counts[active_pos]
            if agg_func == "max":
                temp = np.full(shape, -np.inf)
                np.maximum.at(temp, (act_y, act_x), act_vals)
                valid = temp > -np.inf
            elif agg_func == "sum":
                temp = np.zeros(shape, dtype=float)
                np.add.at(temp, (act_y, act_x), act_vals)
                valid = temp > 0
            else:
                raise ValueError("agg_func must be 'max' or 'sum'")
            active_grid[valid] = temp[valid]

        return exist_mask, active_grid

    exist_lm, active_lm = build_grids(l_vals, m_vals, mode_counts, l_min, l_max, m_min, m_max)
    exist_ln, active_ln = build_grids(l_vals, n_vals, mode_counts, l_min, l_max, n_min, n_max)

    # Shared colour scale from the aggregated values actually drawn
    drawn = np.concatenate([active_lm[np.isfinite(active_lm)], active_ln[np.isfinite(active_ln)]])
    c_min, c_max = (float(drawn.min()), float(drawn.max())) if drawn.size else (1.0, 1.0)
    if log_scale and c_max > c_min:
        norm = mcolors.LogNorm(vmin=max(1.0, c_min), vmax=c_max)
    else:
        norm = mcolors.Normalize(vmin=c_min, vmax=c_max)

    if layout == "column":
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=figsize or (PRD_COL_W, 4.4), sharex=True,
            gridspec_kw={"height_ratios": height_ratios}, constrained_layout=True,
        )
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.02)
    elif layout == "row":
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=figsize or (PRD_TEXT_W, 2.6), constrained_layout=True,
        )
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.04, hspace=0.0)
    else:
        raise ValueError("layout must be 'column' or 'row'")

    exist_cmap = mcolors.ListedColormap([exist_color])
    im = None

    def _locator(step):
        return MaxNLocator(nbins=6, integer=True) if step is None else MultipleLocator(step)

    steps = (None, None, None) if tick_steps is None else tick_steps

    def setup_panel(ax, exist_mask, active_grid, extent, ylabel, y_step):
        nonlocal im
        ax.imshow(np.ma.masked_invalid(exist_mask), origin="lower", cmap=exist_cmap,
                  interpolation="none", extent=extent, aspect="auto")
        if not np.all(np.isnan(active_grid)):
            im = ax.imshow(np.ma.masked_invalid(active_grid), origin="lower", cmap=cmap,
                           norm=norm, interpolation="none", extent=extent, aspect="auto")

        ax.set_xlabel(r"$l$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.xaxis.set_major_locator(_locator(steps[0]))
        ax.yaxis.set_major_locator(_locator(y_step))
        ax.tick_params(which="both", top=True, right=True)

    setup_panel(ax1, exist_lm, active_lm,
                [l_min - 0.5, l_max + 0.5, m_min - 0.5, m_max + 0.5], r"$m$", steps[1])
    setup_panel(ax2, exist_ln, active_ln,
                [l_min - 0.5, l_max + 0.5, n_min - 0.5, n_max + 0.5], r"$n$", steps[2])

    if layout == "column":
        ax1.set_xlabel("")  # shared l axis: label only the bottom panel
        ax1.tick_params(labelbottom=False)

    if im is not None:
        cbar = fig.colorbar(im, ax=[ax1, ax2], pad=0.02 if layout == "column" else 0.01,
                            fraction=0.05 if layout == "column" else 0.04,
                            aspect=40 if layout == "column" else 25)
        agg_label = "Max." if agg_func == "max" else "Total"
        cbar.set_label(f"{agg_label} parameter count")
        cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
        cbar.ax.tick_params(which="both", direction="in",
                            width=plt.rcParams["ytick.major.width"])

    if total_samples is not None:
        print(f"Counts out of {total_samples:,} parameter samples; "
              f"colour range [{c_min:g}, {c_max:g}].")

    return fig, (ax1, ax2)


### === 2. Effective SNR versus primary mass ===
PARAM_LABELS = {
    "a": r"$a$",
    "e0": r"$e_0$",
    "p0": r"$p_0$",
    "theta": r"$\theta$",
    "m1": r"$m_1\,[M_\odot]$",
    "m2": r"$m_2\,[M_\odot]$",
}


BOUND_PARAMS = ("a", "e0", "p0", "theta", "m1", "m2")


def _read_param(sec, name, loc):
    """Read a per-sample parameter, falling back to 10**log10_<name> if needed."""
    if name in sec:
        return sec[name][()]
    if f"log10_{name}" in sec:
        return 10 ** sec[f"log10_{name}"][()]
    raise KeyError(f"Neither '{name}' nor 'log10_{name}' found in {loc}")


def plot_snr_vs_primary_mass(
    file_locations,
    color_param="a",
    bounds=None,
    dist_idx=5,  # Default to index 5 (1.0 Gpc)
    section_name="exploratory",
    max_points=150000,
    random_seed=42,
    log_x=True,
    log_y=True,
    xlim=None,  # Optional tuple: (xmin, xmax)
    ylim=None,  # Optional tuple: (ymin, ymax)
    figsize=(PRD_COL_W, 0.75 * PRD_COL_W),
    cmap="viridis",
    marker_size=1.0,
    alpha=0.6,  # Scatter point transparency
):
    """Effective SNR vs. primary mass m1, coloured by a secondary parameter.
    Sized for a single revtex4-2 column; fonts come from rcParams.

    Parameters
    ----------
    file_locations : list of str or Path
        List of paths to HDF5 files.
    color_param : str, default "a"
        Dataset name in `per_sample` to color points by.
    bounds : dict or None
        Parameter cuts {name: (min, max)} for any of a, e0, p0, theta, m1, m2.
        Samples with values outside [min, max] are excluded; a None min or max is
        ignored, e.g. {"e0": (None, 0.5), "m1": (1e5, None)}. Applied before
        subsampling.
    dist_idx : int, default 5
        Column index in `effective_snr_value_over_dists` (0 to 8).
    max_points : int or None, default 150000
        Maximum points to plot. Subsamples randomly (seeded) if exceeded.
    marker_size : float
        Scatter marker area in pt^2.
    """
    bounds = {k: v for k, v in (bounds or {}).items() if v is not None}
    unknown = set(bounds) - set(BOUND_PARAMS)
    if unknown:
        raise KeyError(f"Unsupported bounds keys {sorted(unknown)}; use {BOUND_PARAMS}.")

    m1_list, snr_list, color_list = [], [], []
    distance_val = None
    n_read = 0

    # 1. Read data across all HDF5 files
    for loc in file_locations:
        with h5py.File(loc, "r") as f:
            sec = f[section_name]["per_sample"]

            m1_data = _read_param(sec, "m1", loc)

            if color_param not in sec:
                raise KeyError(f"Parameter '{color_param}' not found in 'per_sample'.")

            # Apply the parameter bounds (None min/max -> no cut on that side)
            keep = np.ones(len(m1_data), dtype=bool)
            for name, (lo, hi) in bounds.items():
                vals = m1_data if name == "m1" else _read_param(sec, name, loc)
                if lo is not None:
                    keep &= vals >= lo
                if hi is not None:
                    keep &= vals <= hi
            n_read += len(keep)

            m1_list.append(m1_data[keep])
            snr_list.append(sec["effective_snr_value_over_dists"][:, dist_idx][keep])
            color_list.append(sec[color_param][()][keep])

            if distance_val is None:
                if "SNR_distances" in f.attrs:
                    distance_val = f.attrs["SNR_distances"][dist_idx]
                elif "snr_distances_gpc" in f:
                    distance_val = f["snr_distances_gpc"][dist_idx]

    m1_all = np.concatenate(m1_list)
    snr_all = np.concatenate(snr_list)
    color_all = np.concatenate(color_list)
    total_pts = len(m1_all)
    if bounds:
        print(f"Bounds {bounds}: kept {total_pts:,} of {n_read:,} samples.")
    if total_pts == 0:
        raise ValueError("No samples satisfy the given bounds.")
    if distance_val is not None:
        print(f"Effective SNR at d = {distance_val:g} Gpc (dist_idx = {dist_idx}).")

    # 2. Subsample if necessary
    if max_points is not None and total_pts > max_points:
        idx = np.random.default_rng(random_seed).choice(total_pts, size=max_points, replace=False)
        m1_plot, snr_plot, color_plot = m1_all[idx], snr_all[idx], color_all[idx]
    else:
        m1_plot, snr_plot, color_plot = m1_all, snr_all, color_all
    print(f"Plotting {len(m1_plot):,} of {total_pts:,} samples.")

    # 3. Create plot
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)

    current_cmap = "viridis_r" if color_param == "p0" else cmap
    norm = LogNorm() if color_param == "p0" else None

    # Scatter WITHOUT alpha first so the colorbar stays fully opaque
    scatter = ax.scatter(
        m1_plot, snr_plot, c=color_plot, cmap=current_cmap, norm=norm,
        s=marker_size, edgecolors="none", rasterized=True,
    )

    cbar = fig.colorbar(scatter, ax=ax, pad=0.02, fraction=0.06, aspect=25)
    cbar.set_label(PARAM_LABELS.get(color_param, color_param))
    cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    cbar.ax.tick_params(which="both", direction="in",
                        width=plt.rcParams["ytick.major.width"])
    if color_param == "p0":
        p_min, p_max = color_plot.min(), color_plot.max()
        candidate_ticks = [1, 2, 3, 5, 10, 20, 35, 50, 100, 200]
        ticks = [t for t in candidate_ticks if p_min <= t <= p_max]
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([f"{t:g}" for t in ticks])
        cbar.ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())

    # Transparency on the points only, after the colorbar is built
    scatter.set_alpha(alpha)

    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_xlabel(PARAM_LABELS["m1"])
    dist_str = f" ($d = {distance_val:g}$ Gpc)" if distance_val is not None else ""
    ax.set_ylabel(rf"$\mathrm{{SNR}}_{{\mathrm{{eff}}}}$") #{dist_str}")
    ax.tick_params(which="both", top=True, right=True)
    ax.grid(True, which="major", ls=":", lw=0.4, alpha=0.5)

    return fig, ax


### === 3. Average retained mode number over theta ===
def plot_mean_modes_vs_theta_multi_threshold(
    file_locations,
    bounds_dict=None,
    section_name="exploratory",
    psd_key="flat",
    target_thresholds=None,
    x_param="theta",
    n_bins=50,
    relative=False,
    max_samples=100_000,
    random_seed=42,
    figsize=(PRD_COL_W, 0.75 * PRD_COL_W),
    cmap="viridis",
    linewidth=None,
    alpha=0.9,
    title=None,
    show_ref_line=True,
    pi_ticks=True,
):
    """Plots the mean number of selected modes vs x_param across multiple thresholds,
    filtered by bounds_dict. Styled for a single column of a revtex4-2 (PRD) article.

    Fonts, line widths and tick styling are inherited from the global rcParams set by
    apply_plot_style("prd"), so the figure should be included at its native width
    (``\\includegraphics[width=\\columnwidth]{...}``) to keep text at 9-10 pt.

    Parameters
    ----------
    relative : bool, default=False
        - False: Plots absolute mean mode counts.
        - True: Normalizes each threshold line by its peak value (Y / Y_max).
    n_bins : int or array-like
        Controls the resolution/chunking of the averaged line across x_param.
    target_thresholds : list or None
        Specific threshold values to plot. If None, plots all available thresholds.
    figsize : tuple
        Defaults to the PRD single-column width (3.375 in). Use PRD_TEXT_W for figure*.
    linewidth : float or None
        Line width of the threshold curves (defaults to rcParams["lines.linewidth"]).
    title : str or None
        Axes title. PRD figures normally carry this information in the caption,
        so no title is drawn by default.
    show_ref_line : bool
        Draw a dashed vertical reference line at x = pi/2.
    pi_ticks : bool
        If x_param is "theta", label x ticks in multiples of pi.
    """
    if isinstance(file_locations, (str, Path)):
        file_locations = [file_locations]
    if linewidth is None:
        linewidth = plt.rcParams["lines.linewidth"]

    # 1. Read thresholds from the first file
    with h5py.File(file_locations[0], "r") as f:
        all_thresholds = np.array(f["thresholds"])

    # Determine threshold indices to process
    if target_thresholds is None:
        threshold_indices = np.arange(len(all_thresholds))
        thresholds_to_plot = all_thresholds
    else:
        threshold_indices = []
        thresholds_to_plot = []
        for target_t in target_thresholds:
            idx = int(np.argmin(np.abs(all_thresholds - target_t)))
            threshold_indices.append(idx)
            thresholds_to_plot.append(all_thresholds[idx])
        threshold_indices = np.array(threshold_indices)
        thresholds_to_plot = np.array(thresholds_to_plot)

    # 2. Read mode numbers and x_param across files, applying the parameter bounds filter
    #    (per file; the concatenated order is the same as filtering after concatenation)
    all_counts = []
    all_x_vals = []

    for loc in file_locations:
        with h5py.File(loc, "r") as f:
            grp = f[section_name]["per_sample"]

            # Shape: (n_samples, n_thresholds)
            counts_ds = np.array(grp[f"selected_mode_number_{psd_key}"])
            if counts_ds.ndim == 1:
                counts_ds = counts_ds[:, np.newaxis]

            x_vals = grp[x_param][()]

            # 3. Apply parameter bounds filter
            matching_indices = get_matching_indices(grp, bounds_dict)
            all_counts.append(counts_ds[matching_indices, :])
            all_x_vals.append(x_vals[matching_indices])

    counts = np.vstack(all_counts)  # Shape: (N_total, n_thresholds)
    x_vals = np.concatenate(all_x_vals)

    total_samples = len(counts)
    if total_samples == 0:
        raise ValueError(
            "No parameter samples matched the specified bounds dictionary!"
        )

    # 4. Optional downsampling
    if total_samples > max_samples:
        rng = np.random.default_rng(random_seed)
        sub_indices = rng.choice(
            total_samples, size=max_samples, replace=False
        )
        sub_indices = np.sort(sub_indices)

        counts = counts[sub_indices, :]
        x_vals = x_vals[sub_indices]

    # 5. Set up colormap for thresholds
    norm = mcolors.LogNorm(
        vmin=np.min(thresholds_to_plot), vmax=np.max(thresholds_to_plot)
    )
    colormap = plt.get_cmap(cmap)

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    # Tighten constrained_layout padding for small column-width figures
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)

    # Plot lines for each selected threshold
    for th_idx, th_val in zip(threshold_indices, thresholds_to_plot):
        line_color = colormap(norm(th_val))
        counts_for_th = counts[:, th_idx]

        # Calculate binned mean across x_param intervals
        mean_stat, bin_edges, _ = binned_statistic(
            x_vals, counts_for_th, statistic="mean", bins=n_bins
        )
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        # Mask out empty bins
        valid_bins = ~np.isnan(mean_stat)
        valid_centers = bin_centers[valid_bins]
        valid_means = mean_stat[valid_bins]

        # Apply relative scaling toggle
        if relative and len(valid_means) > 0:
            peak_val = np.max(valid_means)
            if peak_val > 0:
                valid_means = valid_means / peak_val

        ax.plot(
            valid_centers,
            valid_means,
            color=line_color,
            linewidth=linewidth,
            alpha=alpha,
        )

    # Vertical reference line at pi / 2 (spans the full axis height)
    if show_ref_line:
        ax.axvline(
            np.pi / 2.0,
            color="0.15",
            linestyle="--",
            linewidth=0.8,
            label=r"$\theta = \pi / 2$",
            zorder=5,
        )
        ax.legend(loc="best", frameon=True, framealpha=0.9,
                  edgecolor="none", handlelength=1.6, borderaxespad=0.3)

    # Colorbar for thresholds
    sm = cm.ScalarMappable(cmap=colormap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.06, aspect=25)
    cbar.set_label(r"$\kappa$")
    cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    cbar.ax.tick_params(which="both", direction="in",
                        width=plt.rcParams["xtick.major.width"])

    # Axis labels
    if x_param == "theta":
        ax.set_xlabel(r"$\theta$")
        if pi_ticks:
            ax.set_xticks(np.linspace(0.0, np.pi, 5))
            ax.set_xticklabels(
                [r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"]
            )
            ax.set_xlim(0.0, np.pi) #ax.set_xlim(np.min(x_vals), np.max(x_vals))
    else:
        ax.set_xlabel(rf"${x_param}$")

    ax.set_ylabel(
        r"Normalized mean mode count" if relative else r"Mean mode count"
    )
    if relative:
        ax.set_ylim(top=1.02)

    ax.tick_params(which="both", top=True, right=True)
    ax.minorticks_on()
    if x_param == "theta" and pi_ticks:
        ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(np.pi / 16))

    if title is not None:
        ax.set_title(title)

    return fig, ax


### === Run ===
def main():
    # Check the input data are in place (generate what can be generated)
    ensure_inputs(sweep_files=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    # 1. Parameter density over mode space
    full_modes, mode_counts, total_eval_samples = load_or_compute_mode_counts(
        sweep_res_locations,
        counts_file=counts_file,
        recompute=RECOMPUTE_COUNTS,
        param_bounds=param_bounds,
        psd_keys=COUNTS_PSD_KEYS,
        min_threshold=MIN_COUNT_THRESHOLD,
        min_distance_gpc=MIN_COUNT_DISTANCE_GPC,
        section_name=section_name,
    )

    fig, (ax_lm, ax_ln) = plot_mode_counts_summary_panel(
        full_modes=full_modes,
        mode_counts=mode_counts,
        total_samples=total_eval_samples,
        agg_func="max",
        log_scale=True,
        layout="column",     # 2x1 stacked to fit a single PRD column ("row" for 1x2 figure*)
    )

    # l axis on both panels: ticks from 2 to 24 inclusive
    for ax in (ax_lm, ax_ln):
        ax.set_xticks(np.arange(2, 25, 2))

    # m axis: ticks from 0 to 24 inclusive
    ax_lm.set_yticks(np.arange(0, 25, 4))

    # n axis: limits -200 to 200, ticks every 50 (includes 0)
    ax_ln.set_yticks(np.arange(-200, 201, 50))
    ax_ln.set_ylim(-200, 200)

    # Saved after the axes are adjusted
    save_figure(fig, FIG_DIR / "mode_parameter_counts_lm_ln.pdf", overwrite=OVERWRITE)  # dpi/bbox/pad from rcParams

    # 2. Effective SNR versus primary mass
    fig, ax = plot_snr_vs_primary_mass(
        file_locations=sweep_res_locations,
        color_param=snr_color_param,
        bounds=snr_bounds,
        dist_idx=snr_dist_idx,
        section_name=section_name,
        ylim=snr_ylim,
    )
    save_figure(fig, FIG_DIR / "effective_snr_vs_m1.pdf", overwrite=OVERWRITE)  # dpi/bbox/pad from rcParams

    # 3. Average retained mode number over theta (selected region file(s) only)
    theta_files = [
        loc for loc in sweep_res_locations
        if any(Path(loc).stem.endswith(region) for region in theta_modes_regions)
    ]
    if not theta_files:
        raise FileNotFoundError(
            f"No sweep file for regions {theta_modes_regions} in sweep_res_locations "
            "([new_mode_set_results] sweep_files in config.toml)."
        )
    fig, ax = plot_mean_modes_vs_theta_multi_threshold(
        file_locations=theta_files,
        bounds_dict=theta_bounds,
        section_name=section_name,
        psd_key=theta_psd_key,
        relative=theta_relative,
        n_bins=theta_n_bins,
        # figsize defaults to (PRD_COL_W, 0.75 * PRD_COL_W) for a single PRD column
    )
    save_figure(fig, FIG_DIR / "mean_modes_vs_theta.pdf", overwrite=OVERWRITE)  # dpi/bbox/pad from rcParams

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
