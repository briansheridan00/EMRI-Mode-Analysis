### === Mode occurrence and parameter coverage: plots ===
# Plots built from the data computed in occurrence_coverage_computation.py:
#   * plot_mode_occurrence_2x2(): union of selected modes in (l, m) and (l, n), coloured by
#     the largest power threshold (flat PSD, top) / distance (LISA PSD, bottom) selecting them.
#     The old mode range (l <= 10, 0 <= m <= l / |n| <= 55) is outlined in red (OLD_MODE_BOX).
#   * plot_param_coverage_2x2(): binned minimum threshold/distance at which samples are
#     contained in the containment modes, over parameter pairs, with an optional inset zoom.
#   * plot_mode_containment_comparison_2x3(): contained / not contained samples at one
#     threshold/distance level, scattered over (a, e0), (a, p0) and (a, log10 m1).
# Any missing data cache is computed first (this can take several minutes per cache).
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/plotting_occurrences_coverage.py

from pathlib import Path
import sys

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.ndimage import maximum_filter
from scipy.stats import binned_statistic_2d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import is_lisa_key, load_eps_array, load_parameter_data, save_figure
from src.AnalysisCode.plotting_functions import (
    PRD_TEXT_W,
    add_panel_label,
    apply_plot_style,
    format_sci_label,
    get_param_label,
    sampled_cmap,
)
from ParameterSweepAnalysis.occurrence_coverage_computation import (
    NEW_MODE_SET_MASK_FILE,
    NEW_MODE_SET_MODES_FILE,
    load_containment_modes_mask,
    load_failed_mask,
    load_or_compute_mode_data,
    load_or_compute_sample_containment,
    save_dir,
    section_name,
    sweep_res_locations,
)
from ParameterSweepAnalysis.config import FIGURES_ROOT, OVERWRITE
from ParameterSweepAnalysis.data_checks import ensure_inputs


### === Settings ===
FIG_DIR = FIGURES_ROOT / "OccurrenceCoverage"
SHOW_PLOTS = True  # plt.show() at the end (figures are saved regardless)

param_bin_sizes = {
    "a": 0.025,
    "p0": 0.05,
    "e0": 0.025,
    "log10_m1": 0.025,
    "log10_m2": 0.05,
}

# Old mode range outlined (solid red) on the mode occurrence plot (same range as old_mode_set.py):
#   (l, m) panels: l_min <= l <= l_max and 0 <= m <= l
#   (l, n) panels: l_min <= l <= l_max and n_min <= n <= n_max
# None -> no outline.
OLD_MODE_BOX = {"l_min": 2, "l_max": 10, "n_min": -55, "n_max": 55}
OLD_MODE_BOX_STYLE = dict(colors="red", linewidths=1.0, zorder=6)

# Mode containment 2x3 scatter: threshold/distance level index per PSD
level_idx_flat = 2  # e.g., level 0 for flat PSD
level_idx_lisa = 2  # e.g., level 0 for LISA_SNR distance array

# Regions shown in the 2x3 scatter, as indices into sweep_res_locations:
#   "all" -> all regions, an int -> one region (0 = region 1), a list -> those regions
scatter_region_idx = 0


def resolve_scatter_files(region_idx, file_locations=sweep_res_locations):
    """Region files for the 2x3 scatter from "all", a single index, or a list of indices."""
    if isinstance(region_idx, str):
        if region_idx != "all":
            raise ValueError(f"scatter_region_idx must be 'all', an int or a list, got '{region_idx}'.")
        return list(file_locations)
    if isinstance(region_idx, (int, np.integer)):
        region_idx = [region_idx]
    return [file_locations[i] for i in region_idx]


scatter_file_locations = resolve_scatter_files(scatter_region_idx)


### === Shared helpers ===
def eps_tick_labels(vals, psd_key):
    """Colorbar tick labels: scientific for flat thresholds, plain for LISA distances."""
    if psd_key == "flat":
        return [format_sci_label(v) for v in vals]
    return [f"{v:g}" if isinstance(v, (int, float, np.number)) else str(v) for v in vals]


### ==========================================================
### 2X2 MODE OCCURRENCE: top row = flat, bottom row = LISA
### columns = (l, m) and (l, n)
### ==========================================================
def _common_mode_grid(mode_dicts, xlim, ylim, extended_modes=None):
    """Union of l, m, n values over both PSDs (+ xlim/ylim ranges and extended modes),
    so the flat and LISA panels share identical axes."""
    l_vals = np.arange(xlim[0], xlim[1] + 1)
    n_vals = np.arange(ylim[0], ylim[1] + 1)
    m_vals = np.array([], dtype=int)
    for d in mode_dicts:
        l_vals = np.union1d(l_vals, d["l_vals"])
        m_vals = np.union1d(m_vals, d["m_vals"])
        n_vals = np.union1d(n_vals, d["n_vals"])
    if extended_modes is not None and len(extended_modes) > 0:
        l_vals = np.union1d(l_vals, extended_modes[:, 0])
        m_vals = np.union1d(m_vals, extended_modes[:, 1])
        n_vals = np.union1d(n_vals, extended_modes[:, 3])
    return l_vals.astype(int), m_vals.astype(int), n_vals.astype(int)


def _outline_cells(ax, cell_mask, **line_kw):
    """Draw the outer boundary of the True cells of cell_mask (rows = y index, cols = x
    index; cell (i, j) spans [j - 0.5, j + 0.5] x [i - 0.5, i + 0.5]) as line segments,
    so any region (box or staircase) is outlined exactly along the cell edges."""
    mask = np.pad(np.asarray(cell_mask, dtype=bool), 1)
    segments = []
    for i, j in zip(*np.nonzero(mask)):
        y, x = i - 1, j - 1  # undo the padding
        if not mask[i - 1, j]:
            segments.append([(x - 0.5, y - 0.5), (x + 0.5, y - 0.5)])  # bottom
        if not mask[i + 1, j]:
            segments.append([(x - 0.5, y + 0.5), (x + 0.5, y + 0.5)])  # top
        if not mask[i, j - 1]:
            segments.append([(x - 0.5, y - 0.5), (x - 0.5, y + 0.5)])  # left
        if not mask[i, j + 1]:
            segments.append([(x + 0.5, y - 0.5), (x + 0.5, y + 0.5)])  # right
    if segments:
        ax.add_collection(LineCollection(segments, capstyle="projecting", **line_kw))


def _remap_to_grid(base_map, rows_base, cols_base, rows_new, cols_new):
    """Places base_map (indexed by rows_base x cols_base) into a larger sorted grid."""
    out = np.zeros((len(rows_new), len(cols_new)), dtype=int)
    r_idx = np.searchsorted(rows_new, np.asarray(rows_base).astype(int))
    c_idx = np.searchsorted(cols_new, np.asarray(cols_base).astype(int))
    out[np.ix_(r_idx, c_idx)] = base_map
    return out


def _overlay_extended_hatch(ax, occ_map, ext_rows, ext_cols, rows, cols, hatch="xxx"):
    """Cross-hatches cells that are extended modes but absent from the occurrence map."""
    ext = np.zeros(occ_map.shape, dtype=bool)
    ext[np.searchsorted(rows, ext_rows), np.searchsorted(cols, ext_cols)] = True
    ext_only = ext & (occ_map == 0)
    if np.any(ext_only):
        ax.contourf(
            np.arange(ext_only.shape[1]),
            np.arange(ext_only.shape[0]),
            ext_only.astype(int),
            levels=[0.5, 1.5],
            hatches=[hatch],
            colors="none",
            extend="neither",
            zorder=2.5,
        )


def _l_tick_positions(l_vals):
    """Tick indices that always label both the first (e.g. l=2) and last (e.g. l=24) l."""
    span = len(l_vals) - 1
    divs = [d for d in range(1, span + 1) if span % d == 0 and 5 <= span // d + 1 <= 12]
    if divs:
        return np.arange(0, len(l_vals), divs[0])
    l_step = max(1, int(np.ceil(span / 10)))
    l_ticks = np.arange(0, max(span, 1), l_step)
    if span - l_ticks[-1] < l_step / 2:
        l_ticks = l_ticks[:-1]
    return np.append(l_ticks, span)


def plot_mode_occurrence_2x2(
    mode_data_flat,
    mode_data_LISA,
    psd_keys=("flat", "LISA_SNR"),
    extended_modes=None,  # raw (K, 4) array of [l, m, k, n]
    xlim=(2, 24),
    ylim=(-200, 200),
    n_tick_spacing=50,
    n_grid_spacing=25,
    panel_labels=("(a)", "(b)", "(c)", "(d)"),  # row-major: TL, TR, BL, BR
    figsize=None,  # defaults to (PRD_TEXT_W, 5.4)
    cmap_name="viridis",
    old_mode_box=None,  # e.g. OLD_MODE_BOX: outline the old mode range in solid red
    old_mode_box_style=None,  # LineCollection keywords (default OLD_MODE_BOX_STYLE)
):
    """2x2 mode occurrence grid.

    - Top row: flat PSD, (l, m) and (l, n).
    - Bottom row: LISA PSD, (l, m) and (l, n).
    Each row has its own colorbar (power thresholds for flat, distances for LISA).
    Panels are labelled (a)-(d), left to right, top to bottom.
    With old_mode_box = {"l_min", "l_max", "n_min", "n_max"}, the old mode range is outlined:
    l_min <= l <= l_max with 0 <= m <= l in (l, m), and n_min <= n <= n_max in (l, n).
    Returns (fig, axes).
    """
    mode_dicts = [mode_data_flat, mode_data_LISA]
    if extended_modes is not None and len(extended_modes) > 0:
        extended_modes = np.asarray(extended_modes).astype(int)
    else:
        extended_modes = None

    l_vals, m_vals, n_vals = _common_mode_grid(mode_dicts, xlim, ylim, extended_modes)
    extent_lm = [-0.5, len(l_vals) - 0.5, -0.5, len(m_vals) - 0.5]
    extent_ln = [-0.5, len(l_vals) - 0.5, -0.5, len(n_vals) - 0.5]

    l_ticks = _l_tick_positions(l_vals)
    m_step = max(1, len(m_vals) // 6)
    m_ticks = np.arange(0, len(m_vals), m_step)
    n_tick_vals = np.arange(ylim[0], ylim[1] + 1)
    n_tick_vals = n_tick_vals[(n_tick_vals % n_tick_spacing == 0) & np.isin(n_tick_vals, n_vals)]
    n_grid_vals = n_vals[n_vals % n_grid_spacing == 0]
    n_to_idx = {v: i for i, v in enumerate(n_vals)}

    if figsize is None:
        figsize = (PRD_TEXT_W, 5.4)
    fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=True, sharex=True)
    grid_kw = dict(colors="0.35", linewidths=0.3, alpha=0.65, zorder=2)

    for r, (data, psd_key) in enumerate(zip(mode_dicts, psd_keys)):
        ax_lm, ax_ln = axes[r]
        n_thr = int(data["n_thresholds"])
        sorted_eps = np.asarray(data["sorted_eps"])

        # 0 = N/A (white), 1 = never selected (grey), 2.. = threshold/distance levels
        if n_thr > 1:
            level_colors = [plt.get_cmap(cmap_name)(v) for v in np.linspace(0.0, 1.0, n_thr)]
        else:
            level_colors = [plt.get_cmap(cmap_name)(0.5)]
        cmap = ListedColormap(["#ffffff", "#8c8c8c"] + level_colors)
        norm = BoundaryNorm(np.arange(-0.5, n_thr + 2.5, 1), cmap.N)

        lm_map = _remap_to_grid(data["lm_map"], data["m_vals"], data["l_vals"], m_vals, l_vals)
        ln_map = _remap_to_grid(data["ln_map"], data["n_vals"], data["l_vals"], n_vals, l_vals)

        imshow_kw = dict(origin="lower", cmap=cmap, norm=norm, aspect="auto", interpolation="none")
        ax_lm.imshow(lm_map, extent=extent_lm, **imshow_kw)
        im = ax_ln.imshow(ln_map, extent=extent_ln, **imshow_kw)

        if extended_modes is not None:
            _overlay_extended_hatch(ax_lm, lm_map, extended_modes[:, 1], extended_modes[:, 0], m_vals, l_vals)
            _overlay_extended_hatch(ax_ln, ln_map, extended_modes[:, 3], extended_modes[:, 0], n_vals, l_vals)

        # Old mode range outline (on top of the cells and grid lines)
        if old_mode_box is not None:
            box_kw = old_mode_box_style if old_mode_box_style is not None else OLD_MODE_BOX_STYLE
            l_in = (l_vals >= old_mode_box["l_min"]) & (l_vals <= old_mode_box["l_max"])
            old_lm = l_in[None, :] & (m_vals[:, None] >= 0) & (m_vals[:, None] <= l_vals[None, :])
            old_ln = l_in[None, :] & (n_vals[:, None] >= old_mode_box["n_min"]) & (n_vals[:, None] <= old_mode_box["n_max"])
            _outline_cells(ax_lm, old_lm, **box_kw)
            _outline_cells(ax_ln, old_ln, **box_kw)

        # Cell grid lines (cell boundaries at index +/- 0.5)
        ax_lm.vlines(np.arange(-0.5, len(l_vals)), extent_lm[2], extent_lm[3], **grid_kw)
        ax_lm.hlines(np.arange(-0.5, len(m_vals)), extent_lm[0], extent_lm[1], **grid_kw)
        ax_ln.vlines(np.arange(-0.5, len(l_vals)), extent_ln[2], extent_ln[3], **grid_kw)
        ax_ln.hlines([n_to_idx[v] for v in n_grid_vals], extent_ln[0], extent_ln[1], **grid_kw)

        # Axes, ticks, limits
        ax_lm.set_yticks(m_ticks)
        ax_lm.set_yticklabels(m_vals[m_ticks])
        ax_lm.set_ylabel(r"$m$")
        ax_lm.set_ylim(extent_lm[2], extent_lm[3])

        ax_ln.set_yticks([n_to_idx[v] for v in n_tick_vals])
        ax_ln.set_yticklabels(n_tick_vals)
        ax_ln.set_ylabel(r"$n$")
        ax_ln.set_ylim(extent_ln[2], extent_ln[3])

        for ax in (ax_lm, ax_ln):
            ax.set_xticks(l_ticks)
            ax.set_xticklabels(l_vals[l_ticks])
            ax.set_xlim(extent_lm[0], extent_lm[1])
            if r == 1:
                ax.set_xlabel(r"$l$")

        if panel_labels is not None:
            add_panel_label(ax_lm, panel_labels[2 * r])
            add_panel_label(ax_ln, panel_labels[2 * r + 1])

        # Per-row colorbar
        cbar = fig.colorbar(
            im,
            ax=axes[r, :].tolist(),
            ticks=np.arange(n_thr + 2),
            fraction=0.04,
            pad=0.015,
            aspect=25,
        )
        cbar.ax.tick_params(labelsize=8, width=0.5, length=2)
        cbar.set_ticklabels(["N/A", "Never"] + eps_tick_labels(sorted_eps, psd_key))
        cbar.set_label(
            r"$d^{\min}_L$ (Gpc)" if is_lisa_key(psd_key) else r"$\kappa$"
        )

    return fig, axes


### ==========================================================
### 2X2 BINNED PARAMETER SPACE COVERAGE: top row = flat, bottom row = LISA
### columns = subgrid_pairs, e.g. (a, e0) and (a, log10_m1)
### Optional inset zoom on the (a, e0) panels.
### ==========================================================
def _read_eps_array(file_location, psd_key):
    """Threshold (flat) or distance (LISA) levels, plus the matching colorbar label."""
    eps_arr = load_eps_array(file_location, psd_key)
    if is_lisa_key(psd_key):
        return eps_arr, "Min. sufficient distance (Gpc)"
    return eps_arr, "Min. sufficient threshold"


def _min_contained_values(global_sample_containment, eps_arr):
    """Smallest eps level at which each sample is contained (NaN if never contained)."""
    containment = np.asarray(global_sample_containment)
    if containment.ndim == 2:
        eps_masked = np.where(containment, eps_arr, np.inf)
        vals = np.min(eps_masked, axis=1)
        vals[vals == np.inf] = np.nan
        return vals
    return np.where(containment, eps_arr[0], np.nan)


def _bin_sizes_for(p_x, p_y, param_bin_sizes):
    if isinstance(param_bin_sizes, dict):
        return param_bin_sizes.get(p_x, 0.1), param_bin_sizes.get(p_y, 0.05)
    if isinstance(param_bin_sizes, (list, tuple)):
        return param_bin_sizes[0], param_bin_sizes[1]
    return param_bin_sizes, param_bin_sizes


def _bin_edges(vals, d, p_name):
    if p_name == "a":
        n_bins = int(round(2.0 / d))
        return np.linspace(-1.0, 1.0, n_bins + 1)  # exact edges, no float drift from arange
    v_min, v_max = np.min(vals), np.max(vals)
    if v_max > v_min:
        return np.arange(v_min, v_max + d, d)
    return np.array([v_min - d / 2, v_min + d / 2])


def _range_edges(lo, hi, d):
    """Bin edges spanning exactly [lo, hi] with bin width as close to d as possible."""
    n_bins = max(1, int(round((hi - lo) / d)))
    return np.linspace(lo, hi, n_bins + 1)


def _auto_inset_ticks(lo, hi, d, max_ticks=4, nice_mantissas=(1, 2, 2.5, 5)):
    """Tick positions for a zoomed axis, built from its range and bin size.

    The tick step is the smallest "nice" value (1, 2, 2.5 or 5 x 10^n) that is a
    whole number of bins and gives between 2 and max_ticks ticks. Ticks start at
    `lo`, so they sit on bin edges (inset bins are lo + i*d). If no such step
    exists, falls back to matplotlib's MaxNLocator within [lo, hi].
    """
    n_bins = max(1, int(round((hi - lo) / d)))
    for k in range(1, n_bins + 1):
        step = k * d
        mantissa = step / 10 ** np.floor(np.log10(step))
        if not np.any(np.isclose(mantissa, nice_mantissas, rtol=1e-6)):
            continue
        ticks = lo + step * np.arange(int(np.floor((hi - lo) / step + 1e-9)) + 1)
        if 2 <= len(ticks) <= max_ticks:
            return np.round(ticks, 10)
    ticks = mticker.MaxNLocator(nbins=max(1, max_ticks - 1)).tick_values(lo, hi)
    return ticks[(ticks >= lo - 1e-12) & (ticks <= hi + 1e-12)]


def _fmt_min_digits(v, pos=None):
    """Only the digits needed, at least one decimal (-1.0, -0.75, -0.5, 0.0, ...)."""
    s = f"{v:.2f}".rstrip("0")
    s = s + "0" if s.endswith(".") else s
    return "0.0" if s in ("-0.0", "-0.") else s


def _binned_level_map(x_vals, y_vals, c_vals, x_edges, y_edges, unique_eps, bin_statistic):
    """Bins c_vals over (x, y), fills empty bins from neighbours (max), and maps the
    eps values to discrete level indices for the colormap."""
    valid = ~np.isnan(c_vals)
    stat, _, _, _ = binned_statistic_2d(
        x_vals[valid], y_vals[valid], c_vals[valid],
        statistic=bin_statistic, bins=[x_edges, y_edges],
    )

    if np.any(np.isnan(stat)) and np.any(~np.isnan(stat)):
        while np.any(np.isnan(stat)):
            stat_no_nan = np.where(np.isnan(stat), -np.inf, stat)
            max_neighbors = maximum_filter(stat_no_nan, size=3, mode="nearest")
            fillable = np.isnan(stat) & (max_neighbors > -np.inf)
            if not np.any(fillable):
                break
            stat[fillable] = max_neighbors[fillable]

    stat_mapped = np.full_like(stat, np.nan)
    ok = ~np.isnan(stat)
    stat_mapped[ok] = np.searchsorted(unique_eps, stat[ok])
    return stat_mapped


def _pcolor_levels(ax, x_edges, y_edges, stat_mapped, cmap, norm):
    return ax.pcolormesh(
        x_edges, y_edges, stat_mapped.T,
        cmap=cmap, norm=norm, shading="flat",
        edgecolors="none", linewidth=0, antialiased=False, rasterized=True,
    )


def _overlay_failed_hatch(ax, p_x, p_y, failed_grid):
    """p0 solver failure region hatching, only on (a, e0) / (e0, a) panels."""
    if failed_grid is None or (p_x, p_y) not in [("a", "e0"), ("e0", "a")]:
        return
    A_grid, E_grid, failed_mask = failed_grid
    x_grid = A_grid if p_x == "a" else E_grid
    y_grid = E_grid if p_x == "a" else A_grid
    with plt.rc_context({"hatch.color": "darkred", "hatch.linewidth": 0.75}):
        ax.contourf(
            x_grid, y_grid, failed_mask.astype(int),
            levels=[0.5, 1.5], hatches=["///"], colors="none", zorder=10,
        )


def _draw_binned_coverage_panel(
    ax, x_vals, y_vals, c_vals, unique_eps, p_x, p_y,
    param_bin_sizes, bin_statistic, cmap, norm, failed_grid=None,
):
    dx, dy = _bin_sizes_for(p_x, p_y, param_bin_sizes)
    x_edges = _bin_edges(x_vals, dx, p_x)
    y_edges = _bin_edges(y_vals, dy, p_y)

    stat_mapped = _binned_level_map(x_vals, y_vals, c_vals, x_edges, y_edges, unique_eps, bin_statistic)
    pm = _pcolor_levels(ax, x_edges, y_edges, stat_mapped, cmap, norm)
    _overlay_failed_hatch(ax, p_x, p_y, failed_grid)

    # Ticks / limits
    if p_x == "a":
        ax.set_xticks(np.arange(-1.0, 1.0 + 1e-9, 0.25))
    e0_ticks = np.round(np.arange(0.0, 0.8 + 1e-9, 0.1), 2)
    if p_x == "e0":
        ax.set_xticks(e0_ticks)
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, 0.0), max(hi, 0.8))
    if p_y == "e0":
        ax.set_yticks(e0_ticks)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0.0), max(hi, 0.8))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_min_digits))
    ax.grid(True, linestyle="--", alpha=0.4)
    return pm


def _draw_inset_zoom(
    ax, x_vals, y_vals, c_vals, unique_eps, p_x, p_y,
    zoom_xlim, zoom_ylim, inset_bounds, inset_bin_sizes,
    bin_statistic, cmap, norm, failed_grid=None,
    xticks="auto", yticks="auto", max_ticks=4,
    tick_sides=("top", "right"), tick_fontsize=6, tick_color="white",
):
    """Inset axes (placed in data coords of `ax` over `inset_bounds` =
    (x0, x1, y0, y1)) showing a finer re-binning of the region zoom_xlim x zoom_ylim."""
    x0, x1, y0, y1 = inset_bounds
    axins = ax.inset_axes([x0, y0, x1 - x0, y1 - y0], transform=ax.transData, zorder=15)

    # Re-bin only the zoom region at the (finer) inset resolution
    dx, dy = _bin_sizes_for(p_x, p_y, inset_bin_sizes)
    x_edges = _range_edges(*zoom_xlim, dx)
    y_edges = _range_edges(*zoom_ylim, dy)
    in_zoom = (
        (x_vals >= zoom_xlim[0]) & (x_vals <= zoom_xlim[1])
        & (y_vals >= zoom_ylim[0]) & (y_vals <= zoom_ylim[1])
    )
    stat_mapped = _binned_level_map(
        x_vals[in_zoom], y_vals[in_zoom], c_vals[in_zoom],
        x_edges, y_edges, unique_eps, bin_statistic,
    )
    _pcolor_levels(axins, x_edges, y_edges, stat_mapped, cmap, norm)
    _overlay_failed_hatch(axins, p_x, p_y, failed_grid)

    axins.set_xlim(*zoom_xlim)
    axins.set_ylim(*zoom_ylim)

    # Ticks: "auto" derives them from the zoom range + inset bin size, a list sets
    # them explicitly, None leaves matplotlib's default locator
    if isinstance(xticks, str) and xticks == "auto":
        xticks = _auto_inset_ticks(*zoom_xlim, dx, max_ticks=max_ticks)
    if isinstance(yticks, str) and yticks == "auto":
        yticks = _auto_inset_ticks(*zoom_ylim, dy, max_ticks=max_ticks)
    if xticks is not None:
        axins.set_xticks(xticks)
    if yticks is not None:
        axins.set_yticks(yticks)
    axins.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos=None: f"{v:g}"))
    axins.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos=None: f"{v:g}"))
    axins.tick_params(
        which="both", direction="in", length=2, width=0.5, labelsize=tick_fontsize, pad=1.5,
        top=True, bottom=True, left=True, right=True,
        labeltop="top" in tick_sides, labelbottom="bottom" in tick_sides,
        labelleft="left" in tick_sides, labelright="right" in tick_sides,
        labelcolor=tick_color,  # plain (white) text, no background/halo
    )
    for spine in axins.spines.values():
        spine.set_linewidth(0.8)

    ax.indicate_inset_zoom(axins, edgecolor="black", linewidth=0.7, alpha=0.9)
    return axins


def make_failed_grid(grid_a, grid_e0, failed_mask):
    """(A_grid, E_grid, failed_mask) for the failure hatching, or None if there is nothing to hatch."""
    if grid_a is None or grid_e0 is None or failed_mask is None or not np.any(failed_mask):
        return None
    grid_a, grid_e0 = np.asarray(grid_a), np.asarray(grid_e0)
    if grid_a.ndim == 1 and grid_e0.ndim == 1:
        A_grid, E_grid = np.meshgrid(grid_a, grid_e0, indexing="ij")
    else:
        A_grid, E_grid = grid_a, grid_e0
    return (A_grid, E_grid, np.asarray(failed_mask))


def plot_param_coverage_2x2(
    file_locations,
    containment_flat,
    containment_LISA,
    psd_keys=("flat", "LISA_SNR"),
    subgrid_pairs=(("a", "e0"), ("a", "log10_m1")),
    param_bin_sizes={"a": 0.05, "e0": 0.02, "p0": 0.5},
    section_name="exploratory",
    param_data_dict=None,  # optional pre-loaded output of load_parameter_data()
    matching_indices=None,
    grid_a=None,
    grid_e0=None,
    failed_mask=None,
    bin_statistic="max",
    panel_labels=("(a)", "(b)", "(c)", "(d)"),  # row-major: TL, TR, BL, BR
    # --- inset zoom on the (a, e0) panels (set inset_zoom=None to disable) ---
    inset_zoom={"a": (0.95, 0.998), "e0": (0.0, 0.65)},
    inset_bounds=(-0.9, 0.25, 0.025, 0.425),  # (a_min, a_max, e0_min, e0_max) in main-panel data coords
    inset_bin_sizes={"a": 0.004, "e0": 0.025},
    inset_xticks="auto",  # "auto" (from inset_zoom + inset_bin_sizes), a list, or None
    inset_yticks="auto",
    inset_max_ticks=4,  # upper limit on ticks per inset axis in "auto" mode
    inset_tick_color="white",
    inset_tick_sides=("top", "right"),
    figsize=None,  # defaults to (PRD_TEXT_W, 5.4)
    cmap_name="viridis",
):
    """2x2 binned parameter-space coverage grid.

    - Top row: flat PSD, binned min-contained threshold over subgrid_pairs.
    - Bottom row: LISA PSD, binned min-contained distance over subgrid_pairs.
    Each row has its own colorbar; panels are labelled (a)-(d). Failed p0-solver
    region hatching (if given) is drawn on every (a, e0) panel and its inset.
    If inset_zoom is given, each (a, e0) panel gets an inset showing a finer
    re-binning of that region, positioned over inset_bounds.
    Returns (fig, axes, insets).
    """
    if isinstance(file_locations, (str, Path)):
        file_locations = [file_locations]
    subgrid_pairs = list(subgrid_pairs)[:2]

    if param_data_dict is None:
        param_data_dict = load_parameter_data(file_locations, section_name=section_name)

    failed_grid = make_failed_grid(grid_a, grid_e0, failed_mask)

    if figsize is None:
        figsize = (PRD_TEXT_W, 5.4)
    fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=True, sharex="col", sharey="col")
    insets = {}

    for r, (containment, psd_key) in enumerate(zip([containment_flat, containment_LISA], psd_keys)):
        eps_arr, cbar_label = _read_eps_array(file_locations[0], psd_key)
        min_contained = _min_contained_values(containment, eps_arr)
        total_samples = len(min_contained)

        if matching_indices is not None:
            eval_idx = np.asarray(matching_indices, dtype=int)
            eval_idx = eval_idx[eval_idx < total_samples]
        else:
            eval_idx = np.arange(total_samples)
        c_vals = min_contained[eval_idx]
        valid = ~np.isnan(c_vals)

        # Only show the eps levels actually reached by this PSD
        all_eps = np.sort(np.unique(eps_arr))
        if np.any(valid):
            lo, hi = np.min(c_vals[valid]), np.max(c_vals[valid])
            unique_eps = all_eps[(all_eps >= lo) & (all_eps <= hi)]
        else:
            unique_eps = all_eps

        n_levels = len(unique_eps)
        cmap = sampled_cmap(cmap_name, n_levels)
        norm = mcolors.BoundaryNorm(np.arange(-0.5, n_levels + 0.5, 1), n_levels)

        pm = None
        for c, (p_x, p_y) in enumerate(subgrid_pairs):
            ax = axes[r, c]
            x_vals = param_data_dict[p_x][eval_idx]
            y_vals = param_data_dict[p_y][eval_idx]
            pm = _draw_binned_coverage_panel(
                ax, x_vals, y_vals, c_vals,
                unique_eps, p_x, p_y,
                param_bin_sizes, bin_statistic, cmap, norm,
                failed_grid=failed_grid,
            )
            ax.set_ylabel(get_param_label(p_y))
            if r == 1:
                ax.set_xlabel(get_param_label(p_x))
            if panel_labels is not None:
                add_panel_label(ax, panel_labels[2 * r + c])

            if inset_zoom is not None and (p_x, p_y) == ("a", "e0"):
                insets[(r, c)] = _draw_inset_zoom(
                    ax, x_vals, y_vals, c_vals, unique_eps, p_x, p_y,
                    zoom_xlim=inset_zoom["a"], zoom_ylim=inset_zoom["e0"],
                    inset_bounds=inset_bounds, inset_bin_sizes=inset_bin_sizes,
                    bin_statistic=bin_statistic, cmap=cmap, norm=norm,
                    failed_grid=failed_grid,
                    xticks=inset_xticks, yticks=inset_yticks, max_ticks=inset_max_ticks,
                    tick_sides=inset_tick_sides, tick_color=inset_tick_color,
                )

        if pm is not None:
            cbar = fig.colorbar(
                pm,
                ax=axes[r, :].tolist(),
                ticks=mticker.FixedLocator(np.arange(n_levels)),
                format=mticker.FixedFormatter(eps_tick_labels(unique_eps, psd_key)),
                fraction=0.04,
                pad=0.015,
                aspect=25,
            )
            cbar.ax.tick_params(labelsize=8, width=0.5, length=2)
            cbar.set_label(cbar_label)

    return fig, axes, insets


### ==========================================================
### 2X3 MODE CONTAINMENT COMPARISON (Red Green Scatter of Parameter Coverage)
### ==========================================================
def plot_mode_containment_comparison_2x3(
    file_locations,
    containment_flat,
    eps_arr_flat,
    level_idx_flat,
    containment_lisa,
    eps_arr_lisa,
    level_idx_lisa,
    section_name="exploratory",
    param_data_dict=None,  # optional pre-loaded output of load_parameter_data()
    max_display_points=250000,
    seed=42,
    suptitle=None,
    grid_a=None,
    grid_e0=None,
    failed_mask=None,
    figsize_input=None,
):
    """Generates a 2x3 subplot grid comparing mode containment:

      - Top Row: Flat PSD (Threshold level)
      - Bottom Row: LISA_SNR PSD (Distance level in Gpc)

    Subplot Columns:
      1. (a, e0)
      2. (a, p0)
      3. (a, log10_m1)
    Returns (fig, axes).
    """
    # 1. Extract 1D mask for Flat PSD
    if containment_flat.ndim == 2:
        mask_flat_1d = containment_flat[:, level_idx_flat]
    else:
        mask_flat_1d = containment_flat
    val_flat = eps_arr_flat[level_idx_flat]

    # 2. Extract 1D mask for LISA_SNR PSD
    if containment_lisa.ndim == 2:
        mask_lisa_1d = containment_lisa[:, level_idx_lisa]
    else:
        mask_lisa_1d = containment_lisa
    val_lisa = eps_arr_lisa[level_idx_lisa]
    print(f"Containment shown at flat threshold {val_flat:g} and LISA distance {val_lisa:g} Gpc")

    # 3. Load parameters across region files
    if param_data_dict is None:
        param_data_dict = load_parameter_data(
            file_locations, section_name=section_name, parameter_labels=("a", "e0", "p0", "m1")
        )
    a = param_data_dict["a"]
    e0 = param_data_dict["e0"]
    p0 = param_data_dict["p0"]
    log10_m1 = param_data_dict["log10_m1"]
    n_total = len(a)

    assert len(mask_flat_1d) == n_total and len(mask_lisa_1d) == n_total, (
        f"Parameter count mismatch: parameters ({n_total:,}), "
        f"flat mask ({len(mask_flat_1d):,}), lisa mask ({len(mask_lisa_1d):,})."
    )

    # 4. Subsample points (same index mask for both rows for consistency)
    if max_display_points is not None and n_total > max_display_points:
        np.random.seed(seed)
        idx = np.random.choice(n_total, size=max_display_points, replace=False)
        a_plot = a[idx]
        e0_plot = e0[idx]
        p0_plot = p0[idx]
        log10_m1_plot = log10_m1[idx]
        mask_flat_plot = mask_flat_1d[idx]
        mask_lisa_plot = mask_lisa_1d[idx]
    else:
        a_plot, e0_plot, p0_plot, log10_m1_plot = a, e0, p0, log10_m1
        mask_flat_plot = mask_flat_1d
        mask_lisa_plot = mask_lisa_1d

    figsize_tuple = figsize_input if figsize_input is not None else (18,10)

    # 5. Setup 2x3 Figure with space between rows
    fig, axes = plt.subplots(
        2, 3,
        figsize=figsize_tuple,#(18, 10),
        sharex="col",
        layout="constrained",
        #gridspec_kw={"hspace": 0.42, "wspace": 0.22},
        #gridspec_kw={"hspace": 0.15, "wspace": 0.22},
    )

    # Configuration per row
    row_configs = [
        {
            "row_idx": 0,
            "mask": mask_flat_plot,
            "row_title": f"Flat PSD", # - Minimum Threshold of {format_sci_label(val_flat)}", #{val_flat}:g}",
            "badge_color": "#1f77b4",  # Blue accent
        },
        {
            "row_idx": 1,
            "mask": mask_lisa_plot,
            "row_title": f"LISA PSD", # - Minimum Distance = {val_lisa:g} Gpc",
            "badge_color": "#1f77b4", # "#9467bd",  # Purple accent
        },
    ]

    subplots_data = [
        (a_plot, e0_plot, r"$a$", r"$e_0$"),
        (a_plot, p0_plot, r"$a$", r"$p_0$"),
        (a_plot, log10_m1_plot, r"$a$", r"$\log_{10}(m_1 / M_\odot)$",),
    ]

    color_contained = "#2ca02c"  # Green
    color_uncontained = "#d62728"  # Red

    # 6. Render Scatter Points on Both Rows
    for config in row_configs:
        r = config["row_idx"]
        row_mask = config["mask"]
        contained_mask = row_mask
        uncontained_mask = ~row_mask

        # Add Row Banner Header over middle column
        # (previously a boxed banner: axes[r, 1].text(0.5, 1.15, config["row_title"],
        #  transform=axes[r, 1].transAxes, fontsize=14, ha="center", va="bottom",
        #  bbox=dict(boxstyle="round,pad=0.3", facecolor=config["badge_color"], alpha=0.15,
        #            edgecolor=config["badge_color"], lw=1.5)))
        # Remove the axes[r, 1].text(...) call and replace with:
        axes[r, 1].set_title(config["row_title"], pad=3)

        for c, (x_vals, y_vals, x_label, y_label) in enumerate(subplots_data):
            ax = axes[r, c]

            # Contained (Green) -> zorder=2
            ax.plot(
                x_vals[contained_mask],
                y_vals[contained_mask],
                ".",
                color=color_contained,
                markersize=1.2,
                alpha=0.3,
                rasterized=True,
                zorder=2,
            )

            # Uncontained (Red) -> zorder=3
            ax.plot(
                x_vals[uncontained_mask],
                y_vals[uncontained_mask],
                ".",
                color=color_uncontained,
                markersize=4.75,
                alpha=0.8,
                rasterized=True,
                zorder=3,
            )

            #ax.set_xlabel(x_label, fontsize=14)
            if r == 1:
                ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.grid(True, linestyle="--", lw=0.4, alpha=0.4, zorder=0)

            # Axes boundaries
            x_min, x_max = np.min(x_vals), np.max(x_vals)
            y_min, y_max = np.min(y_vals), np.max(y_vals)
            x_pad = (x_max - x_min) * 0.04 if x_max != x_min else 0.05
            y_pad = (y_max - y_min) * 0.04 if y_max != y_min else 0.05
            ax.set_xlim(x_min - x_pad, x_max + x_pad)
            ax.set_ylim(y_min - y_pad, y_max + y_pad)

    # 7. Apply Hatching for Solver Failures on both (a, e0) Panels -> axes[0,0] & axes[1,0]
    failed_grid = make_failed_grid(grid_a, grid_e0, failed_mask)
    if failed_grid is not None:
        A_grid, E_grid, failed_mask = failed_grid
        for r in range(2):
            with plt.rc_context({"hatch.color": "darkred", "hatch.linewidth": 0.35}):
                axes[r, 0].contourf(
                    A_grid,
                    E_grid,
                    failed_mask.astype(int),
                    levels=[0.5, 1.5],
                    hatches=["////"],
                    colors="none",
                    #linewidths=0.2,
                    zorder=10,
                )

    # 8. Add Horizontal Separator Line between Row 1 and Row 2
    #divider = mlines.Line2D(
    #    [0.05, 0.95],
    #    [0.51, 0.51],
    #    transform=fig.transFigure,
    #    color="gray",
    #    linestyle="--",
    #    linewidth=1.5,
    #    alpha=0.7,
    #)
    #fig.artists.append(divider)

    # 9. Legend Construction
    legend_elements = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Contained",
            markerfacecolor=color_contained,
            markersize=5,
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Not Contained",
            markerfacecolor=color_uncontained,
            markersize=5,
        ),
    ]

    if failed_grid is not None:
        failure_patch = mpatches.Patch(
            facecolor="none",
            edgecolor="darkred",
            hatch="////",
            label=r"$p_0$ Solver Failure",
        )
        legend_elements.append(failure_patch)

    #plt.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.6)

    #if suptitle:
    #    fig.suptitle(suptitle, fontsize=15, y=0.98)
    #    legend_y = 0.93
    #else:
    #    legend_y = 0.98

    # (previous figure-level legend: fig.legend(handles=legend_elements, loc="upper center",
    #  bbox_to_anchor=(0.5, legend_y), ncol=len(legend_elements), fontsize=14, frameon=True,
    #  facecolor="white", edgecolor="none"))
    axes[0, 0].legend(
        handles=legend_elements,
        loc="lower left",
        fontsize=9,
        frameon=True,
        facecolor="white",
        framealpha=0.85,
        handlelength=1.0,
        handletextpad=0.3,
        borderpad=0.3,
        labelspacing=0.25,
    )

    return fig, axes


### === Run ===
def main():
    # Check the input data are in place (generate what can be generated)
    ensure_inputs(sweep_files=True, new_mode_set=True, failed_mask=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    # --- Load (or compute) the data from occurrence_coverage_computation.py ---
    containment_modes_mask = load_containment_modes_mask(
        NEW_MODE_SET_MASK_FILE, NEW_MODE_SET_MODES_FILE, sweep_res_locations[0]
    )
    global_sample_containment_flat, eps_arr_flat = load_or_compute_sample_containment(
        "flat", sweep_res_locations, containment_modes_mask, section_name=section_name
    )
    global_sample_containment_LISA_SNR, eps_arr_LISA_SNR = load_or_compute_sample_containment(
        "LISA_SNR", sweep_res_locations, containment_modes_mask, section_name=section_name
    )
    mode_data_flat = load_or_compute_mode_data("flat", sweep_res_locations)
    mode_data_LISA = load_or_compute_mode_data("LISA_SNR", sweep_res_locations)

    # Parameters are the same for both PSDs, so load once and reuse
    param_data_dict = load_parameter_data(sweep_res_locations, section_name=section_name)

    # p0 solver failure region (hatching; None if unavailable)
    a_vals, e0_vals, failed_mask = load_failed_mask()

    # --- 2x2 mode occurrence: top = flat, bottom = LISA ---
    fig_modes, axes_modes = plot_mode_occurrence_2x2(
        mode_data_flat=mode_data_flat,
        mode_data_LISA=mode_data_LISA,
        psd_keys=("flat", "LISA_SNR"),
        extended_modes=None,  # extended_modes,
        xlim=(2, 24),
        ylim=(-200, 200),
        panel_labels=("(a)", "(b)", "(c)", "(d)"),
        cmap_name="viridis",
        old_mode_box=OLD_MODE_BOX,  # solid red outline of the old mode range
    )
    save_figure(fig_modes, FIG_DIR / "emri_mode_occurrence_2x2_flat_LISA.pdf", dpi=250, overwrite=OVERWRITE)

    # --- 2x2 binned parameter-space coverage: top = flat, bottom = LISA ---
    fig_cov, axes_cov, insets_cov = plot_param_coverage_2x2(
        file_locations=sweep_res_locations,
        containment_flat=global_sample_containment_flat,
        containment_LISA=global_sample_containment_LISA_SNR,
        psd_keys=("flat", "LISA_SNR"),
        subgrid_pairs=[("a", "e0"), ("a", "log10_m1")],
        param_bin_sizes=param_bin_sizes,
        param_data_dict=param_data_dict,
        grid_a=a_vals,
        grid_e0=e0_vals,
        failed_mask=failed_mask,
        bin_statistic="max",
        panel_labels=("(a)", "(b)", "(c)", "(d)"),
        # Inset zoom on the (a, e0) panels (a) and (c); set inset_zoom=None to turn off
        inset_zoom={"a": (0.9, 0.998), "e0": (0.0, 0.7)},
        inset_bounds=(-0.9, 0.25, 0.025, 0.425),  # (a_min, a_max, e0_min, e0_max) of the inset box
        inset_bin_sizes={"a": 0.0025, "e0": 0.015},  # finer bins inside the zoom
        inset_xticks="auto",  # ticks built from inset_zoom + inset_bin_sizes
        inset_yticks="auto",
        inset_max_ticks=4,
        cmap_name="viridis",
    )
    save_figure(fig_cov, FIG_DIR / "emri_param_coverage_2x2_flat_LISA_binned.pdf", dpi=250, overwrite=OVERWRITE)

    # --- 2x3 mode containment comparison (red / green scatter) ---
    if list(scatter_file_locations) == list(sweep_res_locations):
        scatter_flat, scatter_eps_flat = global_sample_containment_flat, eps_arr_flat
        scatter_lisa, scatter_eps_lisa = global_sample_containment_LISA_SNR, eps_arr_LISA_SNR
        scatter_params, fig_tag = param_data_dict, ""
    else:
        # Subset of the region files (e.g. just region 1): evaluate containment for those only
        files_tag = "_" + "-".join(Path(loc).stem for loc in scatter_file_locations)
        scatter_flat, scatter_eps_flat = load_or_compute_sample_containment(
            "flat", scatter_file_locations, containment_modes_mask,
            section_name=section_name, cache_tag=files_tag,
        )
        scatter_lisa, scatter_eps_lisa = load_or_compute_sample_containment(
            "LISA_SNR", scatter_file_locations, containment_modes_mask,
            section_name=section_name, cache_tag=files_tag,
        )
        scatter_params, fig_tag = None, files_tag

    fig_scatter, axes_scatter = plot_mode_containment_comparison_2x3(
        file_locations=scatter_file_locations,
        containment_flat=scatter_flat,  # Flat 2D array
        eps_arr_flat=scatter_eps_flat,  # Flat thresholds array
        level_idx_flat=level_idx_flat,
        containment_lisa=scatter_lisa,  # LISA_SNR 2D array
        eps_arr_lisa=scatter_eps_lisa,  # LISA_SNR distances array (Gpc)
        level_idx_lisa=level_idx_lisa,
        section_name=section_name,
        param_data_dict=scatter_params,
        max_display_points=250000,
        grid_a=a_vals,
        grid_e0=e0_vals,
        failed_mask=failed_mask,
        figsize_input=(PRD_TEXT_W, 4.3), #(16, 9)
    )
    save_figure(fig_scatter, FIG_DIR / f"mode_containment_2x3{fig_tag}.pdf", dpi=250, overwrite=OVERWRITE)

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
