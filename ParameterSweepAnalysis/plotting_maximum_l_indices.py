### === Maximum l-index reached over (log10(1 - a), p0) ===
# For every parameter-sweep sample, finds the maximum l-index of its selected modes at a
# target power threshold (flat PSD) and luminosity distance (LISA_SNR PSD), then plots it as
# a binned heatmap over the (log10(1 - a), p0) plane, with a secondary spin (a) axis.
# Vertical lines mark, per l, the largest log10(1 - a) (smallest a) at which that l is reached.
#
# The per-sample maximum l is cached to a .npz file (computing it takes ~6 minutes).
# Optionally the samples can be restricted to m1 <= M1_MAX (None -> all samples); the filter
# is applied to the cached data so no recomputation is needed.
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/plotting_maximum_l_indices.py

from pathlib import Path
import sys
import time

import h5py
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.stats import binned_statistic_2d

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import (
    can_write,
    csr_offsets,
    is_lisa_key,
    load_param_concat,
    resolve_mode_dataset_keys,
    save_figure,
)
from src.AnalysisCode.plotting_functions import PRD_COL_W, PRD_TEXT_W, apply_plot_style
from ParameterSweepAnalysis.config import EXPLORATORY_SECTION, FIGURES_ROOT, OUTPUT_ROOT, OVERWRITE, SWEEP_FILES
from ParameterSweepAnalysis.data_checks import ensure_inputs


### === Settings ===
sweep_res_locations = SWEEP_FILES  # new mode set results, one file per region (config.toml)

target_psd_values = {
    "flat": 1e-5,  # Target power threshold
    "LISA_SNR": 0.25, #1.0,  # Target SNR distance level in Gpc
}
section_name = EXPLORATORY_SECTION

# Primary mass filter: keep only samples with m1 <= M1_MAX (None -> no filtering)
M1_MAX = None  # e.g. 1e7

# --- Cache / output locations ---
OUTPUT_DIR = OUTPUT_ROOT / "MaxLIndices"
FIG_DIR = FIGURES_ROOT / "MaxLIndices"
# Target values in the name so a different threshold/distance gives a different file
target_tag = "_".join(f"{k}{v:g}" for k, v in target_psd_values.items())
l_max_data_path = OUTPUT_DIR / f"l-max-data_{section_name}_{target_tag}.npz"

# --- Plot settings (shared by the 2x1 and 1x2 figures) ---
PLOT_KWARGS = dict(
    plot_type="binned",
    use_nearest_neighbor=False,  # Set to True to fill empty grid cells
    bin_sizes={"log10_1_minus_a": 0.05, "p0": 0.35},
    a_ticks=None,  # manual spin ticks, e.g. a_tick_values_manual below
    n_a_ticks=16,  # only used when a_ticks is None (uniform in log10(1-a))
    cmap_name="turbo",
    l_vlines=(24, 23, 22, 21, 20, 19, 18),
)
a_tick_values_manual = [0.998, 0.997, 0.994, 0.99, 0.985, 0.97, 0.94, 0.9, 0.85, 0.65, 0.4, 0, -0.35, -0.998]
FIGSIZE_2x1 = (PRD_COL_W * 1.15, 4.25)   # single-column (revtex4-2) layout
FIGSIZE_1x2 = (PRD_TEXT_W, 3.0)          # full-text-width (revtex4-2 figure*) layout

SHOW_PLOTS = True  # plt.show() at the end (figures are saved regardless)


### === Data preparation ===
def prepare_max_l_data(
    file_locations,
    target_psd_values={"flat": 1e-4, "LISA_SNR": 1.0},
    section_name="exploratory",
):
    """Extracts spin (a), p0 (p0), log10(1 - a), and maximum l-index

    of selected modes per sample by matching target threshold/distance values per PSD.

    Parameters
    ----------
    file_locations : str, Path, or list
        List of HDF5 sweep file paths.
    target_psd_values : dict
        Dictionary mapping PSD key to required numerical threshold/distance value
        (e.g., {'flat': 1e-4, 'LISA_SNR': 1.0}).
    section_name : str
        HDF5 group key containing per_sample datasets (default: 'exploratory').
    """
    if isinstance(file_locations, (str, Path)):
        file_locations = [file_locations]

    psd_keys = list(target_psd_values.keys())

    # 1. Load full_modes reference to map 1D mode indices back to l values
    with h5py.File(file_locations[0], "r") as f:
        full_modes = np.array(f["full_modes_reference"])
        thresholds = np.array(f["thresholds"]) if "thresholds" in f else None
        dists = (
            np.array(f["snr_distances_gpc"])
            if "snr_distances_gpc" in f
            else None
        )
    l_values = full_modes[:, 0].astype(int)

    data_by_psd = {}

    # 2. Extract parameters and resolve nearest index per PSD key
    for psd, target_val in target_psd_values.items():
        # Determine threshold/distance array based on PSD type
        eps_arr = dists if (dists is not None and is_lisa_key(psd)) else thresholds

        if eps_arr is None:
            t_idx = 0
            resolved_val = None
        else:
            # Find nearest index matching target_val
            t_idx = int(np.argmin(np.abs(eps_arr - target_val)))
            resolved_val = eps_arr[t_idx]
            print(
                f"[{psd}] Target value {target_val} matched to closest array value {resolved_val} at index {t_idx}."
            )

        all_a, all_p0, all_max_l = [], [], []

        for loc in file_locations:
            with h5py.File(loc, "r") as f:
                grp = f[section_name]["per_sample"]

                a_arr = grp["a"][()]
                p0_arr = grp["p0"][()]

                num_key, idx_key = resolve_mode_dataset_keys(grp, psd)
                mode_counts = grp[num_key][()]
                mode_indices_ds = grp[idx_key][()]

                n_samples, n_thresholds = mode_counts.shape
                eff_t_idx = min(t_idx, n_thresholds - 1)

                flat_counts, offsets = csr_offsets(mode_counts)

                max_l_per_sample = np.full(n_samples, np.nan)

                for i in range(n_samples):
                    flat_idx = i * n_thresholds + eff_t_idx
                    c = flat_counts[flat_idx]
                    if c > 0:
                        s = offsets[flat_idx]
                        selected_mode_idxs = mode_indices_ds[s : s + c]
                        max_l_per_sample[i] = np.max(
                            l_values[selected_mode_idxs]
                        )

                all_a.append(a_arr)
                all_p0.append(p0_arr)
                all_max_l.append(max_l_per_sample)

        a_concat = np.concatenate(all_a)
        data_by_psd[psd] = {
            "a": a_concat,
            "log10_1_minus_a": np.log10(1.0 - a_concat),
            "p0": np.concatenate(all_p0),
            "max_l": np.concatenate(all_max_l),
            "resolved_val": resolved_val,
        }

    return {
        "data_by_psd": data_by_psd,
        "unique_l": np.unique(l_values),
        "psd_keys": psd_keys,
    }


def save_prepared_data(prepared_data, path):
    """Save prepared_data to a compressed .npz file."""
    # Flatten the nested dict into "<psd>__<field>" arrays for npz
    save_dict = {
        "psd_keys": np.array(prepared_data["psd_keys"]),
        "unique_l": prepared_data["unique_l"],
    }
    for psd, d in prepared_data["data_by_psd"].items():
        for field in ("a", "log10_1_minus_a", "p0", "max_l"):
            save_dict[f"{psd}__{field}"] = d[field]
        rv = d["resolved_val"]
        save_dict[f"{psd}__resolved_val"] = np.nan if rv is None else float(rv)
    np.savez_compressed(path, **save_dict)
    print(f"Saved prepared_data to {path}")


def load_prepared_data(path):
    """Load prepared_data saved by save_prepared_data()."""
    print(f"Loading prepared_data from {path}")
    with np.load(path, allow_pickle=False) as f:
        psd_keys = [str(k) for k in f["psd_keys"]]
        data_by_psd = {}
        for psd in psd_keys:
            resolved_val = float(f[f"{psd}__resolved_val"])
            data_by_psd[psd] = {
                "a": f[f"{psd}__a"],
                "log10_1_minus_a": f[f"{psd}__log10_1_minus_a"],
                "p0": f[f"{psd}__p0"],
                "max_l": f[f"{psd}__max_l"],
                "resolved_val": None if np.isnan(resolved_val) else resolved_val,
            }
        prepared_data = {
            "data_by_psd": data_by_psd,
            "unique_l": f["unique_l"],
            "psd_keys": psd_keys,
        }
    return prepared_data


def load_or_compute_max_l_data(path, file_locations, target_psd_values, section_name="exploratory"):
    """Load the cached prepared_data from `path`, computing and saving it if missing."""
    st_time = time.time()
    if path.exists():
        prepared_data = load_prepared_data(path)
    else:
        # Compute maximum l data across HDF5 files (~6 minutes)
        prepared_data = prepare_max_l_data(
            file_locations=file_locations,
            target_psd_values=target_psd_values,
            section_name=section_name,
        )
        if can_write(path, OVERWRITE):
            save_prepared_data(prepared_data, path)
    print(f"Process took {time.time() - st_time:.1f} seconds")

    for psd, d in prepared_data["data_by_psd"].items():
        print(f"[{psd}] resolved value: {d['resolved_val']}, n_samples: {len(d['a'])}")
    return prepared_data


def filter_max_l_data_by_m1(prepared_data, file_locations, m1_max, section_name="exploratory"):
    """Restrict prepared_data to samples with m1 <= m1_max.

    Re-uses the cached all-sample `prepared_data` and applies an m1 mask.
    prepare_max_l_data concatenates samples in file order over `file_locations`,
    so reading m1 (and a, as an alignment check) in the same order gives a matching mask.
    No need to recompute the max-l values (~6 min).
    """
    m1_all = load_param_concat(file_locations, "m1", section_name=section_name)
    a_check = load_param_concat(file_locations, "a", section_name=section_name)

    for psd, d in prepared_data["data_by_psd"].items():
        assert len(d["a"]) == len(m1_all), f"[{psd}] sample count mismatch with HDF5 files"
        assert np.array_equal(d["a"], a_check), f"[{psd}] sample ordering mismatch with HDF5 files"

    m1_mask = m1_all <= m1_max
    print(f"Samples with m1 <= {m1_max:.0e}: {m1_mask.sum()} / {len(m1_mask)} "
          f"({100 * m1_mask.mean():.2f} %)")

    filtered_data = {
        "data_by_psd": {
            psd: {
                **{k: d[k][m1_mask] for k in ("a", "log10_1_minus_a", "p0", "max_l")},
                "resolved_val": d["resolved_val"],
            }
            for psd, d in prepared_data["data_by_psd"].items()
        },
        "unique_l": prepared_data["unique_l"],  # keep the same colour scale as the full plot
        "psd_keys": prepared_data["psd_keys"],
    }

    for psd, d in filtered_data["data_by_psd"].items():
        print(f"[{psd}] n_samples: {len(d['a'])}, max l reached: {np.nanmax(d['max_l']):.0f}")
    return filtered_data


### === Analysis ===
def compute_max_l_reach(prepared_data, l_targets=(24, 23, 22, 21, 20, 19, 18)):
    """For each PSD and each target l, return the largest log10(1 - a)
    (i.e. smallest spin a) at which the maximum selected l reaches that value.

    Returns {psd: {l: log10(1-a) or nan}}.
    """
    reach = {}
    for psd in prepared_data["psd_keys"]:
        d = prepared_data["data_by_psd"][psd]
        x = d["log10_1_minus_a"]
        max_l = d["max_l"]
        reach[psd] = {}
        for l in l_targets:
            hit = max_l >= l  # NaNs compare False
            reach[psd][l] = float(np.max(x[hit])) if np.any(hit) else np.nan
    return reach


def print_max_l_reach(reach, reach_reference=None, label="filtered", reference_label="all samples"):
    """Largest log10(1-a) (smallest a) at which each max l is reached. If reach_reference is
    given (e.g. all samples), the smallest spin a reached there is printed alongside."""
    for psd, d in reach.items():
        if reach_reference is None:
            print(f"[{psd}]")
        else:
            print(f"[{psd}]          {label:24s} |        {reference_label}")
        for l, x in d.items():
            if reach_reference is None:
                print(f"  l = {l:2d}: log10(1-a) = {x:+.3f}   (a = {1 - 10**x:.4f})")
            else:
                x_all = reach_reference[psd][l]
                a_str = f"log10(1-a) = {x:+.3f} (a = {1 - 10**x:.4f})" if np.isfinite(x) else "not reached" + " " * 23
                print(f"  l = {l:2d}: {a_str} | a = {1 - 10**x_all:.4f}")


### === Plotting ===
def binned_max_l_map(x_vals, y_vals, max_l_vals, x_edges, y_edges, use_nearest_neighbor=False):
    """Maximum l per (x, y) bin; optionally fill empty bins with their neighbours' maximum."""
    stat, _, _, _ = binned_statistic_2d(
        x_vals,
        y_vals,
        max_l_vals,
        statistic="max",
        bins=[x_edges, y_edges],
    )
    if use_nearest_neighbor and np.any(np.isnan(stat)) and np.any(~np.isnan(stat)):
        while np.any(np.isnan(stat)):
            stat_no_nan = np.where(np.isnan(stat), -np.inf, stat)
            max_neighbors = maximum_filter(stat_no_nan, size=3, mode="nearest")
            fillable = np.isnan(stat) & (max_neighbors > -np.inf)
            if not np.any(fillable):
                break
            stat[fillable] = max_neighbors[fillable]
    return stat


def plot_max_l(
    prepared_data,
    layout="2x1",  # '2x1' (single column) or '1x2' (full \textwidth, figure*)
    plot_type="binned",  # Options: 'binned' or 'scatter'
    use_nearest_neighbor=True,  # Toggle nearest-neighbor NaN filling for binned mode
    bin_sizes={"log10_1_minus_a": 0.05, "p0": 0.05},
    max_scatter_points=100_000,
    scatter_size=0.5,
    cmap_name="turbo",
    figsize=None,  # defaults to (PRD_COL_W, 4.6) for '2x1' and (PRD_TEXT_W, 2.7) for '1x2'
    ylim=(0, 25),
    a_ticks=None,  # list of a values, e.g. (0.998, 0.99, 0.9, 0.5, 0, -0.9);
                   # None -> n_a_ticks values uniform in log10(1-a) over a_tick_range
    n_a_ticks=9,
    a_tick_range=(0.998, -0.998),
    l_vlines=(24, 23, 22, 21, 20, 19, 18),  # set to None / () to disable
    vline_kwargs=None,
    label_vlines=True,
    show_grid=False,
):
    """Renders the maximum l-index of selected modes in the (log10(1-a), p0) plane.

    - layout='2x1': single-column (revtex4-2) figure; top panel PSD = 'flat',
      bottom panel PSD = 'LISA_SNR', spin axis on the top panel only.
    - layout='1x2': full-text-width (revtex4-2 figure*) figure; left panel PSD = 'flat',
      right panel PSD = 'LISA_SNR', spin axis on both panels.

    Vertical lines mark, for each l in `l_vlines`, the largest log10(1-a)
    (smallest a) at which the maximum included l reaches that value.
    Font sizes are inherited from the global rcParams.
    Returns (fig, axes, reach).
    """
    if layout not in ("2x1", "1x2"):
        raise ValueError("layout must be either '2x1' or '1x2'.")
    vertical = layout == "2x1"

    data_by_psd = prepared_data["data_by_psd"]
    unique_l = prepared_data["unique_l"]
    psd_keys = prepared_data["psd_keys"]

    if figsize is None:
        figsize = (PRD_COL_W, 4.6) if vertical else (PRD_TEXT_W, 2.7)

    cmap = mpl.colormaps[cmap_name].resampled(len(unique_l))
    norm = mcolors.BoundaryNorm(
        np.arange(unique_l.min() - 0.5, unique_l.max() + 1.5, 1), cmap.N
    )

    nrows, ncols = (2, 1) if vertical else (1, 2)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=figsize, sharex=True, sharey=True, constrained_layout=True
    )
    if vertical:
        fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.02)
    else:
        fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, wspace=0.02)

    combined_log10_1ma = np.concatenate(
        [data_by_psd[p]["log10_1_minus_a"] for p in psd_keys]
    )
    combined_p0 = np.concatenate([data_by_psd[p]["p0"] for p in psd_keys])

    x_min, x_max = np.min(combined_log10_1ma), np.max(combined_log10_1ma)
    y_min, y_max = np.min(combined_p0), np.max(combined_p0)

    titles = {"flat": "Flat PSD", "LISA_SNR": "LISA PSD"}
    mappable = None

    if plot_type == "binned":
        dx = bin_sizes.get("log10_1_minus_a", 0.05)
        dy = bin_sizes.get("p0", 0.05)
        x_edges = np.arange(x_min, x_max + dx, dx)
        y_edges = np.arange(y_min, y_max + dy, dy)
    elif plot_type == "scatter":
        rng = np.random.default_rng(42)
    else:
        raise ValueError("plot_type must be either 'binned' or 'scatter'.")

    for ax, psd in zip(axes, psd_keys):
        log10_1ma = data_by_psd[psd]["log10_1_minus_a"]
        p0_vals = data_by_psd[psd]["p0"]
        max_l_vals = data_by_psd[psd]["max_l"]
        valid = ~np.isnan(max_l_vals)

        if plot_type == "binned":
            stat = binned_max_l_map(
                log10_1ma[valid], p0_vals[valid], max_l_vals[valid],
                x_edges, y_edges, use_nearest_neighbor=use_nearest_neighbor,
            )
            mappable = ax.pcolormesh(
                x_edges, y_edges, stat.T,
                cmap=cmap, norm=norm, shading="flat",
                rasterized=True,  # keeps the vector PDF small
            )
        else:
            valid_indices = np.where(valid)[0]
            if len(valid_indices) > max_scatter_points:
                valid_indices = rng.choice(valid_indices, size=max_scatter_points, replace=False)
            mappable = ax.scatter(
                log10_1ma[valid_indices], p0_vals[valid_indices],
                c=max_l_vals[valid_indices], cmap=cmap, norm=norm,
                s=scatter_size, alpha=0.85, edgecolors="none", rasterized=True,
            )

        if vertical:
            ax.set_ylabel(r"$p_0$")
        else:
            ax.set_xlabel(r"$\log_{10}(1 - a)$")
        # Panel label in the empty (plunge) corner instead of a title
        ax.text(
            0.97, 0.04, titles.get(psd, psd), transform=ax.transAxes,
            ha="right", va="bottom", zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
        )
        if show_grid:
            ax.grid(True, linestyle=":", linewidth=0.3, alpha=0.5)
        ax.tick_params(which="both", top=False, right=True)

    if vertical:
        axes[-1].set_xlabel(r"$\log_{10}(1 - a)$")
    else:
        axes[0].set_ylabel(r"$p_0$")
    axes[-1].set_xlim(x_min, x_max)
    if ylim is not None:
        axes[-1].set_ylim(*ylim)

    # ---------------------------------------------------------
    # Vertical lines: max log10(1-a) at which each l is reached
    # ---------------------------------------------------------
    reach = None
    if l_vlines:
        reach = compute_max_l_reach(prepared_data, l_targets=l_vlines)
        vkw = dict(color="0.35", linestyle=(0, (3, 1.5)), linewidth=0.55, zorder=3)
        if vline_kwargs:
            vkw.update(vline_kwargs)
        label_fs = mpl.font_manager.FontProperties(
            size=mpl.rcParams["xtick.labelsize"]).get_size_in_points() - 2

        for ax, psd in zip(axes, psd_keys):
            # Skip l values reached across the whole range (line would sit on the edge)
            edge_tol = 0.01 * (x_max - x_min)
            xs = [
                (l, reach[psd][l]) for l in l_vlines
                if np.isfinite(reach[psd][l]) and reach[psd][l] < x_max - edge_tol
            ]
            for l, xv in xs:
                ax.axvline(xv, **vkw)

            if label_vlines and xs:
                # Stagger labels vertically when lines are close together
                xs_sorted = sorted(xs, key=lambda t: t[1])
                min_sep = 0.045 * (x_max - x_min)
                levels, last_x = [], {}
                for l, xv in xs_sorted:
                    lvl = 0
                    while lvl in last_x and xv - last_x[lvl] < min_sep:
                        lvl += 1
                    last_x[lvl] = xv
                    levels.append((l, xv, lvl))
                for l, xv, lvl in levels:
                    ax.annotate(
                        f"{l}", xy=(xv, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, -2 - 7.5 * lvl), textcoords="offset points",
                        ha="center", va="top", fontsize=label_fs, zorder=4,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                    )

    # ---------------------------------------------------------
    # Top secondary x-axis in spin a
    # ---------------------------------------------------------
    if a_ticks is None:
        # Uniform in log10(1-a); round a to 3 decimals and place each tick at
        # the exact position of its rounded label (endpoints stay exact).
        lo, hi = np.log10(1.0 - np.asarray(a_tick_range, dtype=float))
        a_ticks = np.round(1.0 - 10 ** np.linspace(lo, hi, n_a_ticks), 3)
    a_ticks = np.asarray(a_ticks, dtype=float)
    a_ticks = a_ticks[a_ticks < 1.0]  # a >= 1 has no finite log10(1-a)
    log_ticks = np.log10(1.0 - a_ticks)
    # Keep ticks inside the data range, allowing a small tolerance so the
    # extremal values (e.g. a = 0.998) are not lost to sampling at the edge
    tol = 0.02 * (x_max - x_min)
    keep = (log_ticks >= x_min - tol) & (log_ticks <= x_max + tol)
    if np.any(~keep):
        print(f"a_ticks outside the plotted range, dropped: {a_ticks[~keep]}")
    if np.any(keep):
        axes[-1].set_xlim(min(x_min, log_ticks[keep].min()),
                          max(x_max, log_ticks[keep].max()))

    # Spin axis on the top panel only (2x1) or on both panels (1x2)
    for ax in (axes[:1] if vertical else axes):
        secax = ax.secondary_xaxis("top")
        secax.set_ticks(
            log_ticks[keep],
            labels=[f"${a:g}$" for a in a_ticks[keep]],
        )
        # Ticks point outward above the frame so they stay visible over the
        # colour map and never collide with the l labels inside the panel
        secax.tick_params(
            direction="out", length=2.5, width=mpl.rcParams["xtick.major.width"], pad=1.5,
            labelsize=mpl.font_manager.FontProperties(
                size=mpl.rcParams["xtick.labelsize"]).get_size_in_points() - 1,
        )
        # Rotate so the dense spin labels do not overlap at column / half text width
        plt.setp(secax.get_xticklabels(), rotation=45, ha="left", va="bottom",
                 rotation_mode="anchor")
        secax.set_xlabel(r"$a$")
    # Keep the bottom log10(1-a) ticks at steps of 0.5 regardless of xlim
    axes[-1].xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))

    # Shared colorbar
    cbar_pad, cbar_aspect = (0.02, 35) if vertical else (0.015, 25)
    cbar = fig.colorbar(mappable, ax=axes.tolist(), fraction=0.05, pad=cbar_pad, aspect=cbar_aspect)
    cbar.set_ticks(unique_l[::2])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(length=2)
    cbar.set_label(r"Max. included $l$")

    return fig, axes, reach


### === Run ===
def main():
    # Check the input data are in place (generate what can be generated)
    ensure_inputs(sweep_files=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    # Per-sample maximum l (cached)
    prepared_data = load_or_compute_max_l_data(
        l_max_data_path, sweep_res_locations, target_psd_values, section_name=section_name
    )

    # Optional primary mass filter
    if M1_MAX is not None:
        reach_all = compute_max_l_reach(prepared_data, l_targets=PLOT_KWARGS["l_vlines"])
        plot_data = filter_max_l_data_by_m1(
            prepared_data, sweep_res_locations, M1_MAX, section_name=section_name
        )
        fig_tag = f"_m1_{M1_MAX:.0e}".replace("+0", "").replace("+", "")  # e.g. _m1_1e7
    else:
        reach_all = None
        plot_data = prepared_data
        fig_tag = ""

    # 2a. Binned map, single-column (revtex4-2) layout
    fig1, axes1, l_reach = plot_max_l(plot_data, layout="2x1", figsize=FIGSIZE_2x1, **PLOT_KWARGS)
    save_figure(fig1, FIG_DIR / f"max_l_binned{fig_tag}.pdf", overwrite=OVERWRITE)  # dpi/bbox from rcParams

    # Largest log10(1-a) (smallest a) at which each max l is reached
    # (with the m1 filter: compared against all samples)
    if reach_all is None:
        print_max_l_reach(l_reach)
    else:
        print_max_l_reach(l_reach, reach_reference=reach_all, label=f"m1 <= {M1_MAX:.0e}")

    # 2b. Binned map, 1x2 full-text-width (revtex4-2 figure*) layout
    fig2, axes2, _ = plot_max_l(plot_data, layout="1x2", figsize=FIGSIZE_1x2, **PLOT_KWARGS)
    save_figure(fig2, FIG_DIR / f"max_l_binned_1x2{fig_tag}.pdf", overwrite=OVERWRITE)  # dpi/bbox from rcParams

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
