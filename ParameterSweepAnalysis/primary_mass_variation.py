### === Maximum l and n indices vs primary mass ===
# For representative subregions ("subspaces") of parameter space, bins the samples in
# log10(m1) and takes, per bin, the maximum l-index (and separately the maximum n-index) of
# the selected modes over all samples in that subregion, assuming LISA-PSD weighting at a
# fixed luminosity distance. Plotted as a 1x2 two-column (revtex4-2 figure*) figure:
#   (a) maximum l vs log10(m1),  (b) maximum n vs log10(m1).
# Results are cached to .npz (~2.5 min for l and ~5 min for n on the first run).
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/primary_mass_variation.py

from pathlib import Path
import hashlib
import json
import sys
import time

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binned_statistic

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import (
    can_write,
    csr_offsets,
    get_matching_indices,
    resolve_mode_dataset_keys,
    save_figure,
)
from src.AnalysisCode.plotting_functions import PRD_TEXT_W, apply_plot_style
from ParameterSweepAnalysis.config import EXPLORATORY_SECTION, FIGURES_ROOT, OUTPUT_ROOT, OVERWRITE, SWEEP_FILES
from ParameterSweepAnalysis.data_checks import ensure_inputs


### === Settings ===
sweep_res_locations = SWEEP_FILES  # new mode set results, one file per region (config.toml)
section_name = EXPLORATORY_SECTION

# Subspaces for each panel (kept separately so both results can live side by side).
# Shared subregions use identical ranges in both panels (moderate prograde a:
# 0.35 <= a <= 0.85), so one legend/caption covers both.
subspaces_max_l = {
    r"$0.95 \leq a \leq 0.998$, $p_0 \geq 12$": {"a": (0.95, 0.998), "p0": (12.0, 100.0)},
    r"$0.95 \leq a \leq 0.998$": {"a": (0.95, 0.998)},
    r"$0.35 \leq a \leq 0.85$": {"a": (0.35, 0.85)},
    r"$0 \leq a \leq 0.35$": {"a": (0.0, 0.35)},
    r"$-0.35 \leq a \leq 0$": {"a": (-0.35, 0.0)},
    r"$-0.75 \leq a \leq -0.35$": {"a": (-0.75, -0.35)},
    r"$-0.998 \leq a \leq -0.75$": {"a": (-0.998, -0.75)},
}

subspaces_max_n = {
    r"$0.95 \leq a \leq 0.998$, $0.35 \leq e_0 \leq 0.65$, $p_0 \geq 12$": {
        "a": (0.95, 0.998), "p0": (12.0, 100.0), "e0": (0.35, 0.65),
    },
    r"$0.95 \leq a \leq 0.998$, $0.35 \leq e_0 \leq 0.65$": {"a": (0.95, 0.998), "e0": (0.35, 0.65)},
    r"$0.95 \leq a \leq 0.998$": {"a": (0.95, 0.998)},
    r"$0.35 \leq a \leq 0.85$": {"a": (0.35, 0.85)},
    r"$0 \leq a \leq 0.35$": {"a": (0.0, 0.35)},
    r"$-0.35 \leq a \leq 0$": {"a": (-0.35, 0.0)},
    r"$-0.75 \leq a \leq -0.35$": {"a": (-0.75, -0.35)},
    r"$-0.998 \leq a \leq -0.75$": {"a": (-0.998, -0.75)},
}

# Text labels for the subspaces (define high / moderate / low / mild in the caption).
# Keys must match the subspace names in subspaces_max_l / subspaces_max_n.
subspace_text_labels = {
    # max-l panel
    r"$0.95 \leq a \leq 0.998$, $p_0 \geq 12$": r"High prograde $a$, high $p_0$",
    r"$0.95 \leq a \leq 0.998$": r"High prograde $a$",
    r"$0.35 \leq a \leq 0.85$": r"Moderate prograde $a$",
    r"$0 \leq a \leq 0.35$": r"Low prograde $a$",
    r"$-0.35 \leq a \leq 0$": r"Low retrograde $a$",
    r"$-0.75 \leq a \leq -0.35$": r"Moderate retrograde $a$",
    r"$-0.998 \leq a \leq -0.75$": r"High retrograde $a$",
    # max-n panel (additional keys)
    r"$0.95 \leq a \leq 0.998$, $0.35 \leq e_0 \leq 0.65$, $p_0 \geq 12$": r"High prograde $a$, mild $e_0$, high $p_0$",
    r"$0.95 \leq a \leq 0.998$, $0.35 \leq e_0 \leq 0.65$": r"High prograde $a$, mild $e_0$",
}

mass_target_distance = 1.0  # Gpc
mass_n_bins = 12
mass_psd_key = "LISA_SNR"

# --- Cache / output locations ---
save_dir = OUTPUT_ROOT / "PrimaryMassVariation"
FIG_DIR = FIGURES_ROOT / "PrimaryMassVariation"
SHOW_PLOTS = True  # plt.show() at the end (the figure is saved regardless)

# Column of [l, m, k, n] used for each index kind
MODE_COLUMN = {"l": 0, "n": 3}


### === Computation ===
def compute_max_index_vs_mass_subspaces(
    file_locations,
    subspaces,
    kind="l",
    target_distance=1.0,
    n_bins=5,
    psd_key="LISA_SNR",
    chunk_size=20000,
    section_name="exploratory",
):
    """
    Computes binned maximum l-index (kind="l") or n-index (kind="n") values as a function
    of log10(m1) across multiple parameter subspaces from HDF5 files.
    """
    col = MODE_COLUMN[kind]
    value_key = f"max_{kind}"

    with h5py.File(file_locations[0], "r") as f:
        full_modes = np.array(f["full_modes_reference"])
        dists = np.array(f["snr_distances_gpc"])

    d_idx = np.argmin(np.abs(dists - target_distance))

    subspace_raw_data = {}
    global_log10_m1_all = []

    for name, bounds_dict in subspaces.items():
        all_log10_m1 = []
        all_max_idx = []

        for loc in file_locations:
            with h5py.File(loc, "r") as f:
                grp = f[section_name]["per_sample"]

                matching_indices = get_matching_indices(grp, bounds_dict)
                if len(matching_indices) == 0:
                    continue

                if "log10_m1" in grp:
                    log10_m1_vals = grp["log10_m1"][()]
                elif "m1" in grp:
                    log10_m1_vals = np.log10(grp["m1"][()])
                else:
                    raise KeyError("Could not find 'm1' or 'log10_m1' dataset in HDF5 group.")

                num_key, idx_key = resolve_mode_dataset_keys(grp, psd_key)
                mode_numbers = grp[num_key][()]
                mode_indices_ds = grp[idx_key]

                n_samples, n_dists = mode_numbers.shape
                flat_counts, offsets = csr_offsets(mode_numbers)

                for start_c in range(0, len(matching_indices), chunk_size):
                    chunk_matches = matching_indices[start_c : start_c + chunk_size]
                    flat_idxs = chunk_matches * n_dists + d_idx

                    starts = offsets[flat_idxs]
                    counts = flat_counts[flat_idxs]

                    valid = counts > 0
                    if not np.any(valid):
                        continue

                    valid_starts = starts[valid]
                    valid_counts = counts[valid]

                    min_s = np.min(valid_starts)
                    max_e = np.max(valid_starts + valid_counts)

                    h5_slice = mode_indices_ds[min_s:max_e]
                    rel_starts = valid_starts - min_s

                    valid_sample_idxs = chunk_matches[valid]
                    for idx_in_chunk, (s_rel, c) in enumerate(zip(rel_starts, valid_counts)):
                        i = valid_sample_idxs[idx_in_chunk]
                        if c == 0:
                            continue

                        sample_mode_indices = h5_slice[s_rel : s_rel + c]
                        if len(sample_mode_indices) == 0:
                            continue

                        max_idx = np.max(full_modes[sample_mode_indices, col])

                        all_log10_m1.append(log10_m1_vals[i])
                        all_max_idx.append(max_idx)

        subspace_raw_data[name] = {
            "log10_m1": np.array(all_log10_m1),
            value_key: np.array(all_max_idx)
        }
        if len(all_log10_m1) > 0:
            global_log10_m1_all.extend(all_log10_m1)

    if not global_log10_m1_all:
        raise ValueError("No matching samples found across any of the provided subspaces.")

    x_min = np.min(global_log10_m1_all)
    x_max = np.max(global_log10_m1_all)
    bin_edges = np.linspace(x_min, x_max, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    computed_subspaces = {}
    for name, data in subspace_raw_data.items():
        x_vals = data["log10_m1"]
        y_vals = data[value_key]

        if len(x_vals) == 0:
            computed_subspaces[name] = {
                "bin_centers": bin_centers,
                f"binned_{value_key}": np.full_like(bin_centers, np.nan)
            }
            continue

        stat, _, _ = binned_statistic(
            x_vals, y_vals, statistic="max", bins=bin_edges
        )
        computed_subspaces[name] = {
            "bin_centers": bin_centers,
            f"binned_{value_key}": stat
        }

    return {
        "subspaces": computed_subspaces,
        "bin_edges": bin_edges,
        "target_distance": target_distance,
        "psd_key": psd_key,
        "n_bins": n_bins
    }


### === Caching ===
def _mass_cache_path(kind, subspaces, target_distance, n_bins, psd_key, save_dir=save_dir):
    # Short hash of the subspace definitions so editing them gives a new file
    sub_tag = hashlib.md5(json.dumps(subspaces, sort_keys=True).encode()).hexdigest()[:8]
    return Path(save_dir) / (
        f"max-{kind}-vs-mass_{psd_key}_d{target_distance:g}"
        f"_bins{n_bins}_sub{sub_tag}.npz"
    )


def _save_mass_results(path, results, value_key):
    names = list(results["subspaces"].keys())
    save_dict = {
        "names": np.array(names),
        "bin_edges": results["bin_edges"],
        "target_distance": results["target_distance"],
        "psd_key": np.array(results["psd_key"]),
        "n_bins": results["n_bins"],
    }
    for i, name in enumerate(names):
        d = results["subspaces"][name]
        save_dict[f"sub{i}__bin_centers"] = d["bin_centers"]
        save_dict[f"sub{i}__{value_key}"] = d[value_key]
    np.savez_compressed(path, **save_dict)


def _load_mass_results(path, value_key):
    with np.load(path, allow_pickle=False) as f:
        names = [str(n) for n in f["names"]]
        return {
            "subspaces": {
                name: {
                    "bin_centers": f[f"sub{i}__bin_centers"],
                    value_key: f[f"sub{i}__{value_key}"],
                }
                for i, name in enumerate(names)
            },
            "bin_edges": f["bin_edges"],
            "target_distance": float(f["target_distance"]),
            "psd_key": str(f["psd_key"]),
            "n_bins": int(f["n_bins"]),
        }


def load_or_compute_mass_results(
    kind,
    subspaces,
    file_locations,
    target_distance=mass_target_distance,
    n_bins=mass_n_bins,
    psd_key=mass_psd_key,
    section_name="exploratory",
    save_dir=save_dir,
):
    """Load the max-l (kind="l") or max-n (kind="n") results from the .npz cache,
    computing and saving them if missing."""
    value_key = f"binned_max_{kind}"
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = _mass_cache_path(kind, subspaces, target_distance, n_bins, psd_key, save_dir)
    st_time = time.time()
    if path.exists():
        print(f"Loading max-{kind} results from {path}")
        results = _load_mass_results(path, value_key)
    else:
        results = compute_max_index_vs_mass_subspaces(
            file_locations=file_locations,
            subspaces=subspaces,
            kind=kind,
            target_distance=target_distance,
            n_bins=n_bins,
            psd_key=psd_key,
            section_name=section_name,
        )
        if can_write(path, OVERWRITE):
            _save_mass_results(path, results, value_key)
            print(f"Saved max-{kind} results to {path}")
    print(f"max-{kind}: {time.time() - st_time:.1f} seconds")
    return results


### === Plotting ===
def plot_max_l_n_vs_mass_1x2(
    computed_max_l,
    computed_max_n,
    figsize=None,  # defaults to (PRD_TEXT_W, 3.3) for a figure* environment
    legend_loc="shared",  # "shared" (one legend below both panels), "below" (one under each
                          # panel) or any matplotlib loc inside each panel, e.g. "upper left"
    legend_ncol=2,
    show_strips=True,
    show_grid=False,
    panel_labels=("(a)", "(b)"),
    label_map=None,  # dict: subspace key -> display label (e.g. text labels for the paper)
):
    """Renders a 1x2 two-column (revtex4-2 figure*) figure:

    - Left Panel: maximum l-index vs log10(m1) per subspace
    - Right Panel: maximum n-index vs log10(m1) per subspace

    Subspaces with the same display label share colour and marker across panels;
    with legend_loc="shared" each label appears once in a single legend below the figure.
    `label_map` renames subspace keys for display only, so the cached results
    (keyed by the original subspace names) do not need recomputing.
    Font sizes are inherited from the global rcParams.
    Returns (fig, axes).
    """
    if figsize is None:
        figsize = (PRD_TEXT_W, 3.3)

    panels = [
        (computed_max_l, "binned_max_l", r"Max. $l$"),
        (computed_max_n, "binned_max_n", r"Max. $n$"),
    ]

    label_map = label_map or {}

    def display(name):
        return label_map.get(name, name)

    # Consistent colour + marker per display label across both panels
    all_names = []
    for data, _, _ in panels:
        for name in data["subspaces"]:
            if display(name) not in all_names:
                all_names.append(display(name))
    colors = mpl.colormaps["tab10"].colors
    markers = ["o", "s", "^", "D", "v", "p", "h", "<", ">", "*"]  # filled shapes only
    style = {
        name: dict(color=colors[i % len(colors)], marker=markers[i % len(markers)])
        for i, name in enumerate(all_names)
    }

    legend_fontsize = mpl.font_manager.FontProperties(
        size=mpl.rcParams["legend.fontsize"]).get_size_in_points() - 1

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02, wspace=0.04)

    for ax, (data, value_key, ylabel), plabel in zip(axes, panels, panel_labels or (None, None)):
        bin_edges = data["bin_edges"]

        if show_strips:
            # Alternating light strips mark the mass bins
            for i in range(len(bin_edges) - 1):
                if i % 2 == 0:
                    ax.axvspan(bin_edges[i], bin_edges[i + 1], color="0.5",
                               alpha=0.08, lw=0, zorder=0)

        for name, d in data["subspaces"].items():
            ax.plot(
                d["bin_centers"], d[value_key],
                label=display(name), linewidth=1.0, markersize=3,
                markeredgewidth=0.4, markeredgecolor="white",
                zorder=3, **style[display(name)],
            )

        ax.set_xlim(bin_edges[0], bin_edges[-1])
        ax.set_xlabel(r"$\log_{10}(m_1)$")
        ax.set_ylabel(ylabel)
        ax.tick_params(which="both", top=True, right=True)
        ax.xaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())
        ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())
        if show_grid:
            ax.grid(True, linestyle=":", linewidth=0.3, alpha=0.5, zorder=1)

        if plabel:
            ax.text(0.03, 0.96, plabel, transform=ax.transAxes, ha="left", va="top")

        if legend_loc == "shared":
            pass  # drawn once for the whole figure below
        elif legend_loc == "below":
            ax.legend(
                loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=legend_ncol,
                frameon=False, handlelength=1.8, columnspacing=1.0,
                handletextpad=0.4, borderaxespad=0.0,
                fontsize=legend_fontsize,
            )
        elif legend_loc:
            ax.legend(
                loc=legend_loc, ncol=legend_ncol, frameon=True, framealpha=0.9,
                edgecolor="none", handlelength=1.8, columnspacing=1.0,
                fontsize=legend_fontsize,
            )

    if legend_loc == "shared":
        # One entry per display label (union over both panels, in colour order)
        handles, labels = [], []
        for ax in axes:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                if lab not in labels:
                    handles.append(h)
                    labels.append(lab)
        order = sorted(range(len(labels)), key=lambda k: all_names.index(labels[k]))
        fig.legend(
            [handles[k] for k in order], [labels[k] for k in order],
            loc="outside lower center", ncol=legend_ncol,
            frameon=False, handlelength=1.8, columnspacing=1.2,
            handletextpad=0.4, fontsize=legend_fontsize,
        )

    return fig, axes


### === Run ===
def main():
    # Check the input data are in place (generate what can be generated)
    ensure_inputs(sweep_files=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    # ~2.5 min (l) and ~5 min (n) on first run, then loaded from disk
    computed_max_l_mass = load_or_compute_mass_results(
        "l", subspaces_max_l, sweep_res_locations, section_name=section_name
    )
    computed_max_n_mass = load_or_compute_mass_results(
        "n", subspaces_max_n, sweep_res_locations, section_name=section_name
    )

    # Warn if any plotted subspace has no text label (it would fall back to its raw name)
    _missing = [k for d in (subspaces_max_l, subspaces_max_n) for k in d if k not in subspace_text_labels]
    if _missing:
        print("No text label for:", _missing)

    # 1x2 figure* (two-column) of max l and max n vs primary mass
    fig_mass, axes_mass = plot_max_l_n_vs_mass_1x2(
        computed_max_l_mass,
        computed_max_n_mass,
        figsize=None,          # default (PRD_TEXT_W, 3.3)
        legend_loc="shared",   # one legend for both panels ("below" = one under each panel)
        legend_ncol=3,
        panel_labels=("(a)", "(b)"),
        label_map=subspace_text_labels,
    )
    save_figure(fig_mass, FIG_DIR / "max_l_n_vs_mass.pdf", overwrite=OVERWRITE)  # dpi/bbox from rcParams

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
