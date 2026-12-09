### === General analysis ===
# Smaller standalone analyses and figures for the paper:
#   * Effective threshold kappa_eff vs applied threshold kappa
#   * Mode occurrences over varying parameters: the (l, n) mode footprint of individual
#     samples as one or two parameters are varied with the others held (nearly) fixed
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/general_analysis.py

from pathlib import Path
import sys

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import csr_offsets, save_figure
from src.AnalysisCode.plotting_functions import PRD_COL_W, apply_plot_style
from ParameterSweepAnalysis.config import EXPLORATORY_SECTION, FIGURES_ROOT, OUTPUT_ROOT, OVERWRITE, SWEEP_FILES
from ParameterSweepAnalysis.data_checks import ensure_inputs


### === Settings ===
OUTPUT_DIR = OUTPUT_ROOT / "GeneralAnalysis"
FIG_DIR = FIGURES_ROOT / "GeneralAnalysis"
SHOW_PLOTS = True  # plt.show() at the end (figures are saved regardless)

# Effective threshold
k_cut = 1e-5  # Pre-cut threshold applied to the mode set
kappa_vals = np.logspace(-7, -1, num=50, base=10)

# --- Mode occurrences over varying parameters ---
sweep_res_locations = SWEEP_FILES  # new mode set results, one file per region (config.toml)
sweep_section_name = EXPLORATORY_SECTION
sweep_psd_key = "flat"  # "LISA_SNR"
sweep_threshold_idx = 2  # threshold / distance column of selected_mode_number_{psd_key}

# Relative tolerances: a sample is admissible only if |x - x_target| / |x_target| <= rtol
# for every targeted parameter; the admissible sample with the smallest combined
# relative distance is used.
# rtol_dict          -> tolerances on the fixed parameters
# varying_rtol_dict  -> tolerance on the parameter(s) varied in each panel
rtol_dict = {
    "a": 0.08,
    "e0": 0.08,
    "p0": 0.08,
    "log10_m1": 0.08,
    "theta": 0.15,
    "log10_m2": 0.15,
    "T_inspiral_yr": 0.15,
    }
varying_rtol_dict = {
    "a": 0.05,
    "e0": 0.05,
    "p0": 0.05,
    "log10_m1": 0.03,
    "theta": 0.15,
    "log10_m2": 0.15,
    }

# One dict per (stacked) panel. "vary" can be a single parameter or a tuple of
# parameters varied together; "values" then holds matching tuples.
sweep_panels = [
    {   # (a, p0) varied together
        "vary": ("a", "p0"),
        "values": [(0.35, 9.0), (0.65, 7.0), (0.9, 5.0), (0.95, 3.75), (0.998, 2.5)],
        "fixed": {"e0": 0.55, "log10_m1": 7.0, "theta": 1.57, "log10_m2": 1.0},
    },
    {   # e0
        "vary": "e0",
        "values": [0.15, 0.45, 0.65, 0.7, 0.75, 0.8],
        "fixed": {"a": 0.75, "p0": 7.0, "log10_m1": 7.0, "theta": 1.57, "log10_m2": 1.0},
    },
    {   # log10(m1) at fixed inspiral time (T_inspiral_sec converted to years)
        "vary": "log10_m1",
        "values": [5.0, 6.0, 6.5, 7.0, 7.5],
        "fixed": {"a": 0.9, "e0": 0.45, "T_inspiral_yr": 0.1, "theta": 1.57, "log10_m2": 1.0},
    },
]


### === Effective threshold kappa_eff ===
# The modes were pre-cut at kappa_cut from the true theoretical total, so applying a further
# threshold kappa gives an effective threshold kappa_eff = kappa + kappa_cut * (1 - kappa).
# Given our modes which were cut at 1e-5 from the true theoretical total, the highest accuracy
# we could recover is just above 1e-5; we would require kappa = 0 to recover kappa_eff = 1e-5
# exactly. For more lenient kappa we recover a stricter effective tolerance, since the modes
# required at this threshold sit within our perimeter of 1e-5 of the true total.
def effective_kappa(kappa, kappa_cut=1e-5):
    return kappa + kappa_cut * (1 - kappa)


def plot_effective_kappa(kappa_vals, kappa_cut=1e-5, figsize=None):
    """Effective threshold kappa_eff vs applied threshold kappa (single-column revtex4-2).
    Returns (fig, ax)."""
    if figsize is None:
        figsize = (PRD_COL_W, 2.4)
    eff_kappa_vals = effective_kappa(kappa_vals, kappa_cut=kappa_cut)

    # Single-column revtex4-2 figure; fonts/line widths come from the global rcParams
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    ax.plot(kappa_vals, eff_kappa_vals, color="C0", label=r"$\kappa_{\mathrm{eff}}$")
    ax.axvline(kappa_cut, color="C3", linestyle="--", linewidth=0.8,
               label=r"Pre-cut ($\kappa_{\mathrm{cut}} = 10^{-5}$)")
    ax.axhline(kappa_cut, color="0.5", linestyle=":", linewidth=0.8)

    ax.set_xscale("log", base=10)
    ax.set_yscale("log", base=10)
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel(r"$\kappa_{\mathrm{eff}}$")
    ax.tick_params(which="both", top=True, right=True)
    ax.grid(True, which="major", linestyle=":", linewidth=0.3, alpha=0.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="none")

    return fig, ax


### === Mode occurrences over varying parameters ===
# Parameters stored in every per_sample group. log10_m1, log10_m2 and T_inspiral_yr
# are derived on load.
BASE_PARAM_KEYS = ["a", "e0", "p0", "theta", "m1", "m2", "T_inspiral_sec"]
SECONDS_PER_YEAR = 365.25 * 24 * 3600


def load_sample_parameters(file_locations, section_name="exploratory"):
    """Loads the per-sample parameters from every HDF5 file into one flat table.

    Returns a dict of 1D arrays (one entry per sample across all files), with the
    extra keys 'log10_m1', 'log10_m2', 'T_inspiral_yr' (T_inspiral_sec converted to
    years), 'file_id' (index into file_locations) and 'local_idx' (row index of the
    sample inside its own file).
    """
    table = {k: [] for k in BASE_PARAM_KEYS}
    file_id, local_idx = [], []
    for i, loc in enumerate(file_locations):
        with h5py.File(loc, "r") as f:
            grp = f[section_name]["per_sample"]
            n = len(grp["a"])
            for k in BASE_PARAM_KEYS:
                table[k].append(grp[k][()])
        file_id.append(np.full(n, i, dtype=np.int32))
        local_idx.append(np.arange(n, dtype=np.int64))

    table = {k: np.concatenate(v) for k, v in table.items()}
    table["log10_m1"] = np.log10(table["m1"])
    table["log10_m2"] = np.log10(table["m2"])
    table["T_inspiral_yr"] = table["T_inspiral_sec"] / SECONDS_PER_YEAR
    table["file_id"] = np.concatenate(file_id)
    table["local_idx"] = np.concatenate(local_idx)
    return table


def find_nearest_sample_rtol(param_table, target, rtol_dict, default_rtol=0.05):
    """Finds the sample nearest to `target` in relative parameter distance.

    For every parameter p in `target` the relative deviation is
        delta_p = |x_p - target_p| / |target_p|.
    A sample is admissible only if delta_p <= rtol_p for every p (rtol_p taken from
    `rtol_dict`, falling back to `default_rtol`). Among admissible samples, the one
    minimising sqrt(sum_p delta_p^2) is returned.

    Returns (global_idx or None, rel_devs) where rel_devs maps each parameter to the
    relative deviation of the chosen sample (or of the overall nearest sample if no
    sample satisfies the tolerances, so you can see how far off it was).
    """
    n = len(param_table["a"])
    within = np.ones(n, dtype=bool)
    dist2 = np.zeros(n)
    rel = {}
    for p, t in target.items():
        if t == 0:
            raise ValueError(
                f"Target {p} = 0: relative tolerance is undefined at zero. "
                f"Use a small non-zero target value instead."
            )
        rel[p] = np.abs(param_table[p] - t) / abs(t)
        within &= rel[p] <= rtol_dict.get(p, default_rtol)
        dist2 += rel[p] ** 2

    if np.any(within):
        cand = np.flatnonzero(within)
        best = cand[np.argmin(dist2[cand])]
        return best, {p: float(rel[p][best]) for p in target}

    nearest = int(np.argmin(dist2))
    return None, {p: float(rel[p][nearest]) for p in target}


# Cache of (n_cols, offsets) per (file, section, psd_key) so the large
# selected_mode_indices dataset is only ever sliced, never read in full.
_MODE_OFFSET_CACHE = {}


def extract_sample_modes(
    file_loc,
    sample_idx,
    psd_key="LISA_SNR",
    threshold_idx=0,
    section_name="exploratory",
):
    """Returns the (l, m, k, n) reference modes selected for one sample at the given
    threshold / distance column(s) of selected_mode_number_{psd_key}."""
    key = (str(file_loc), section_name, psd_key)
    with h5py.File(file_loc, "r") as f:
        sec = f[section_name]["per_sample"]
        if key not in _MODE_OFFSET_CACHE:
            counts = sec[f"selected_mode_number_{psd_key}"][...]
            _, offsets = csr_offsets(counts)
            _MODE_OFFSET_CACHE[key] = (counts.shape[1], offsets)
        n_cols, offsets = _MODE_OFFSET_CACHE[key]

        indices_ds = sec[f"selected_mode_indices_{psd_key}"]
        th_indices = np.atleast_1d(threshold_idx)
        mode_indices = set()
        for t_idx in th_indices:
            flat_pos = sample_idx * n_cols + int(t_idx)
            start, stop = offsets[flat_pos], offsets[flat_pos + 1]
            if stop > start:
                mode_indices.update(indices_ds[start:stop].tolist())

        if not mode_indices:
            return np.empty((0, 4), dtype=int)
        return f["full_modes_reference"][()][sorted(mode_indices)]


PARAM_SYMBOLS = {
    "a": r"$a$", "e0": r"$e_0$", "p0": r"$p_0$",
    "log10_m1": r"$\log_{10}(m_1)$", "log10_m2": r"$\log_{10}(m_2)$",
    "theta": r"$\theta$", "m1": r"$m_1$", "m2": r"$m_2$",
    "T_inspiral_yr": r"$T_{\rm insp}$ [yr]",
}


def plot_parameter_sweep_panels(
    file_locations,
    panels,
    rtol_dict=None,
    varying_rtol_dict=None,
    default_rtol=0.05,
    psd_key="LISA_SNR",
    threshold_idx=0,
    section_name="exploratory",
    param_table=None,
    cmap_name="viridis",
    l_range=(2, 24),
    n_range=(-200, 200),
    figsize=None,  # defaults to (PRD_COL_W, 1.85 * n_panels + 0.35)
    show_titles=False,  # titles are redundant with the colourbar labels; use the caption
    panel_labels=("(a)", "(b)", "(c)", "(d)", "(e)", "(f)"),
    cbar_label_suffix="",  # e.g. " (nearest sample)"
    show_grid=False,
):
    """Stacked (N x 1) single-column (revtex4-2) plot of the (l, n) mode footprint
    (projected over m and k), one panel per entry of `panels`.

    Each panel is a dict:
        "vary":   parameter name, or tuple of names varied together, e.g. ("a", "p0")
        "values": list of values (or of tuples matching "vary"), one per sample
        "fixed":  dict of fixed parameter targets, e.g. {"e0": 0.35, "T_inspiral_yr": 0.5}
        "title":  optional title (default "Varying <symbols>"), shown if show_titles
        "sort_by": optional parameter used to order the samples (default: the first
                   varied parameter, e.g. "a" for ("a", "p0"))

    For each value, the nearest sample is chosen with `find_nearest_sample_rtol`
    using the target {varied: value(s), **fixed}. Fixed parameters use `rtol_dict`;
    the varied parameter(s) use `varying_rtol_dict`. Any loaded parameter can be
    used, including 'theta', 'log10_m2' and 'T_inspiral_yr'.

    Each (l, n) cell is coloured by the chosen sample of the smallest mode set
    containing it (samples are drawn largest-footprint first), so nested
    footprints are all visible. Colours and colourbar ticks run from the smallest
    to the largest *sample* value of `sort_by`, and show the actual sample values.
    l_range, n_range: fixed (inclusive) axis ranges shared by all panels; modes
    outside them are not drawn.
    Font sizes are inherited from the global rcParams.
    Returns (fig, axes, selections).
    """
    if isinstance(file_locations, (str, Path)):
        file_locations = [file_locations]
    file_locations = list(file_locations)

    if param_table is None:
        param_table = load_sample_parameters(file_locations, section_name)
    if rtol_dict is None:
        rtol_dict = {}
    if varying_rtol_dict is None:
        varying_rtol_dict = {}
    if figsize is None:
        figsize = (PRD_COL_W, 1.85 * len(panels) + 0.35)

    small_fs = mpl.font_manager.FontProperties(
        size=mpl.rcParams["ytick.labelsize"]).get_size_in_points() - 1

    fig, axes = plt.subplots(len(panels), 1, figsize=figsize, sharex=True,
                             constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.02)
    axes = axes[:, 0]

    all_l = np.arange(l_range[0], l_range[1] + 1)
    all_n = np.arange(n_range[0], n_range[1] + 1)
    extent = [all_l[0] - 0.5, all_l[-1] + 0.5, all_n[0] - 0.5, all_n[-1] + 0.5]

    selections = []
    print_keys = ["a", "e0", "p0", "log10_m1", "log10_m2", "theta", "T_inspiral_yr"]

    for p_i, (ax, panel) in enumerate(zip(axes, panels)):
        vary = panel["vary"]
        vary = (vary,) if isinstance(vary, str) else tuple(vary)
        fixed_p = panel.get("fixed", {})
        print(f"\n=== Varying {vary} | fixed {fixed_p} ===")

        chosen = []
        for val in panel["values"]:
            val = tuple(np.atleast_1d(val).astype(float))
            if len(val) != len(vary):
                raise ValueError(f"Value {val} does not match varied parameters {vary}")
            target = {**fixed_p, **dict(zip(vary, val))}
            rtols = {**rtol_dict,
                     **{p: varying_rtol_dict.get(p, default_rtol) for p in vary}}
            g_idx, rel = find_nearest_sample_rtol(param_table, target, rtols, default_rtol)
            val_str = ", ".join(f"{p}={v:g}" for p, v in zip(vary, val))
            if g_idx is None:
                devs = ", ".join(f"{k}: {v:.3g}" for k, v in rel.items())
                print(f"  {val_str}: no sample within rtol "
                      f"(nearest sample rel. devs: {devs}) -> skipped")
                continue

            if any(c["global_idx"] == g_idx for c in chosen):
                print(f"  WARNING: {val_str} reuses a sample already chosen in this "
                      f"panel - consider a tighter varying_rtol for {vary}")
            loc = file_locations[param_table["file_id"][g_idx]]
            modes = extract_sample_modes(
                loc, int(param_table["local_idx"][g_idx]),
                psd_key=psd_key, threshold_idx=threshold_idx,
                section_name=section_name,
            )
            sample_vals = {k: float(param_table[k][g_idx]) for k in print_keys}
            chosen.append({
                "target": dict(zip(vary, val)), "sample": sample_vals,
                "modes": modes, "rel_dev": rel, "file": loc,
                "local_idx": int(param_table["local_idx"][g_idx]),
                "global_idx": int(g_idx),
            })
            print(f"  target {val_str}: " +
                  ", ".join(f"{k}={v:.4g}" for k, v in sample_vals.items()) +
                  f" | max rel dev={max(rel.values()):.3g} | n_modes={len(modes)}"
                  f" | {Path(loc).name}[{param_table['local_idx'][g_idx]}]")
        # Order samples smallest -> largest in the sort parameter (actual sample values).
        sort_by = panel.get("sort_by", vary[0])
        chosen.sort(key=lambda c: c["sample"][sort_by] if sort_by in c["sample"]
                    else float(param_table[sort_by][c["global_idx"]]))
        selections.append({"vary": vary, "fixed": fixed_p, "chosen": chosen})

        # Colour index = sorted order (smallest -> largest); draw biggest footprint first.
        mode_grid = np.zeros((len(all_n), len(all_l)), dtype=int)
        for order in sorted(range(len(chosen)), key=lambda i: -len(chosen[i]["modes"])):
            modes = chosen[order]["modes"]
            in_range = (
                (modes[:, 0] >= all_l[0]) & (modes[:, 0] <= all_l[-1])
                & (modes[:, 3] >= all_n[0]) & (modes[:, 3] <= all_n[-1])
            )
            modes = modes[in_range]
            if len(modes):
                mode_grid[modes[:, 3] - all_n[0], modes[:, 0] - all_l[0]] = order + 1

        n_levels = max(1, len(chosen))
        colors = [plt.get_cmap(cmap_name)(i / max(1, n_levels - 1)) for i in range(n_levels)]
        cmap_custom = ListedColormap(["#f8f8f8"] + colors)
        norm_custom = BoundaryNorm(np.arange(-0.5, n_levels + 1.5, 1), cmap_custom.N)

        pm = ax.imshow(
            mode_grid, origin="lower", cmap=cmap_custom, norm=norm_custom,
            aspect="auto", interpolation="none", extent=extent,
        )
        sym = ", ".join(PARAM_SYMBOLS.get(p, p) for p in vary)
        if show_titles:
            default_title = f"Varying ({sym})" if len(vary) > 1 else f"Varying {sym}"
            ax.set_title(panel.get("title", default_title), pad=3)
        ax.set_ylabel(r"$n$")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.tick_params(which="both", top=True, right=True)
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
        ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(1))
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(50))
        ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())
        if show_grid:
            ax.grid(True, linestyle=":", linewidth=0.3, alpha=0.5)

        if panel_labels and p_i < len(panel_labels):
            ax.text(0.025, 0.95, panel_labels[p_i], transform=ax.transAxes,
                    ha="left", va="top", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))

        if chosen:
            cbar = fig.colorbar(pm, ax=ax, ticks=np.arange(1, len(chosen) + 1),
                                fraction=0.05, pad=0.02, aspect=30)
            if len(vary) > 1:
                labels = ["(" + ", ".join(f"{c['sample'][p]:.3g}" for p in vary) + ")"
                          for c in chosen]
            else:
                labels = [f"{c['sample'][vary[0]]:.3g}" for c in chosen]
            cbar.set_ticklabels(labels)
            cbar.ax.set_ylim(0.5, len(chosen) + 0.5)
            cbar.ax.minorticks_off()
            cbar.ax.tick_params(length=0, labelsize=small_fs)
            cbar_sym = f"({sym})" if len(vary) > 1 else sym
            cbar.set_label(f"{cbar_sym}{cbar_label_suffix}")

    axes[-1].set_xlabel(r"$l$")

    return fig, axes, selections


### === Run ===
def main():
    # Check the input data are in place (generate what can be generated)
    ensure_inputs(sweep_files=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    # Effective threshold
    print(f"kappa_eff(1e-7) with kappa_cut = {k_cut:g}: {effective_kappa(1e-7, kappa_cut=k_cut)}")
    fig, ax = plot_effective_kappa(kappa_vals, kappa_cut=k_cut)
    save_figure(fig, FIG_DIR / "effective_kappa.pdf", overwrite=OVERWRITE)  # dpi/bbox/pad from rcParams

    # Mode occurrences over varying parameters
    # Load all per-sample parameters once (re-used across calls while tuning the plot).
    param_table = load_sample_parameters(sweep_res_locations, section_name=sweep_section_name)
    fig, axes, selections = plot_parameter_sweep_panels(
        file_locations=sweep_res_locations,
        panels=sweep_panels,
        rtol_dict=rtol_dict,
        varying_rtol_dict=varying_rtol_dict,
        default_rtol=0.05,
        psd_key=sweep_psd_key,
        threshold_idx=sweep_threshold_idx,
        section_name=sweep_section_name,
        param_table=param_table,
        figsize=None,  # default (PRD_COL_W, 1.85 * n_panels + 0.35), single column
        n_range=(-200, 200),  # tighten (e.g. (-75, 150)) to give the footprints more room
    )
    save_figure(fig, FIG_DIR / "parameter_sweep_mode_occurrences.pdf", overwrite=OVERWRITE)  # dpi/bbox/pad from rcParams

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
