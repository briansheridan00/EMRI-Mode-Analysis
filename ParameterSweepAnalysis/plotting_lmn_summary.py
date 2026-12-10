### === Summary of the new mode set in (l, m) and (l, n) space ===
# Plots the new (reduced) mode set in (l, m) and (l, n) space with plot_lmn_summary_panel()
# (src/AnalysisCode/plotting_functions.py): the number of n modes per (l, m) cell and the
# containment depth l - |m| per (l, n) cell, with the modes of the extended mode set that lie
# outside the new mode set cross-hatched.
#
# The new mode set is taken from (MODE_SOURCE):
#   "sweep_reference" : full_modes_reference of the first new mode set sweep file, i.e. the
#                       modes the new mode set sweep was actually run with (default),
#   "containment_mask": full_modes_list.npy[global_merged_union_mask.npy], the containment
#                       modes made by creating_containment_mask.py.
# If the sweep file is missing, the containment mask is used. Both are compared and the
# number of shared modes printed. The plotted mode arrays are saved to a numpy (.npz) file.
#
# Unlike creating_containment_mask.py (which builds the mask and refuses to run once it
# exists), this script only plots, so it can be re-run at any time.
#
# Input files are set in ParameterSweepAnalysis/config.toml:
#   [new_mode_set] mask_file, modes_file          -> new mode set mask and extended mode list
#   [new_mode_set_results] sweep_files            -> new mode set sweep (first file used)
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/plotting_lmn_summary.py

from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import can_write, save_figure
from src.AnalysisCode.plotting_functions import PRD_COL_W, apply_plot_style, plot_lmn_summary_panel
from ParameterSweepAnalysis.config import (
    FIGURES_ROOT,
    NEW_MODE_SET_MASK_FILE,
    NEW_MODE_SET_MODES_FILE,
    OUTPUT_ROOT,
    OVERWRITE,
    SWEEP_FILES,
)
from ParameterSweepAnalysis.data_checks import ensure_inputs


### === Settings ===
MODE_SOURCE = "sweep_reference"  # "sweep_reference" or "containment_mask" (see above)

OUTPUT_DIR = OUTPUT_ROOT / "LmnSummary"   # saved mode arrays
FIG_DIR = FIGURES_ROOT / "LmnSummary"     # figure
# File names end in the mode source actually used: lmn_summary_modes_<source>.npz and
# lmn_summary_panel_<source>.pdf
SHOW_PLOTS = True  # plt.show() at the end (the figure is saved regardless)

# Plot
FIGSIZE = (PRD_COL_W * 1.4, 7.5)
CMAP_LM = "viridis"  # "Reds"
CMAP_LN = "viridis"  # "YlOrRd"

# Text size: the figure is FIGSIZE[0] / PRD_COL_W = 1.4 times the column width, so LaTeX
# shrinks it (and its text) by that factor when placed in one column. The "prd" style font
# sizes are multiplied by FONT_SCALE for this figure only, so that the labels appear at
# about the normal paper size (FONT_SCALE = 1.4) or larger (> 1.4).
FONT_SCALE = 1.4
_PRD_SIZES = {"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9}
LMN_RC = {key: size * FONT_SCALE for key, size in _PRD_SIZES.items()}

# Maximum number of tick labels per axis (integer ticks), so the larger labels do not overlap
MAX_TICKS = {"l": 12, "m": 9, "n": 10, "colorbar": 8}


### === Data ===
def shared_mode_mask(modes, reference_modes):
    """Boolean mask over `modes`: True where the (l, m, k, n) row is also in reference_modes."""
    modes = np.ascontiguousarray(modes, dtype=np.int64)
    reference_modes = np.ascontiguousarray(reference_modes, dtype=np.int64)
    row_dtype = np.dtype((np.void, modes.dtype.itemsize * modes.shape[1]))
    return np.isin(modes.view(row_dtype).ravel(), reference_modes.view(row_dtype).ravel())


def load_modes(mode_source=MODE_SOURCE):
    """Extended mode set, containment modes (from the mask) and the sweep's reference modes
    (None if the sweep file is missing). Returns (new_modes, extended_modes, containment_modes,
    sweep_reference_modes, used_source)."""
    extended_mask = np.load(NEW_MODE_SET_MASK_FILE)
    extended_modes = np.load(NEW_MODE_SET_MODES_FILE)
    containment_modes = extended_modes[extended_mask]
    print(f"Shape of extended modes: {np.shape(extended_modes)}")
    print(f"Shape of containment modes: {np.shape(containment_modes)}")

    sweep_reference_modes = None
    if len(SWEEP_FILES) > 0 and Path(SWEEP_FILES[0]).exists():
        with h5py.File(SWEEP_FILES[0], "r") as f:
            if "full_modes_reference" in f:
                sweep_reference_modes = np.array(f["full_modes_reference"])
        if sweep_reference_modes is not None:
            print(f"Shape of sweep reference modes ({Path(SWEEP_FILES[0]).name}): "
                  f"{np.shape(sweep_reference_modes)}")
            n_shared = int(np.sum(shared_mode_mask(sweep_reference_modes, containment_modes)))
            print(f"Sweep reference modes also in the containment modes: "
                  f"{n_shared} of {len(sweep_reference_modes)} "
                  f"(containment modes: {len(containment_modes)})")

    if mode_source == "sweep_reference" and sweep_reference_modes is not None:
        return extended_modes, containment_modes, sweep_reference_modes, sweep_reference_modes, mode_source
    if mode_source == "sweep_reference":
        print("Sweep reference modes not available: using the containment mask instead.")
    elif mode_source != "containment_mask":
        raise ValueError(f"Unknown MODE_SOURCE '{mode_source}' (use 'sweep_reference' or 'containment_mask').")
    return extended_modes, containment_modes, sweep_reference_modes, containment_modes, "containment_mask"


def save_modes(data_file, new_modes, extended_modes, containment_modes, sweep_reference_modes, used_source):
    """Save the plotted mode arrays (each (N, 4) with rows [l, m, k, n])."""
    if not can_write(data_file, OVERWRITE):
        return
    arrays = dict(
        new_modes=np.asarray(new_modes),
        extended_modes=np.asarray(extended_modes),
        containment_modes=np.asarray(containment_modes),
        mode_source=np.array(used_source),
    )
    if sweep_reference_modes is not None:
        arrays["sweep_reference_modes"] = np.asarray(sweep_reference_modes)
    np.savez_compressed(data_file, **arrays)
    print(f"Successfully saved: {data_file}")


### === Main ===
def main():
    # The new mode set mask / mode list are required (created if missing); the sweep files are optional
    ensure_inputs(sweep_files=False, new_mode_set=True)

    extended_modes, containment_modes, sweep_reference_modes, new_modes, used_source = load_modes(MODE_SOURCE)
    data_file = OUTPUT_DIR / f"lmn_summary_modes_{used_source}.npz"
    fig_file = FIG_DIR / f"lmn_summary_panel_{used_source}.pdf"
    save_modes(data_file, new_modes, extended_modes, containment_modes, sweep_reference_modes, used_source)

    # New mode set coloured, extended modes outside it hatched (larger text, see FONT_SCALE)
    apply_plot_style("prd")
    with plt.rc_context(LMN_RC):
        fig, (ax_lm, ax_ln) = plot_lmn_summary_panel(
            new_modes,
            selected_modes=None,
            extended_modes=extended_modes,
            figsize=FIGSIZE,
            cmap_lm=CMAP_LM,
            cmap_ln=CMAP_LN,
            super_title="",
            save_figure=False,  # saved below, after the ticks are thinned
            show=False,
        )
        # Fewer, integer tick labels so the larger labels do not overlap
        ax_lm.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS["l"], integer=True))
        ax_lm.yaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS["m"], integer=True))
        ax_ln.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS["l"], integer=True))
        ax_ln.yaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS["n"], integer=True))
        for cax in fig.axes:  # colorbars (one tick per integer value otherwise)
            if cax not in (ax_lm, ax_ln):
                cax.yaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS["colorbar"], integer=True))
        save_figure(fig, fig_file, overwrite=OVERWRITE, dpi=300, bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
