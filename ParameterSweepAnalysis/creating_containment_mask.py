### === Containment mask: union of occurring modes over the parameter sweep ===
# Builds the union (containment) mask of all modes selected over the parameter-sweep results
# (src/SearchCode/parameter_sweep.py), merged across several region files and both PSD curves:
#   * flat PSD:  modes selected at power thresholds >= target_th_flat,
#   * LISA_SNR:  modes selected at luminosity distances >= target_dist_lisa_snr (Gpc).
# The n-mode gaps of each active (l, m, k) group are then filled, and a buffer of n_buffer
# modes is added below n_min and above n_max of each group (for the equatorial (KerrEccEq)
# modes k = 0, so each group is one (l, m) pair: 2 * n_buffer extra modes per (l, m)).
# The mask is saved as numpy (.npy) files together with the full reference mode list. The
# containment modes are then plotted in (l, m) and (l, n), with the rest of the extended
# mode set hatched.
#
# Input / output files and the accuracy targets are set in ParameterSweepAnalysis/config.toml:
#   [extended_mode_set] sweep_files -> parameter-sweep results over the extended mode set
#   [new_mode_set] mask_file, modes_file -> where the new mode set is saved
#
# Samples can be filtered on their parameters with PARAM_BOUNDS (see get_matching_indices()
# in src/AnalysisCode/global_utility_functions.py for the accepted formats); no filter is applied by default.
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/creating_containment_mask.py

from pathlib import Path
import sys
import time

import h5py
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import (
    can_write,
    csr_offsets,
    get_matching_indices,
    require_new_files,
    require_paths,
)
from src.AnalysisCode.plotting_functions import PRD_COL_W, apply_plot_style, plot_lmn_summary_panel
from ParameterSweepAnalysis.config import (
    EXTENDED_SECTION,
    EXTENDED_SWEEP_FILES,
    N_BUFFER,
    NEW_MODE_SET_MASK_FILE,
    NEW_MODE_SET_MODES_FILE,
    NEW_MODE_SET_OVERWRITE,
    FIGURES_ROOT,
    OUTPUT_ROOT,
    OVERWRITE,
    TARGET_DIST_LISA_SNR,
    TARGET_TH_FLAT,
)


### === Settings ===
# Parameter-sweep results over the extended mode set (from config.toml)
sweep_res_locations = EXTENDED_SWEEP_FILES

# Parameter filtering (empty -> no filtering, all samples used). Examples of the formats:
PARAM_BOUNDS = {
    #"m1": (0.0, 1e7),
    #"e0": (0.0, 0.5),
    # "p0": 10.0,
    # "theta": {"val": np.pi/2, "atol": 0.1},
}

# Accuracy targets and n buffer (from config.toml):
#   TARGET_TH_FLAT       -> smallest power threshold included (flat PSD)
#   TARGET_DIST_LISA_SNR -> smallest luminosity distance [Gpc] included (LISA_SNR PSD)
#   N_BUFFER             -> extra n modes added below n_min and above n_max per (l, m, k)
SECTION_NAME = EXTENDED_SECTION
CHUNK_SIZE = 20000

# Output (numpy files, locations from config.toml)
MASK_FILE = NEW_MODE_SET_MASK_FILE
FULL_MODES_FILE = NEW_MODE_SET_MODES_FILE

# Figure of the containment modes
FIG_DIR = FIGURES_ROOT / "ContainmentMasks"
CONTAINMENT_MODES_FIG = FIG_DIR / "containment_modes.pdf"
SHOW_PLOTS = True  # plt.show() at the end (the figure is saved regardless)


### === Functions ===
def process_psd_union_chunked(
    grp,
    psd_key,
    target_idxs,
    matching_indices,
    union_mask_out,
    chunk_size=20000,
):
    """Processes a specific PSD curve in bounded memory chunks and updates union_mask_out."""
    if len(matching_indices) == 0 or len(target_idxs) == 0:
        return

    # Load mode counts (small: ~31 MB for 500k samples)
    counts = grp[f"selected_mode_number_{psd_key}"][()]  # (n_samples, n_cols)
    indices_ds = grp[
        f"selected_mode_indices_{psd_key}"
    ]  # Disk handle (no RAM load)

    n_cols = counts.shape[1]

    # Cumulative offsets for flattened index access
    flat_counts, offsets = csr_offsets(counts)

    n_matches = len(matching_indices)

    # Chunk processing over matching sample indices
    for start_i in range(0, n_matches, chunk_size):
        chunk_samples = matching_indices[start_i : start_i + chunk_size]

        # Calculate flattened positions for (sample_idx, target_idx) pairs
        flat_positions = (
            chunk_samples[:, None] * n_cols + target_idxs[None, :]
        ).ravel()

        starts = offsets[flat_positions]
        cnts = flat_counts[flat_positions]

        valid = cnts > 0
        if not np.any(valid):
            continue

        valid_starts = starts[valid]
        valid_cnts = cnts[valid]

        min_s = np.min(valid_starts)
        max_e = np.max(valid_starts + valid_cnts)

        # Slice contiguous range from HDF5 disk
        disk_slice = indices_ds[min_s:max_e]
        rel_starts = valid_starts - min_s

        # Apply active mode indices to global boolean mask
        for s_rel, c in zip(rel_starts, valid_cnts):
            union_mask_out[disk_slice[s_rel : s_rel + c]] = True


def fill_n_mode_gaps(full_modes, union_mask, n_buffer=0):
    """Vectorized filling of n-mode gaps between min_n and max_n for active (l, m, k) groups.

    With n_buffer > 0, every active group is also extended to
    min_n - n_buffer <= n <= max_n + n_buffer, i.e. a buffer of n_buffer modes below and above
    the selected n range (for equatorial modes k = 0, so 2 * n_buffer extra modes per (l, m)).
    Only modes present in full_modes can be added.
    """
    if not np.any(union_mask):
        return union_mask.copy()

    group_keys = full_modes[:, :3]  # Columns [l, m, k]
    n_vals = full_modes[:, 3]  # Column [n]

    # Map all reference modes to integer group IDs (l, m, k)
    _, all_grp_ids = np.unique(group_keys, axis=0, return_inverse=True)
    num_groups = np.max(all_grp_ids) + 1

    # Extract active modes
    active_grp_ids = all_grp_ids[union_mask]
    active_n = n_vals[union_mask]

    # Compute min_n and max_n per active group ID in linear time
    group_min_n = np.full(num_groups, np.inf)
    group_max_n = np.full(num_groups, -np.inf)
    np.minimum.at(group_min_n, active_grp_ids, active_n)
    np.maximum.at(group_max_n, active_grp_ids, active_n)

    # Vectorized check across all reference modes simultaneously
    mode_min_n = group_min_n[all_grp_ids]
    mode_max_n = group_max_n[all_grp_ids]

    return (n_vals >= mode_min_n - n_buffer) & (n_vals <= mode_max_n + n_buffer)


def report_n_buffer(full_modes, filled_mask, buffered_mask, n_buffer):
    """Print how many buffer modes were added, and how many (l, m, k) groups could not get
    the full buffer because the extended mode set ends within n_buffer of n_min / n_max."""
    n_added = int(np.sum(buffered_mask & ~filled_mask))
    n_groups = len(np.unique(full_modes[filled_mask][:, :3], axis=0)) if np.any(filled_mask) else 0
    print(f"n buffer: +/-{n_buffer} modes per (l, m, k) group -> {n_added} modes added "
          f"(maximum {2 * n_buffer * n_groups} for {n_groups} groups)")
    if n_added < 2 * n_buffer * n_groups:
        print("  Some groups reach the edge of the extended mode set in n; the buffer is "
              "truncated there (no modes exist beyond the extended set).")


def compute_merged_multi_file_union(
    file_locations,
    param_bounds,
    target_th_flat=1e-5,
    target_dist_lisa_snr=0.25,
    section_name="exploratory",
    chunk_size=20000,
    n_buffer=2,
):
    """Aggregates union mask across files and PSDs with zero-copy post-processing.
    Returns (global_merged_union_mask, selected_merged_modes, full_modes)."""
    # 1. Read metadata from first file
    with h5py.File(file_locations[0], "r") as f:
        full_modes = np.array(f["full_modes_reference"])
        thresholds = np.array(f["thresholds"])
        distances = np.array(f["snr_distances_gpc"])

    num_total_modes = len(full_modes)
    th_idxs_flat = np.where(thresholds >= target_th_flat)[0]
    dist_idxs_snr = np.where(distances >= target_dist_lisa_snr)[0]

    global_merged_union_mask = np.zeros(num_total_modes, dtype=bool)
    total_evaluated_samples = 0

    # 2. Iterate across all region files
    for loc in file_locations:
        with h5py.File(loc, "r") as f:
            sec_per_sample = f[section_name]["per_sample"]

            # Filter sample indices matching bounds
            valid_sample_indices = get_matching_indices(
                sec_per_sample, param_bounds
            )
            total_evaluated_samples += len(valid_sample_indices)

            if len(valid_sample_indices) == 0:
                continue

            # Process Flat PSD
            process_psd_union_chunked(
                grp=sec_per_sample,
                psd_key="flat",
                target_idxs=th_idxs_flat,
                matching_indices=valid_sample_indices,
                union_mask_out=global_merged_union_mask,
                chunk_size=chunk_size,
            )

            # Process LISA_SNR PSD
            process_psd_union_chunked(
                grp=sec_per_sample,
                psd_key="LISA_SNR",
                target_idxs=dist_idxs_snr,
                matching_indices=valid_sample_indices,
                union_mask_out=global_merged_union_mask,
                chunk_size=chunk_size,
            )

    # 3. Vectorized n-filling post-processing, then the +/- n_buffer modes per group
    selected_raw = int(np.sum(global_merged_union_mask))
    filled_mask = fill_n_mode_gaps(full_modes, global_merged_union_mask)
    global_merged_union_mask = fill_n_mode_gaps(
        full_modes, global_merged_union_mask, n_buffer=n_buffer
    )
    print(f"Selected modes: {selected_raw}, after filling n gaps: {int(np.sum(filled_mask))}")
    report_n_buffer(full_modes, filled_mask, global_merged_union_mask, n_buffer)
    selected_merged_modes = full_modes[global_merged_union_mask]

    # --- SUMMARY OUTPUTS ---
    print("--- Merged Global Union Summary ---")
    print(f"Total Reference Modes:        {num_total_modes}")
    print(f"Filtered Samples Evaluated:   {total_evaluated_samples}")
    print(f"Selected Merged Union Modes: {np.sum(global_merged_union_mask)}")
    if len(selected_merged_modes) > 0:
        print(
            f"Max l Retained:               {np.max(selected_merged_modes[:, 0])}"
        )

    return global_merged_union_mask, selected_merged_modes, full_modes


### === Run: compute and save the containment mask ===
def main():
    require_paths(sweep_res_locations, "extended mode set results ([extended_mode_set] sweep_files)")
    # Do not silently replace a saved new mode set
    require_new_files([MASK_FILE, FULL_MODES_FILE], NEW_MODE_SET_OVERWRITE,
                      "The new mode set ([new_mode_set] overwrite in config.toml)")

    start_time = time.time()
    global_merged_union_mask, selected_merged_modes, full_modes = compute_merged_multi_file_union(
        sweep_res_locations,
        PARAM_BOUNDS,
        target_th_flat=TARGET_TH_FLAT,
        target_dist_lisa_snr=TARGET_DIST_LISA_SNR,
        section_name=SECTION_NAME,
        chunk_size=CHUNK_SIZE,
        n_buffer=N_BUFFER,
    )
    print(f"Evaluation time: {time.time() - start_time}")

    # Save the containment mask (boolean over full_modes) and the full reference mode list
    # (both checked above by require_new_files, which also creates their folders)
    np.save(MASK_FILE, global_merged_union_mask)
    print(f"Successfully saved: {MASK_FILE}")
    np.save(FULL_MODES_FILE, full_modes)
    print(f"Successfully saved: {FULL_MODES_FILE}")

    # Plot the containment modes, with the extended modes outside them hatched
    apply_plot_style("prd")
    save_containment_fig = can_write(CONTAINMENT_MODES_FIG, OVERWRITE)
    plot_lmn_summary_panel(
        selected_merged_modes,      # containment modes
        selected_modes=None,
        extended_modes=full_modes,  # full extended mode set
        figsize=(PRD_COL_W*1.4, 7.5),
        cmap_lm="viridis", #"Reds",
        cmap_ln="viridis", #"YlOrRd",
        super_title=f"", #f"Full reduced mode set - shape {np.shape(selected_merged_modes)}",
        save_figure=save_containment_fig,
        save_filename=CONTAINMENT_MODES_FIG,
        show=False,
    )
    if save_containment_fig:
        print(f"Successfully saved: {CONTAINMENT_MODES_FIG}")

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
