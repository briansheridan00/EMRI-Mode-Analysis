### === Validation statistics of the containment modes ===
# Checks the containment modes against the independent "validation" samples of each region
# file: a sample fails if any of its selected modes lies outside the containment modes (strict
# containment, as in occurrence_coverage_computation.py). For every threshold (flat PSD) /
# luminosity distance (LISA PSD) level, the number of failures k out of N samples gives a
# Clopper-Pearson exact upper bound on the breach rate,
#     p_upper = BetaQuantile(C; k + 1, N - k),
# at each confidence level C, and the corresponding coverage 100 * (1 - p_upper) %.
# The results for each region are written to a text file.
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/validation_statistics.py

from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import can_write, load_eps_array
from ParameterSweepAnalysis.config import (
    NEW_MODE_SET_MASK_FILE,
    NEW_MODE_SET_MODES_FILE,
    OUTPUT_ROOT,
    OVERWRITE,
    SWEEP_FILES,
    VALIDATION_SECTION,
)
from ParameterSweepAnalysis.occurrence_coverage_computation import (
    evaluate_all_eps_containment_strict,
    load_containment_modes_mask,
    mask_hash,
)
from ParameterSweepAnalysis.data_checks import ensure_inputs


### === Settings ===
# Sweep files for the validation testing (each region is evaluated separately; config.toml)
sweep_res_locations_validation = SWEEP_FILES
section_name = VALIDATION_SECTION
PSD_KEYS = ["flat", "LISA_SNR"]
CONFIDENCE_LEVELS = [0.95, 0.99]  # e.g. [0.95, 0.97, 0.99, 0.999, 0.9999]
CHUNK_SIZE = 5000

# Output text file and containment caches (one .npz per region file and PSD key)
OUTPUT_DIR = OUTPUT_ROOT / "ValidationStatistics"
OUTPUT_FILE = OUTPUT_DIR / "validation_statistics.txt"


### === Functions ===
def load_or_compute_file_containment(
    loc,
    merged_union_mask,
    psd_key,
    section_name="validation",
    chunk_size=5000,
    save_dir=OUTPUT_DIR,
):
    """(n_samples, n_eps) strict containment of one sweep file, loaded from the .npz cache in
    save_dir if present, otherwise computed and saved (save_dir=None -> no caching)."""
    if save_dir is None:
        return evaluate_all_eps_containment_strict(
            sweep_res_loc=loc,
            section_name=section_name,
            global_merged_union_mask=merged_union_mask,
            psd_key=psd_key,
            chunk_size=chunk_size,
        )
    # Short hash of the mode mask so a different mask gives a different file
    path = Path(save_dir) / (
        f"validation_containment_{Path(loc).stem}_{psd_key}_{section_name}"
        f"_mask{mask_hash(merged_union_mask)}.npz"
    )
    if path.exists():
        print(f"Loading validation containment from {path}")
        with np.load(path, allow_pickle=False) as f:
            return f["contained"]
    contained = evaluate_all_eps_containment_strict(
        sweep_res_loc=loc,
        section_name=section_name,
        global_merged_union_mask=merged_union_mask,
        psd_key=psd_key,
        chunk_size=chunk_size,
    )
    if can_write(path, OVERWRITE):
        np.savez_compressed(path, contained=contained)
        print(f"Saved validation containment to {path}")
    return contained


def run_validation_analysis(
    merged_union_mask,
    sweep_res_locs,
    section_name="validation",
    psd_keys=None,
    confidence_levels=None,
    chunk_size=5000,
    save_dir=OUTPUT_DIR,
):
    """Evaluates strict containment across multiple sweep files and PSD keys,

    then computes Clopper-Pearson exact upper bounds for the breach rate.
    Returns (results_containment, validation_stats): per PSD key, the combined
    (n_samples, n_eps) containment array and a DataFrame with one row per eps level.
    """
    if psd_keys is None:
        psd_keys = ["flat", "LISA_SNR"]
    if confidence_levels is None:
        confidence_levels = [0.95, 0.97, 0.99, 0.999, 0.9999, 0.99999]

    results_containment = {}
    validation_stats = {}

    for psd_key in psd_keys:
        file_containment_list = []

        # 1. Accumulate containment results across all files
        for loc in sweep_res_locs:
            # Cached per file / PSD key (save_dir=None -> always recompute, no caching)
            file_contained = load_or_compute_file_containment(
                loc,
                merged_union_mask,
                psd_key,
                section_name=section_name,
                chunk_size=chunk_size,
                save_dir=save_dir,
            )
            file_containment_list.append(file_contained)
        # Threshold (flat) or distance (LISA) levels
        eps_arr = load_eps_array(sweep_res_locs[0], psd_key)

        # Concatenate along sample axis (axis 0) to form a continuous array
        combined_contained = np.vstack(file_containment_list)
        results_containment[psd_key] = combined_contained

        N_samples, n_eps = combined_contained.shape

        # 2. Compute Clopper-Pearson upper bounds for each epsilon level
        # Failure (X=1) means contained is False (uncontained mode)
        failures = np.sum(~combined_contained, axis=0)  # shape: (n_eps,)

        stats_records = []
        for e_idx in range(n_eps):
            k = failures[e_idx]
            N = N_samples

            row_data = {"eps_val": eps_arr[e_idx], "failures": k, "total_samples": N}

            for c in confidence_levels:
                # Clopper-Pearson exact upper bound using Beta distribution quantile
                # p_upper = BetaQuantile(C; k + 1, N - k)
                # Note: scipy's beta.ppf takes parameters (a, b, loc, scale)
                p_upper = beta.ppf(c, k + 1, N - k)
                row_data[f"p_upper_C_{c}"] = p_upper
                # Coverage percentage: 100 * (1 - p_upper)
                row_data[f"coverage_pct_C_{c}"] = 100 * (1 - p_upper)

            stats_records.append(row_data)

        validation_stats[psd_key] = pd.DataFrame(stats_records)

    return results_containment, validation_stats


def run_validation_per_region(
    merged_union_mask,
    file_locations,
    section_name="validation",
    psd_keys=None,
    confidence_levels=None,
    chunk_size=5000,
):
    """run_validation_analysis() for each region file separately.
    Returns (validation_containment_dict, validation_results_dict) keyed by region name."""
    validation_containment_dict = {}
    validation_results_dict = {}

    for loc in file_locations:
        region_name = Path(loc).stem.split("_")[-1]  # e.g. "region1"
        print(f"\n===== Running analysis for Region {region_name} =====")
        result_containment, result_validation = run_validation_analysis(
            merged_union_mask,
            [loc],
            section_name=section_name,
            psd_keys=psd_keys,
            confidence_levels=confidence_levels,
            chunk_size=chunk_size,
        )
        validation_containment_dict[region_name] = result_containment
        validation_results_dict[region_name] = result_validation

    return validation_containment_dict, validation_results_dict


def write_validation_report(validation_results_dict, output_file, header_lines=(), overwrite=False):
    """Write the per-region, per-PSD validation tables to a text file
    (an existing file is kept unless overwrite is True)."""
    if not can_write(output_file, overwrite):
        return
    eps_labels = {"flat": "eps_val = power threshold", "LISA_SNR": "eps_val = luminosity distance (Gpc)"}
    with open(output_file, "w") as fh:
        fh.write("Validation statistics: Clopper-Pearson upper bounds on the breach rate\n")
        fh.write(f"Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        for line in header_lines:
            fh.write(f"{line}\n")
        for region_name, stats_by_psd in validation_results_dict.items():
            fh.write(f"\n{'=' * 100}\nRegion: {region_name}\n{'=' * 100}\n")
            for psd_key, df in stats_by_psd.items():
                fh.write(f"\n--- PSD: {psd_key} ({eps_labels.get(psd_key, 'eps_val')}) ---\n")
                fh.write(df.to_string(index=False))
                fh.write("\n")
    print(f"Successfully saved: {output_file}")


### === Run ===
def main():
    # Check the input data are in place (generate what can be generated)
    ensure_inputs(sweep_files=True, new_mode_set=True)

    # Containment modes mapped onto the sweep mode list
    containment_modes_mask = load_containment_modes_mask(
        NEW_MODE_SET_MASK_FILE, NEW_MODE_SET_MODES_FILE, sweep_res_locations_validation[0]
    )

    _, validation_results_dict = run_validation_per_region(
        containment_modes_mask,
        sweep_res_locations_validation,
        section_name=section_name,
        psd_keys=PSD_KEYS,
        confidence_levels=CONFIDENCE_LEVELS,
        chunk_size=CHUNK_SIZE,
    )

    for region_name, stats_by_psd in validation_results_dict.items():
        for psd_key, df in stats_by_psd.items():
            print(f"\n[{region_name}] {psd_key}")
            print(df.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_validation_report(
        validation_results_dict,
        OUTPUT_FILE,
        header_lines=(
            f"Section: {section_name}",
            f"Containment modes: {int(np.sum(containment_modes_mask))} (from {NEW_MODE_SET_MASK_FILE.name})",
            f"Confidence levels: {CONFIDENCE_LEVELS}",
        ),
        overwrite=OVERWRITE,
    )


if __name__ == "__main__":
    main()
