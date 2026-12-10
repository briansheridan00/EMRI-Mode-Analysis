### === Waveforms configuration ===
# Loads config.toml (in this folder) once and exposes the data-file location and settings
# shared by the scripts in Waveforms (waveform_sweep_over_parameters.py, which writes the
# waveform data file, and waveform_data_analysis.py, mismatch_kappa0_vs_snr.py and
# plot_effective_vs_full_snr.py, which read it). Edit config.toml, not this file.

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import config_path, load_config

CONFIG_FILE = Path(__file__).with_name("config.toml")
CONFIG = load_config(CONFIG_FILE)

# --- Default data locations (Data/ folder in the project root) ---
# Used when the matching config.toml entry is empty or missing.
WAVEFORM_DATA_DIR = "Data/waveform_data"
DEFAULT_WAVEFORM_DATA_FILE_NAME = "waveform_sweep_results_random.h5"
DEFAULT_FIGURES_ROOT = "Data/Figures/Waveforms"
DEFAULT_RESULTS_ROOT = "Data/waveform_results"

# --- Output ---
OVERWRITE = bool(CONFIG["output"].get("overwrite", False))  # replace existing files
FIGURES_ROOT = config_path(CONFIG["output"].get("figures_dir"), default=DEFAULT_FIGURES_ROOT)
RESULTS_ROOT = config_path(CONFIG["output"].get("root_dir"), default=DEFAULT_RESULTS_ROOT)

def _data_file(section, key, default_name):
    """Full path from <key>_file if given, else Data/waveform_data/<key>_file_name."""
    name = section.get(f"{key}_file_name") or default_name
    return config_path(section.get(f"{key}_file"), default=f"{WAVEFORM_DATA_DIR}/{name}")


# --- Waveform data files (read by the analysis / plotting scripts) ---
_runs = CONFIG["waveform_snr_runs"]
# Main waveform runs (thresholds 1e-5 ... 1e-1)
WAVEFORM_DATA_FILE_NAME = _runs.get("data_file_name") or DEFAULT_WAVEFORM_DATA_FILE_NAME
WAVEFORM_DATA_FILE = _data_file(_runs, "data", DEFAULT_WAVEFORM_DATA_FILE_NAME)
# Waveform runs including the power threshold kappa = 0
KAPPA0_DATA_FILE = _data_file(_runs, "kappa0_data", WAVEFORM_DATA_FILE_NAME)
# Effective SNRs: own file if configured, else the main waveform data file
EFFECTIVE_SNR_FILE = (_data_file(_runs, "effective_snr", None)
                      if (_runs.get("effective_snr_file") or _runs.get("effective_snr_file_name"))
                      else WAVEFORM_DATA_FILE)

# Taper cycles used for the SNR comparisons (value of the file's taper_cycles; -1 = no taper)
TAPER_CYCLES = float(_runs.get("taper_cycles", 2))

# Effective SNR datasets per mode set, compared with the waveform SNR of the same mode set:
#   "full"  : effective SNR of all modes          vs snr_full_by_taper
#   "10_55" : effective SNR of l <= 10, |n| <= 55 vs snr_10_55_by_taper
EFFECTIVE_SNR_DATASETS = {
    "full": _runs.get("effective_snr_dataset") or "snr_eff_full",
    "10_55": _runs.get("effective_snr_10_55_dataset") or "snr_eff_10_55",
}
# Waveform SNR dataset (per taper) of each mode set
WAVEFORM_SNR_DATASETS = {"full": "snr_full_by_taper", "10_55": "snr_10_55_by_taper"}
SNR_COMPARISON_COLOR_PARAM = _runs.get("snr_comparison_color_param", "a")

# --- waveform_sweep_over_parameters.py: effective SNR toggle and settings ---
_sweep = CONFIG.get("waveform_sweep", {})
# Output file of a new sweep (kept separate from the paper data files above)
SWEEP_OUTPUT_FILE = _data_file(_sweep, "output", DEFAULT_WAVEFORM_DATA_FILE_NAME)
CALCULATE_EFF_SNR = bool(_sweep.get("calculate_eff_snr", False))
EFF_SNR_AMPLITUDE_FILE = _sweep.get("eff_snr_amplitude_file") or None  # None -> FEW default
EFF_SNR_DISTANCE_GPC = float(_sweep.get("eff_snr_distance_gpc", 1.0))
