### === ParameterSweepAnalysis configuration ===
# Loads config.toml (in this folder) once and exposes the data-file locations and settings
# used by the scripts in ParameterSweepAnalysis. Edit config.toml, not this file.

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import config_path, config_paths, load_config

# --- Default data locations (Data/ folder in the project root) ---
# Used when the matching config.toml entry is empty or missing.
DATA_DIR = "Data"
DEFAULT_EXTENDED_SWEEP_FILES = [
    f"{DATA_DIR}/extended-mode-set-sweep/extended_mode_sweep_region{i}.h5" for i in range(1, 6)
]
DEFAULT_NEW_MODE_SET_SWEEP_FILES = [
    f"{DATA_DIR}/new-mode-set-sweep/paper_results_region{i}.h5" for i in range(1, 6)
]
DEFAULT_FAILED_MASK_FILE = f"{DATA_DIR}/p0_solver/failed_mask_results.npy"
DEFAULT_NEW_MODE_SET_MASK_FILE = f"{DATA_DIR}/new_mode_set_results/global_merged_union_mask.npy"
DEFAULT_NEW_MODE_SET_MODES_FILE = f"{DATA_DIR}/new_mode_set_results/full_modes_list.npy"
DEFAULT_OUTPUT_ROOT = f"{DATA_DIR}/new_mode_set_results"
DEFAULT_FIGURES_ROOT = f"{DATA_DIR}/Figures/ParameterSweepAnalysis"

CONFIG_FILE = Path(__file__).with_name("config.toml")
CONFIG = load_config(CONFIG_FILE)

# --- Output roots (each script uses its own sub-folder of each) ---
OUTPUT_ROOT = config_path(CONFIG["output"].get("root_dir"), default=DEFAULT_OUTPUT_ROOT)            # caches / text results
FIGURES_ROOT = config_path(CONFIG["output"].get("figures_dir"), default=DEFAULT_FIGURES_ROOT)  # figures
# Existing files are only replaced if this is True (config.toml [output] overwrite)
OVERWRITE = bool(CONFIG["output"].get("overwrite", False))

# --- 1. Extended mode set results (input of creating_containment_mask.py) ---
EXTENDED_SWEEP_FILES = config_paths(CONFIG["extended_mode_set"].get("sweep_files"),
                                    default=DEFAULT_EXTENDED_SWEEP_FILES)
EXTENDED_SECTION = CONFIG["extended_mode_set"].get("section_name", "exploratory")

# --- 2. New mode set (containment modes) ---
_new = CONFIG["new_mode_set"]
NEW_MODE_SET_MASK_FILE = config_path(_new.get("mask_file"), default=DEFAULT_NEW_MODE_SET_MASK_FILE)
NEW_MODE_SET_MODES_FILE = config_path(_new.get("modes_file"), default=DEFAULT_NEW_MODE_SET_MODES_FILE)
NEW_MODE_SET_OVERWRITE = bool(_new.get("overwrite", False))
TARGET_TH_FLAT = float(_new.get("target_threshold_flat", 1e-5))
TARGET_DIST_LISA_SNR = float(_new.get("target_distance_lisa_snr_gpc", 0.25))
N_BUFFER = int(_new.get("n_buffer", 2))

# --- 3. New mode set results (input of the analysis / plotting scripts) ---
_res = CONFIG["new_mode_set_results"]
SWEEP_FILES = config_paths(_res.get("sweep_files"), default=DEFAULT_NEW_MODE_SET_SWEEP_FILES)
EXPLORATORY_SECTION = _res.get("exploratory_section", "exploratory")
VALIDATION_SECTION = _res.get("validation_section", "validation")

# --- 4. p0 solver failure region ---
_p0 = CONFIG["p0_solver"]
FAILED_MASK_FILE = config_path(_p0.get("failed_mask_file"), default=DEFAULT_FAILED_MASK_FILE)
FAILED_GRID_A = np.linspace(_p0["a_min"], _p0["a_max"], int(_p0["n_a"]))
FAILED_GRID_E0 = np.linspace(_p0["e0_min"], _p0["e0_max"], int(_p0["n_e0"]))
P0_SOLVER_M1 = float(_p0["m1"])
P0_SOLVER_M2 = float(_p0["m2"])
P0_SOLVER_XI0 = float(_p0["xI0"])
P0_SOLVER_T_TARGET = float(_p0["T_target"])
