### === Script to generate the parameter samples ===
# Generates the parameter samples for each file section ("exploratory", "validation") with
# the functions in sample_generation.py, converts dp0 to p0 with the p0 interpolant
# (p0_manipulation.py) and saves them, with scatter plots of their distributions.
#
# Configuration: src/ConfigFiles/configuration_parameter_generation.toml
# Output: src/OutputResults/SearchResults/<samples file>.h5 (+ log and plots)
#
# Usage:
#   python src/SearchCode/script_sample_generation.py

from pathlib import Path
import tomllib  
import time 
import os
import sys 
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')  # Prevents non-interactive display warnings
import matplotlib.pyplot as plt


# --- Dual Output Logger for Printing to both Console and File ---
class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# ==================== PATH SYSTEM ====================
PROJECT_ROOT = Path(__file__).resolve().parents[2] 
print(f"Project root is: {PROJECT_ROOT}")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

CONFIG_DIR = PROJECT_ROOT / "src" / "ConfigFiles"
config_path = CONFIG_DIR / "configuration_parameter_generation.toml"

RESULTS_DIR = PROJECT_ROOT / "src" / "OutputResults" / "SearchResults"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load configuration safely
with open(config_path, "rb") as file:
    config = tomllib.load(file)

# Extract configuration contents
save_file_name = config["save_file_name"]

log_file_path = RESULTS_DIR / f"parameter_sample_generation_output_log_{save_file_name}.txt"
sys.stdout = DualLogger(log_file_path)

# Import Few and print information
import few
print(rf"Few version: {few.__version__}")
print(rf"Few module location: {few.__file__}") 

if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.append(str(PROJECT_ROOT.parent))

sys.path.append(Path(str(PROJECT_ROOT), "src"))
    
from few.trajectory.inspiral import EMRIInspiral
from few.trajectory.ode.flux import KerrEccEqFlux
from src.AnalysisCode.plotting_functions import plot_parameter_grid
from src.SearchCode.sample_generation import produce_samples_from_parameters
from src.SearchCode.p0_manipulation import update_sample_p0

# Extract configuration contents 
save_file_path = RESULTS_DIR / f"{save_file_name}.h5"
save_image_name = config["save_image_name"]

include_date_time = config["include_date_time"]
author_list = config["author_list"] 

file_sections = config["file_sections"] 
print(f"Sample sections to save in file are: {file_sections}")

parameter_labels = config["parameter_labels"] 
default_labels = ["a", "e0", "dp0", "theta", "log10_m1", "log10_m2"]
if len(parameter_labels) == 0: 
    print(f"No parameter labels defined. Defaulting to: {default_labels}")
    parameter_labels = default_labels.copy()
elif len(parameter_labels) != 0:
    for i in parameter_labels:
        if i not in default_labels:
            raise ValueError(f"Parameter label detected which is not in allowed list. Please use only: {default_labels}")
    print(f"Parameter labels are: {parameter_labels}")

total_samples = config["total_samples"] 
print(f"Total samples to generate are: {total_samples}")
section_sample_number_ratios = config["section_sample_number_ratios"] 
if not np.isclose(np.sum( np.array(section_sample_number_ratios)  ), 1.0):
    raise ValueError(
        f"File section sample number ratios sum to {np.sum(np.array(section_sample_number_ratios))}, not 1.0. "
        "Please ensure this criteria is fulfilled."
    )

section_sample_numbers = np.array(section_sample_number_ratios) * float(total_samples)

min_bounds = np.array(config["min_bounds"])
max_bounds = np.array(config["max_bounds"])

f_frac = np.array(config["f_frac"])
p_frac = np.array(config["p_frac"])
# Set skewing fractions to be uniform. 
p_frac_uniform = 0.5 * np.ones(len(p_frac))
f_frac_uniform = 0.5 * np.ones(len(f_frac))

exploratory_sample_locations = config["exploratory_sample_locations"]
exploratory_location_split_ratios = config["exploratory_location_split_ratios"]

if len(exploratory_sample_locations) != len(exploratory_location_split_ratios):
    raise ValueError(f"Exploratory sample locations must equal sample number ratio split.")

extremal_vals = np.array(config["extremal_vals"])

interpolation_file_name = config["interpolation_file_name"]
interpo_loc = PROJECT_ROOT / "src" / "OutputResults" / "InterpolantResults" / f"{interpolation_file_name}.h5" 
interpo_method = config["interpo_method"]

seed_number = config["seed_number"] 
if seed_number is not None:
    print(f"Seed number used is: {seed_number}")

shuffle_samples = config["shuffle_samples"]

find_p0_base = config["find_p0_base"] 
p0_base_value = config["p0_base_value"] 

verbose_bool = config["verbose_bool"] 


# ========================================================
### Parameter sample generation 
print(f"\n--- Generating samples ---") 

# Instantiate trajectory module to compare interpolant to valid trajectory bounds. 
print(f"Loading trajectory module ...") 
traj = EMRIInspiral(func=KerrEccEqFlux) 

dim = len(parameter_labels)
full_samples = dict() 
active_labels = parameter_labels.copy()

# RNG for shuffling (reproducible via seed_number)
rng = np.random.default_rng(seed_number)

for i, file_sec_temp in enumerate(file_sections):
    print(f"\n=> Generating samples in '{file_sec_temp}' section ...") 
    section_sample_num_temp = section_sample_numbers[i] 

    if file_sec_temp == "exploratory":
        exploratory_chunks = []
        
        # Generate all location chunks (bulk, boundary, etc.) without shuffling yet
        for j, sample_loc_temp in enumerate(exploratory_sample_locations):
            print(f"    -> Generating {sample_loc_temp} within the {file_sec_temp} section ") 
            direct_sample_num_temp = int(section_sample_num_temp * exploratory_location_split_ratios[j])

            samples_temp = produce_samples_from_parameters(
                sample_number=direct_sample_num_temp,
                sample_dimension=dim,
                P_fraction_array=p_frac,
                F_fraction_array=f_frac,
                minimum_bounds_array=min_bounds,
                maximum_bounds_array=max_bounds,
                extremal_values_array=extremal_vals,
                sample_location=sample_loc_temp,
                seed_number=seed_number
            )

            if find_p0_base:
                samples_temp = update_sample_p0(
                    samples_temp,
                    sample_labels=parameter_labels, 
                    p0_base=p0_base_value, 
                    interpolant_file_location=interpo_loc,
                    interpolant_method=interpo_method,
                    trajectory_module=traj, 
                    verbose=verbose_bool, 
                )
                if "dp0" in active_labels:
                    dp0_idx = active_labels.index("dp0")
                    active_labels[dp0_idx] = "p0"

            exploratory_chunks.append(samples_temp)

        # Concatenate bulk and boundary samples together
        merged_exploratory_samples = np.concatenate(exploratory_chunks, axis=0)

        # Shuffle across the locations (mixing bulk & boundary together)
        if shuffle_samples:
            rng.shuffle(merged_exploratory_samples)

        # Store in dictionary
        full_samples[file_sec_temp] = merged_exploratory_samples

    elif file_sec_temp == "validation":
        direct_sample_num_temp = int(section_sample_num_temp)

        samples_temp = produce_samples_from_parameters(
            sample_number=direct_sample_num_temp,
            sample_dimension=dim,
            P_fraction_array=p_frac_uniform,
            F_fraction_array=f_frac_uniform,
            minimum_bounds_array=min_bounds,
            maximum_bounds_array=max_bounds,
            extremal_values_array=extremal_vals,
            sample_location="bulk",
            seed_number=seed_number
        )

        if find_p0_base:
            samples_temp = update_sample_p0(
                samples_temp,
                sample_labels=parameter_labels, 
                p0_base=p0_base_value, 
                interpolant_file_location=interpo_loc,
                interpolant_method=interpo_method,
                trajectory_module=traj, 
                verbose=verbose_bool, 
            ) 
            if "dp0" in active_labels:
                dp0_idx = active_labels.index("dp0")
                active_labels[dp0_idx] = "p0"

        if shuffle_samples:
            rng.shuffle(samples_temp)

        full_samples[file_sec_temp] = samples_temp

    else: 
        direct_sample_num_temp = int(section_sample_num_temp)

        samples_temp = produce_samples_from_parameters(
            sample_number=direct_sample_num_temp,
            sample_dimension=dim,
            P_fraction_array=p_frac,
            F_fraction_array=f_frac,
            minimum_bounds_array=min_bounds,
            maximum_bounds_array=max_bounds,
            extremal_values_array=extremal_vals,
            sample_location="bulk",
            seed_number=seed_number
        )

        if find_p0_base:
            samples_temp = update_sample_p0(
                samples_temp,
                sample_labels=parameter_labels, 
                p0_base=p0_base_value, 
                interpolant_file_location=interpo_loc,
                interpolant_method=interpo_method,
                trajectory_module=traj, 
                verbose=verbose_bool, 
            ) 
            if "dp0" in active_labels:
                dp0_idx = active_labels.index("dp0")
                active_labels[dp0_idx] = "p0"

        if shuffle_samples:
            rng.shuffle(samples_temp)

        full_samples[file_sec_temp] = samples_temp


# Create HDF5 File, populate Metadata, and write Datasets
print(f"\n=> Writing generated samples to HDF5 file: {save_file_path}")

with h5py.File(save_file_path, "w") as h5f:
    h5f.attrs["parameter_labels"] = active_labels
    h5f.attrs["min_bounds"] = min_bounds
    h5f.attrs["max_bounds"] = max_bounds
    h5f.attrs["total_samples"] = total_samples
    h5f.attrs["seed_number"] = seed_number
    h5f.attrs["shuffle_samples"] = shuffle_samples
    
    if include_date_time:
        h5f.attrs["creation_time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    if author_list:
        h5f.attrs["authors"] = author_list

    # --- Section Datasets ---
    for sec_name, samples_array in full_samples.items():
        dataset = h5f.create_dataset(
            sec_name, 
            data=samples_array, 
            compression="gzip"
        )
        print(f"   Created dataset '{sec_name}' with shape {samples_array.shape}")

print("\n=> Sample generation and saving complete!")


# ========================================================
# ### Plot Generation per File Section

# Ensure clean base name for image files
clean_image_basename = save_image_name[:-4] if save_image_name.endswith(".png") else save_image_name

print("\n=> Generating parameter grid plots for each section...")

for sec_name, sec_samples in full_samples.items():
    sec_image_path = RESULTS_DIR / f"{clean_image_basename}_{sec_name}_{save_file_name}.png"
    
    # Unpack both returned handles (fig and axes)
    fig, axes = plot_parameter_grid(
        samples=sec_samples, 
        parameter_labels=active_labels, 
        max_cols=3, 
        scatter_kwargs={"color": "darkblue", "alpha": 0.5, "s": 15}
    )
    
    # Save directly using the figure object and free memory
    fig.savefig(sec_image_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"   Saved plot for '{sec_name}' section to: {sec_image_path}")

print("\n=> All section plots successfully generated!")

