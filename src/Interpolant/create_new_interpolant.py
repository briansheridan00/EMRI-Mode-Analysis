### === p0 interpolant: serial pipeline ===
# Original serial version of the interpolant pipeline (all three stages in one script):
# builds the 4D grid of initial semi-latus rectum p0 over (log10 m1, log10 m2, a, e0) giving an
# inspiral of fixed duration T, checks it against random test points, and plots contours.
# The parallel scripts (create_new_interpolant_mp.py, verify_interpolant_mp.py,
# plot_interpolant_checks.py) do the same stages separately.
#
# Configuration: src/ConfigFiles/configuration_interpolant.toml
# Output: src/OutputResults/InterpolantResults/<save_file_name>.h5 (+ log and contour plot)
#
# Usage:
#   python src/Interpolant/create_new_interpolant.py

from datetime import datetime
from pathlib import Path 
import tomllib  
import os
import sys 
sys.dont_write_bytecode = True # Does not generate __pycache__ file 
import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator, griddata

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

# ==================== DYNAMIC PATH SYSTEM ====================
# Resolve directory hierarchy relative to this file:
# Path(__file__) is '.../ParameterSearchDirectory/src/Interpolant/create_new_interpolant.py'
# parents[0] = src/Interpolant
# parents[1] = src
# parents[2] = ~ (PROJECT ROOT) 
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Add PROJECT_ROOT to sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Define source directories
CONFIG_DIR = PROJECT_ROOT / "src" / "ConfigFiles"
config_path = CONFIG_DIR / "configuration_interpolant.toml"

# Define output directories and ensure they exist
RESULTS_DIR = PROJECT_ROOT / "src" / "OutputResults" / "InterpolantResults"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================= 

# Load configuration safely
with open(config_path, "rb") as file:
    config = tomllib.load(file)

# Extract configuration contents
save_file_name = config["save_file_name"]

# Define log file output 
log_file_path = RESULTS_DIR / f"generation_output_log_{save_file_name}.txt"
# Redirect all print outputs to file in the src/OutputResults directory
sys.stdout = DualLogger(log_file_path)


# Import Few and print information
import few
print(rf"Few version: {few.__version__}")
print(rf"Few module location: {few.__file__}") 

# Dynamically append project root to sys.path 
if str(PROJECT_ROOT.parent) not in sys.path:
    sys.path.append(str(PROJECT_ROOT.parent))
    
from few.trajectory.inspiral import EMRIInspiral
from few.trajectory.ode.flux import KerrEccEqFlux
from few.utils.utility import get_p_at_t

# =============================================================

# Extract m1 configuration parameter properties 
m1_bounds = tuple(config["m1_bounds"]) 
m1_number_points = config["m1_number_points"]
m1_range_skew_exponent = config["m1_range_skew_exponent"]

# Extract m2 configuration parameter properties 
m2_bounds = tuple(config["m2_bounds"]) 
m2_number_points = config["m2_number_points"]
m2_range_skew_exponent = config["m2_range_skew_exponent"] 

# Extract spin configuration parameter properties 
a_bounds = tuple(config["a_bounds"]) 
a_number_points = config["a_number_points"]
a_range_skew_exponent = config["a_range_skew_exponent"]

# Extract e0 configuration parameter properties 
e0_bounds = tuple(config["e0_bounds"]) 
e0_number_points = config["e0_number_points"]
e0_range_skew_exponent = config["e0_range_skew_exponent"] 

# Extract additional settings
fixed_xI0 = config["fixed_xI0"] 
global_target_T_value = config["global_target_T_value"] 

testing_points_number = config.get("number_of_testing_points", 15)
interpolant_method = config["interpolant_method"] 

# Build output destinations within src/OutputResults/InterpolantResults
save_file_path = RESULTS_DIR / f"{save_file_name}.h5"
save_image_path = RESULTS_DIR / f"interpolated_values_plot_{save_file_name}.png"
contour_grids_shape = config["contour_grids_shape"]


# ============================================================= 

# Create skewed ranges in log10() space for masses.  
try:
    log10_m1_range = m1_bounds[0] + (
        m1_bounds[1] - m1_bounds[0]) * ( np.linspace(0,1,m1_number_points)**(m1_range_skew_exponent) )

    log10_m2_range = m2_bounds[0] + (
        m2_bounds[1] - m2_bounds[0]) * ( np.linspace(0,1,m2_number_points)**(m2_range_skew_exponent) )

except Exception as err:
    sys.exit(f"The mass format is not recognised with error: {err}.") 


# Create skewed ranges for spin and initial eccentricity. 
try: 
    a_range = a_bounds[0] + (
        (a_bounds[1] - a_bounds[0])
        * (np.linspace(0, 1, a_number_points) ** a_range_skew_exponent)
    )
    e0_range = e0_bounds[0] + (
        (e0_bounds[1] - e0_bounds[0])
        * (np.linspace(0, 1, e0_number_points) ** e0_range_skew_exponent)
    )
except Exception as err:
    sys.exit(f"The spin or eccentricity format is not recognised with error: {err}.") 


# Create interpolant 
total_length = len(log10_m1_range) * len(log10_m2_range) * len(a_range) * len(e0_range)
print(rf"Total number of 4D grid points across all configurations: {total_length}")

traj = EMRIInspiral(func=KerrEccEqFlux)    

# Prepare a single 4D numpy array to store values locally before saving
# Shape ordering: (log10_m1, log10_m2, a, e0)
p0_grid_4d = np.full((len(log10_m1_range), len(log10_m2_range), len(a_range), len(e0_range)), np.nan)

print("\n--- Starting 4D Data Grid Generation Loop ---")

for idx1, log10_m1_val in enumerate(log10_m1_range):
    for idx2, log10_m2_val in enumerate(log10_m2_range):
        m1_val = 10 ** (log10_m1_val) 
        m2_val = 10 ** (log10_m2_val)  
        print(f"Processing Slice: m1={m1_val:.2e} ({idx1+1}/{len(log10_m1_range)}) | m2={m2_val:.2f} ({idx2+1}/{len(log10_m2_range)})")
        results_arr = np.full((len(a_range), len(e0_range)), np.nan)
        
        for i, a in enumerate(a_range):
            for j, e0 in enumerate(e0_range):
                try:
                    traj_args = [m1_val, m2_val, a, e0, fixed_xI0] 
                    p0_val = get_p_at_t(
                        traj,
                        global_target_T_value,
                        traj_args,
                        traj_kwargs={},
                        xtol=1e-15,
                        rtol=1e-15,
                        bounds=None,
                    ) 
                    results_arr[i, j] = p0_val
                except Exception: 
                    continue

        # Patch missing NaN elements at the 2D slice level before storing in the 4D array
        failed_runs = np.argwhere(np.isnan(results_arr))
        if len(failed_runs) > 0:
            print(f" -> Patching {len(failed_runs)} NaN slots via nearest-neighbor method...") 
            A_idx, E0_idx = np.meshgrid(np.arange(len(a_range)), np.arange(len(e0_range)), indexing='ij')
            is_valid = ~np.isnan(results_arr)
            valid_coords = np.column_stack((A_idx[is_valid], E0_idx[is_valid])) 
            failed_coords = np.column_stack((A_idx[~is_valid], E0_idx[~is_valid])) 
            valid_values = results_arr[is_valid]
            
            filled_values = griddata(points=valid_coords, values=valid_values, xi=failed_coords, method='nearest')
            results_arr[~is_valid] = filled_values

        p0_grid_4d[idx1, idx2, :, :] = results_arr



# Reconstruct a single unified 4D interpolator over Log/Linear mixed space 
unified_interpolator = RegularGridInterpolator(
    (log10_m1_range, log10_m2_range, a_range, e0_range), 
    p0_grid_4d, 
    method=interpolant_method, 
    bounds_error=False, 
    fill_value=None
)

# Write out the complete 4D structure cleanly into HDF5
with h5py.File(save_file_path, "w") as hf:
    hf.attrs["description"] = "Unified 4D EMRI p0 interpolant data grid."
    hf.attrs["timestamp"] = datetime.now().isoformat()
    hf.attrs["global_target_T_value"] = global_target_T_value
    hf.attrs["a_bounds"] = [a_range.min(), a_range.max()]
    hf.attrs["e0_bounds"] = [e0_range.min(), e0_range.max()]
    
    hf.create_dataset("log10_m1_range", data=log10_m1_range)
    hf.create_dataset("log10_m2_range", data=log10_m2_range)
    hf.create_dataset("a_range", data=a_range)
    hf.create_dataset("e0_range", data=e0_range)
    
    hf.create_dataset("m1_array", data=10**(log10_m1_range) )
    hf.create_dataset("m2_array", data=10**(log10_m2_range) ) 
    
    hf.create_dataset("p0_grid_4d", data=p0_grid_4d)

print(f"\n[+] Unified 4D dataset written hierarchically to {save_file_path}")



# --- Testing Target Random Interpolant Points in Unified 4D Space ---
if testing_points_number > 0:
    print(f"\n--- Evaluating Accuracy over {testing_points_number} Randomized Cross-Validation Samples ---") 
    
    # Table Header (expanded to fit the trajectory times)
    header_fmt = "{:<6} | {:<9} | {:<9} | {:<16} | {:<10} | {:<10} | {:<9} | {:<9} | {:<9} | {:<9} | {:<9}"
    row_fmt    = "{:<6} | {:.2e} |  {:.2f} |  ({:.2f}, {:.2f}) | {:<10.5f} | {:<10.5f} | {:.2e} | {:.2e} | {:<9.4f} | {:<9.4f} | {:.1e}"
    
    print(header_fmt.format(
        "Sample", "m1 (True)", "m2 (True)", "Coords (a, e0)", "True p0", "Interp p0", "Abs Err", "Rel Err", "True T(yr)", "Interp T", "dT (yr)"
    ))
    print("-" * 145)
    
    np.random.seed(101)
    abs_errors = []
    rel_errors = []
    time_errors_yr = []
    
    for idx in range(testing_points_number):
        # Generate fully continuous parameters in our domain space
        rand_m1 = 10 ** np.random.uniform(log10_m1_range.min(), log10_m1_range.max())
        rand_m2 = 10 ** np.random.uniform(log10_m2_range.min(), log10_m2_range.max())
        rand_a = np.random.uniform(a_range.min(), a_range.max()) 
        rand_e0 = np.random.uniform(e0_range.min(), e0_range.max())

        try:
            # Generate the ground truth p0 profile parameters
            traj_args = [rand_m1, rand_m2, rand_a, rand_e0, fixed_xI0]
            p0_true = get_p_at_t(
                traj, global_target_T_value, traj_args, traj_kwargs={}, xtol=1e-15, rtol=1e-15, bounds=None
            )
            
            # Query the unified 4D interpolator using log coordinates
            eval_coord = [np.log10(rand_m1), np.log10(rand_m2), rand_a, rand_e0]
            p0_interp = unified_interpolator(eval_coord)[0]
            
            abs_err = np.abs(p0_true - p0_interp)
            rel_err = abs_err / np.abs(p0_true)
            
            abs_errors.append(abs_err)
            rel_errors.append(rel_err)
            
            # Calculate actual Inspiral Duration in Years from both True and Interp p0 values
            traj_pars_true = [rand_m1, rand_m2, rand_a, p0_true, rand_e0, fixed_xI0]
            traj_pars_interp = [rand_m1, rand_m2, rand_a, p0_interp, rand_e0, fixed_xI0]
            
            res_true = traj(*traj_pars_true, T=global_target_T_value)
            res_interp = traj(*traj_pars_interp, T=global_target_T_value)
            
            t_true_yr = res_true[0][-1] / (60.0 * 60.0 * 24.0 * 365.25)
            t_interp_yr = res_interp[0][-1] / (60.0 * 60.0 * 24.0 * 365.25)
            
            dt_yr = np.abs(t_true_yr - t_interp_yr)
            time_errors_yr.append(dt_yr)
            
            print(row_fmt.format(
                idx+1, rand_m1, rand_m2, rand_a, rand_e0, p0_true, p0_interp, abs_err, rel_err, t_true_yr, t_interp_yr, dt_yr
            ))
            
        except Exception as e:
            print(f"{idx+1:<6} | Evaluation failed at discrete selection loop index: {e}")

    if abs_errors:
        print("-" * 145)
        print(f"Mean Absolute Error : {np.mean(abs_errors):.2e}  |  Mean Relative Error : {np.mean(rel_errors):.2e}")
        print(f"Max Absolute Error  : {np.max(abs_errors):.2e}  |  Max Relative Error  : {np.max(rel_errors):.2e}")
        if time_errors_yr:
            print(f"Mean Time Diff (yr) : {np.mean(time_errors_yr):.2e}  |  Max Time Diff (yr)  : {np.max(time_errors_yr):.2e}")




# --- Generate Subplot Matrix of Contours (Rows = m1, Cols = m2) --- 
print("\n--- Constructing Plot Subplot Grid Matrix ---")

# Extract subplot dimensions from config
nrows, ncols = contour_grids_shape

# Choose a clean linspace of log10 mass evaluation points based on data bounds
plot_log10_m1_vals = np.linspace(log10_m1_range.min(), log10_m1_range.max(), nrows)
plot_log10_m2_vals = np.linspace(log10_m2_range.min(), log10_m2_range.max(), ncols)

# Set up dense grid for the physical coordinates (a, e0)
a_dense = np.linspace(a_range.min(), a_range.max(), 100)
e0_dense = np.linspace(e0_range.min(), e0_range.max(), 100)
A, E = np.meshgrid(a_dense, e0_dense, indexing="ij") 

fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False, sharex=True, sharey=True)

for idx1 in range(nrows):
    for idx2 in range(ncols):
        ax = axes[idx1, idx2]

        fixed_log10_m1 = plot_log10_m1_vals[idx1]
        fixed_log10_m2 = plot_log10_m2_vals[idx2]
        
        pts_grid_4d = np.column_stack((
            np.full(A.size, fixed_log10_m1),
            np.full(A.size, fixed_log10_m2),
            A.ravel(),
            E.ravel()
        ))

        P = unified_interpolator(pts_grid_4d).reshape(A.shape)
        
        contour = ax.contourf(A, E, P, levels=20, cmap="viridis")
        fig.colorbar(contour, ax=ax, label="$p_0$")
        
        if idx1 == 0:
            ax.set_title(f"$m_2 = {10**fixed_log10_m2:.2f}$", fontsize=11, fontweight='bold')
        
        if idx2 == 0:
            ax.set_ylabel(f"$m_1 = {10**fixed_log10_m1:.1e}$\n\n$e_{0}$", fontsize=11, fontweight='bold')
        else:
            ax.set_ylabel("$e_{0}$")
            
        # Set x-axis labels on the bottom row
        if idx1 == nrows - 1:
            ax.set_xlabel("$a$")

plt.suptitle(f"EMRI 4D Interpolation Maps ($T = {global_target_T_value}$ yr)", fontsize=14, y=0.99, fontweight='bold')
plt.tight_layout()
plt.savefig(save_image_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"[+] Multi-panel contour visualization layout saved to {save_image_path}")
print(f"[+] All standard prints archived smoothly inside log path: {log_file_path}")

