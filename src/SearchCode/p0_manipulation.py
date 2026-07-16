### === Functions to perform parameter search ===   

from pathlib import Path
import tomllib  
import os
import sys 
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Add PROJECT_ROOT to sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT)) 

# Import Few and print versions and locations. 
import few
print(rf"Few version: {few.__version__}")
print(rf"Few module location: {few.__file__}") 
    
from src.imports_file import * 




# Function to open up interpolant file and rebuild information. 
def build_4d_interpolant(
    file_location = None, 
    interpolation_method = "cubic", # Options: "cubic", "linear", "nearest"
    verbose = False,
):
    """
    Loads the 4D grid from the HDF5 file and builds a unified continuous 4D interpolator.
    
    Inputs:
        file_location: Path to the 4D HDF5 file
        interpolation_method: "cubic", "linear", or "nearest"
        
    Outputs:
        p0_interpolant_4d: RegularGridInterpolator over (log10_m1, log10_m2, a, e0)
        log10_m1_range: Coordinate array for log10(m1)
        log10_m2_range: Coordinate array for log10(m2)
        a_range: Coordinate array for spin
        e0_range: Coordinate array for initial eccentricity
    """
    if file_location is None: 
        raise ValueError("File location not valid - please enter a valid file location.")
        
    try: 
        with h5py.File(file_location, "r") as hf:
            # Extract 4D scale space coordinate axes
            log10_m1_range = hf["log10_m1_range"][:]
            log10_m2_range = hf["log10_m2_range"][:]
            a_range = hf["a_range"][:]
            e0_range = hf["e0_range"][:]
            
            p0_grid_4d = hf["p0_grid_4d"][:]

        # Validation checks for cubic interpolation bounds
        if interpolation_method == "cubic":
            axes = {
                "log10_m1": log10_m1_range, 
                "log10_m2": log10_m2_range, 
                "a": a_range, 
                "e0": e0_range
            }
            for name, axis in axes.items():
                if len(axis) < 4:
                    raise ValueError(
                        f"Cubic interpolation requires at least 4 points per axis. "
                        f"Axis '{name}' only has {len(axis)} points."
                    )

        # Build the unified 4D interpolator
        p0_interpolant_4d = RegularGridInterpolator(
            points=(log10_m1_range, log10_m2_range, a_range, e0_range),
            values=p0_grid_4d,
            method=interpolation_method, 
            bounds_error=False,
            fill_value=None,
        )

        if verbose: 
            print("[+] Unified 4D Interpolator successfully reconstructed.")
            print(f" -> m1 range (log10): {log10_m1_range.min():.2f} to {log10_m1_range.max():.2f}")
            print(f" -> m2 range (log10): {log10_m2_range.min():.2f} to {log10_m2_range.max():.2f}")
            print(f" -> Spin (a) range: {a_range.min():.3f} to {a_range.max():.3f}")
            print(f" -> Eccentricity (e0) range: {e0_range.min():.3f} to {e0_range.max():.3f}")
            
        return p0_interpolant_4d, log10_m1_range, log10_m2_range, a_range, e0_range 

    except FileNotFoundError:
        print(f"Error: The file at '{file_location}' was not found.")
    except KeyError as e:
        print(f"Error: Missing expected unified 4D dataset in HDF5 file: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")        

    return None


### Function to compare target p0 value between interpolant and trajectory module. 
def get_p0_min_bounds(
    interpolant, 
    log10_m1_vals, 
    log10_m2_vals, 
    a_vals, 
    e0_vals, 
    trajectory_module
): 
    # Handle scalar inputs safely for vectorization
    log10_m1_vals = np.atleast_1d(log10_m1_vals)
    log10_m2_vals = np.atleast_1d(log10_m2_vals)
    a_vals = np.atleast_1d(a_vals)
    e0_vals = np.atleast_1d(e0_vals)
    
    # 4D Interpolator evaluation (in log10 mass space) 
    coords = np.column_stack((log10_m1_vals, log10_m2_vals, a_vals, e0_vals)) 
    p0_interp_vals = interpolant(coords)
    
    # Trajectory module boundary limit for possible p0. 
    xI0_arr = np.ones(len(a_vals))
    p0_traj_vals = np.array([
        trajectory_module.bounds_p0(e0_vals[i], xI0_arr[i], a_vals[i])[0]
        for i in range(len(a_vals))
    ])
    return np.maximum(p0_interp_vals, p0_traj_vals + 0.01) # Guaranteed to give trajectory. 
