### === Initial semi-latus rectum p0 of the parameter samples ===
# build_4d_interpolant(): reconstructs the p0 interpolant over (log10 m1, log10 m2, a, e0)
# from the saved interpolant file (src/Interpolant). get_p0_min_bounds(): compares it with the
# minimum p0 allowed by the trajectory module. update_sample_p0(): turns the dp0 column of a
# sample array into p0 = p0_base + dp0.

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

    if trajectory_module is not None: 
        # Trajectory module boundary limit for possible p0. 
        xI0_arr = np.ones(len(a_vals))
        try:
            p0_traj_vals = np.array([
                trajectory_module.bounds_p0(e0_vals[i], xI0_arr[i], a_vals[i])[0]
                for i in range(len(a_vals))
            ])
        except Exception as e:
            p0_traj_vals = np.array([
                trajectory_module.func.bounds_p(e0_vals[i], xI0_arr[i], a_vals[i])[0]
                for i in range(len(a_vals))
            ])
        # Guaranteed to give trajectory by adding small value.  
        output_values = np.maximum(p0_interp_vals, p0_traj_vals + 0.01) 
    else: 
        print(" WARNING: No trajectory module detected for p0 bound extraction. "
            " => Using only interpolant to obtain p0 bound - could be prone to error.")  
        output_values = p0_interp_vals   

    return output_values 



### Function to take a multidimensional array of samples and update the column 
#   to have p0 values - obtained by calculating the p0_0.1_yr val using the other 
#   parameter values in that sample, then adding the presumed dp0 value to this. 
#   => Assume samples shape (number, dimension), with 
#      dimension format *[a, e0, dp0, theta, log10_m1, log10_m2]. 
def update_sample_p0(
    samples,
    sample_labels = None, 
    p0_base = "interpolant", # Options: str("interpolant"), int(number), float(number). 
    interpolant_file_location = None,
    interpolant_method = "cubic",
    trajectory_module = None, 
    verbose = False, 
): 
    ### Properly defining sample labels and checking matching dimensions. 
    sample_labels_default = ["a", "e0", "dp0", "theta", "log10_m1", "log10_m2"]
    if sample_labels is None: 
        sample_labels = list(sample_labels_default)
        print(f"No sample labels provided. Assuming format: {sample_labels_default}") 
    elif sample_labels is not None: 
        for i in sample_labels:
            if i not in sample_labels_default:
                raise ValueError(f"Label name misalignment. " 
                                 +f"Please include label names from: {sample_labels_default}") 
        sample_labels = list(sample_labels) 
        
    sample_number, sample_dimension = samples.shape
    if len(sample_labels) != sample_dimension: 
        raise ValueError(f"Sample dimensions do not match sample labels length. "  
                        +f"\n => Sample dimensions received:    {sample_dimension} "
                        +f"\n => Sample labels length received: {len(sample_labels)}") 

    ### Extract the indices of sample_labels.
    # => Note: requires sample_labels to be a list. 
    sample_label_idx_dict = {label: sample_labels.index(label) for label in sample_labels}


    ### Making sure we recognise the type of the p0 base variable.
    if not isinstance(p0_base, (str, float, int)):
        raise ValueError(f"Base p0 type is NOT a string, float, or integer. Enter valid type.")


    ### Adding constant value to dp0 column. 
    if isinstance(p0_base, (int, float)):
        if verbose == True: 
            print(f"Base p0 method defined as a constant value of {p0_base}. "
                  +f"Adding all generated sample dp0 values to this base.")
        dp0_idx = sample_label_idx_dict["dp0"] 
        samples[:, dp0_idx] += float(p0_base) * np.ones( sample_number )

        if verbose == True: 
            print(f"[+] Samples properly updated to transform dp0 column => p0 values.")


    ### Defining base p0 on a per sample basis using the interpolant. 
    expected_p0_base_strings = {"interpolant"}
    if isinstance(p0_base, str): 
        if p0_base not in expected_p0_base_strings:
            raise ValueError(f"Base p0 method not recognised. "
                             +f"Please enter option from: {expected_p0_base_strings}") 
        if verbose == True: 
            print(f"Base p0 method defined as the {p0_base} value.") 

        try: 
            p0_interpolant_4d, log10_m1_range, log10_m2_range, a_range, e0_range = build_4d_interpolant(
                file_location = interpolant_file_location, 
                interpolation_method = interpolant_method, 
                verbose = verbose, 
                )
            interpolant_ranges_dict = {
                "log10_m1" : log10_m1_range, 
                "log10_m2" : log10_m2_range,
                "a" : a_range, 
                "e0" : e0_range,                 
                }
        except Exception as e:
            raise ValueError(f"An interpolant loading error occurred: {e}") 


        # Make sure the max and min sample values 
        #   for (log10_m1, log10_m2, a, e0) lie within the interpolant axis bounds.  
        for key in sample_label_idx_dict.keys(): 
            if key in {"a", "e0", "log10_m1", "log10_m2"}:
                idx_temp = sample_label_idx_dict[key] 
                values_temp = samples[:,idx_temp] 
                min_temp, max_temp = np.min(values_temp), np.max(values_temp)
                interp_range_temp = interpolant_ranges_dict[key]
                interp_min, interp_max = np.min(interp_range_temp), np.max(interp_range_temp)

                if min_temp < interp_min or max_temp > interp_max:
                    raise ValueError(
                        f"Sample values for '{key}' out of bounds!\n"
                        f" -> Samples range: [{min_temp:.4f}, {max_temp:.4f}]\n"
                        f" -> Interpolant bounds: [{interp_min:.4f}, {interp_max:.4f}]"
                    )


        # Loop through each sample row, extract (log10_m1, log_m2, a, e0) and find interpolant value. 
        base_p0_values = get_p0_min_bounds(
            p0_interpolant_4d, 
            samples[:, sample_label_idx_dict["log10_m1"] ], 
            samples[:, sample_label_idx_dict["log10_m2"] ], 
            samples[:, sample_label_idx_dict["a"] ], 
            samples[:, sample_label_idx_dict["e0"] ], 
            trajectory_module,
        ) 

        # Add this array to the dp0 column. 
        samples[:, sample_label_idx_dict["dp0"]] += base_p0_values
        
        if verbose == True: 
            print(f"[+] Samples properly updated to transform dp0 column => p0 values.")

    return samples  

