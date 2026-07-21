### Basic Sample Generation and Visualisation 

The code below generates samples from a basic sample generation method and then plots them on a grid of subplots. The grid of subplots is flexibly made based on the number of input parameters. Importantly, we show the capacity for the sample generation to be in the bulk of the parameter bounds or on the extremal parameter boundaries. This allows for dynamic parameter sampling strategies. 

Note that the P-fraction and F-fraction arrays define the following: For a given parameter of interest, we want a fraction $P$ of samples to fall within the first $F$ fraction of the defined parameter range. So if $P=0.5$ and $F=0.25$ for a given parameter, we want $50$% of samples to fall in the first $25$% of the parameter range, oriented from the minimum toward the maximum. The values should match the parameters by their index values. 

The functions are available at:
- `produce_samples_from_parameters()` is found at `~/src/SearchCode/sample_generation.py`. 
- `update_sample_p0()` is found at `~/src/SearchCode/p0_manipulation.py`.
- `plot_parameter_grid()` is found at `~/src/AnalysisCode/plotting_functions.py`.

The full parameter sample generation script can be found at ` ~/src/SearchCode/script_sample_generation.py` with configuration file at `~/src/ConfigFiles/configuration_parameter_generation.toml`, which fully inegrates all necessary steps. This example markdown file is purely to illustrate the separate mechanisms and functions at play to generate samples. 


```python
import numpy as np
import matplotlib.pyplot as plt
import few
from few.trajectory.inspiral import EMRIInspiral 
from few.trajectory.ode.flux import KerrEccEqFlux 

# Instantiate the trajectory module to obtain minimum trajectory grid points for extreme parameter combinations. 
# These combinations do not resolve at low inspiral durations, requiring comparison between interpolant and valid grid points. 
traj = EMRIInspiral(func=KerrEccEqFlux) 

# --- 1. SETUP PARAMETERS & BOUNDS ---
# Define parameter labels and total samples. 
labels = ["a", "e0", "dp0", "theta", "log10_m1", "log10_m2"]
dim = len(labels)
total_test_samples = 1000 

# Parameter bounds. 
min_bounds = np.array([0.0,   0.0, 0.1, 1.45, 5, 1])
max_bounds = np.array([0.998, 0.8, 7.0, 1.65, 7, 2])  

# Skew factors.  
f_frac = np.array([0.65, 0.75, 0.15, 0.50, 0.50, 0.50]) 
p_frac = np.array([0.50, 0.50, 0.50, 0.50, 0.50, 0.50])

# Define extremal values if generating boundary points.  
extremal_vals = [0.998, 0.8, 0.1, 0.98*np.pi/2.0, 7, 1]


# --- 2. GENERATE SAMPLES ---
# Generate basae bulk samples
bulk_samples = produce_samples_from_parameters(
    sample_number=total_test_samples,
    sample_dimension=dim,
    P_fraction_array=p_frac,
    F_fraction_array=f_frac,
    minimum_bounds_array=min_bounds,
    maximum_bounds_array=max_bounds,
    extremal_values_array=extremal_vals,
    sample_location="bulk",
    seed_number=42
)

# Generate base boundary samples 
boundary_samples = produce_samples_from_parameters(
    sample_number=total_test_samples,
    sample_dimension=dim,
    P_fraction_array=p_frac,
    F_fraction_array=f_frac,
    minimum_bounds_array=min_bounds,
    maximum_bounds_array=max_bounds,
    extremal_values_array=extremal_vals,
    sample_location="boundary",
    seed_number=42
)


# --- 3. Transform dp0 to p0 values ---
interpo_loc = PROJECT_ROOT / "ResultsData" / "InterpolantResults" / "saved_interpolant.h5" 

# Transform bulk values.
bulk_samples = update_sample_p0(
    bulk_samples,
    sample_labels = labels, 
    p0_base = "interpolant", 
    interpolant_file_location = interpo_loc,
    interpolant_method = "cubic",
    trajectory_module = traj, 
    verbose = True, 
)

# Transform boundary values.
boundary_samples = update_sample_p0(
    boundary_samples,
    sample_labels = labels, 
    p0_base = "interpolant", 
    interpolant_file_location = interpo_loc,
    interpolant_method = "cubic",
    trajectory_module = traj, 
    verbose = True, 
)

# Update labels. 
dp0_label_idx = labels.index("dp0")
labels[dp0_label_idx] = "p0"


# --- 4. PLOT BULK SAMPLES ---
print("Plotting Bulk Samples...")
plot_parameter_grid(
    samples=bulk_samples, 
    parameter_labels=labels, 
    max_cols=3, 
    scatter_kwargs={"color": "darkblue", "alpha": 0.5, "s": 15}
)

# --- 5. PLOT BOUNDARY SAMPLES ---
print("Plotting Boundary Samples...")
plot_parameter_grid(
    samples=boundary_samples, 
    parameter_labels=labels, 
    max_cols=3, 
    scatter_kwargs={"color": "crimson", "alpha": 0.6, "s": 20}
)
```