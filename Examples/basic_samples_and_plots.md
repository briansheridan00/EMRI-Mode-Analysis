### Basic Sample Generation and Visualisation 

The code below generates samples form a basic sample generation method and then plots them on a grid of subplots. The grid of subplots is flexibly made based on the number of input parameters. Importantly, we show the capacity for the sample generation to be in the bulk of the parameter bounds or on the extremal parameter boundaries. This allows for dynamic parameter sampling strategies. 

Note that the P-fraction and F-fraction arrays define the following: For a given parameter of interest, we want a fraction $P$ of samples to fall within the first $F$ fraction of the defined parameter range. So if $P=0.5$ and $F=0.25$ for a given parameter, we want $50$% of samples to fall in the first $25$% of the parameter range, oriented from the minimum toward the maximum. The values should match the parameters by their index values. 

The functions are available at:
- `produce_samples_from_parameters()` is found at `~/src/SearchCode/sample_generation.py`. 
- `plot_parameter_grid()` is found at `~/src/AnalysisCode/plotting_functions.py`.


```python
import numpy as np

# --- 1. SETUP PARAMETERS & BOUNDS ---
# Assume a 3-d  space: [a (spin), e0 (eccentricity), log10_m1 (mass)]
dim = 3
labels = ["a (spin)", "e0 (eccentricity)", "log10_m1 (mass)"]

min_bounds = np.array([0.0, 0.1, 5])
max_bounds = np.array([0.998, 0.8, 7]) 

# Skew factors 
f_frac = np.array([0.65, 0.75, 0.55])
p_frac = np.array([0.5, 0.5, 0.5])

# --- 2. GENERATE SAMPLES ---
# Generate Bulk samples
bulk_samples = produce_samples_from_parameters(
    sample_number=500,
    sample_dimension=dim,
    P_fraction_array=p_frac,
    F_fraction_array=f_frac,
    minimum_bounds_array=min_bounds,
    maximum_bounds_array=max_bounds,
    sample_location="bulk",
    seed_number=42
)

# Generate Boundary samples (using maximums as the extremal anchors)
boundary_samples = produce_samples_from_parameters(
    sample_number=500,
    sample_dimension=dim,
    P_fraction_array=p_frac,
    F_fraction_array=f_frac,
    minimum_bounds_array=min_bounds,
    maximum_bounds_array=max_bounds,
    extremal_values_array=max_bounds, # Holding un-swept values at their maximums
    sample_location="boundary",
    seed_number=42
)

# --- 3. PLOT BULK SAMPLES ---
print("Plotting Bulk Samples...")
plot_parameter_grid(
    samples=bulk_samples, 
    parameter_labels=labels, 
    max_cols=2, 
    scatter_kwargs={"color": "darkblue", "alpha": 0.5, "s": 15}
)

# --- 4. PLOT BOUNDARY SAMPLES ---
print("Plotting Boundary Samples...")
plot_parameter_grid(
    samples=boundary_samples, 
    parameter_labels=labels, 
    max_cols=2, 
    scatter_kwargs={"color": "crimson", "alpha": 0.6, "s": 20}
)
```