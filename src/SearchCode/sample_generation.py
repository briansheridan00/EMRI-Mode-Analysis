### === Parameter sample generation ===
# Functions to draw parameter samples: uniform samples, transformed to (min, max) bounds and
# skewed towards either bound (V = U^beta), produced in the bulk of parameter space and/or on
# its boundary (produce_samples_from_parameters()).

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
    



### Function to produce multidimensional array of uniform samples.  
def uniform_samples(
    sample_number=1, 
    dimension_number=6, 
    seed_number=None
):  
    rng = np.random.default_rng(seed=seed_number) 
    uniform_draws = rng.random(size=(sample_number, dimension_number)) 
    return uniform_draws 


### Function to shift, rescale, and transform samples. 
def transform_samples( 
    samples=None,                 # Should be shape: (samples, dimensions)
    minimum_bounds_array=None,    # Array of length dimensions, with minimum bounds. 
    maximum_bounds_array=None,    # Array of length dimensions, with maximum bounds. 
    P_fraction_array=None,        # Fraction of samples to separate at splitting point. Length dimensions.
    F_fraction_array=None,        # Splitting point fraction where fraction P of samples reach fraction F of parameter range. Length dimensions. 
):

    # Safe identity comparison check for None
    if samples is None: 
        raise ValueError("No samples detected. Please provide samples to transform.")

    samples = np.asarray(samples) 

    try:
        sample_number, sample_dimension = np.shape(samples) 
    except Exception as err:
        raise ValueError(f"Sample array not of shape (sample_number, sample_dimensions). Received shape: {np.shape(samples)}") 

    # Handle bounds arrays defaults and validation using 'is None' / 'is not None'
    if minimum_bounds_array is None and maximum_bounds_array is None:
        print("Minimum bounds not detected. Rescaling to (0,1).")
        minimum_bounds_array = np.zeros(sample_dimension)
        maximum_bounds_array = np.ones(sample_dimension) 

    if minimum_bounds_array is None and maximum_bounds_array is not None:
        raise ValueError("Mismatch between bounds arrays. Please provide both arrays.")
    if minimum_bounds_array is not None and maximum_bounds_array is None:
        raise ValueError("Mismatch between bounds arrays. Please provide both arrays.")

    minimum_bounds_array = np.asarray(minimum_bounds_array)
    maximum_bounds_array = np.asarray(maximum_bounds_array)

    # Handle scaling parameters defaults and validation
    if P_fraction_array is None and F_fraction_array is None:
        print("Fill fraction and Percentage arrays not detected. Scaling to uniform distribution.") 
        P_fraction_array = 0.5 * np.ones(sample_dimension) 
        F_fraction_array = 0.5 * np.ones(sample_dimension) 

    if P_fraction_array is None and F_fraction_array is not None:
        raise ValueError("Mismatch between fraction arrays. Please provide both arrays.")
    if P_fraction_array is not None and F_fraction_array is None:
        raise ValueError("Mismatch between fraction arrays. Please provide both arrays.") 
    
    P_fraction_array = np.asarray(P_fraction_array)
    F_fraction_array = np.asarray(F_fraction_array)

    if len(P_fraction_array) != sample_dimension or len(F_fraction_array) != sample_dimension:
        raise ValueError("Fraction arrays do not match the sample dimension.")

    # Compute exponential scaling factors per dimension
    exponents_array = np.array([ 
        np.log10(F_fraction_array[i]) / np.log10(P_fraction_array[i]) 
        for i in range(sample_dimension)
    ]) 

    transformed_samples = np.full((sample_number, sample_dimension), np.nan) 

    # Loop over dimensions (columns) to scale the vector array cleanly
    for i in range(sample_dimension):
        transformed_samples[:, i] = minimum_bounds_array[i] + (
            maximum_bounds_array[i] - minimum_bounds_array[i]
        ) * (samples[:, i] ** (exponents_array[i])) 

    return transformed_samples



### Function to produce parameter samples based on input information. 
# => Parameters should be *[a, e0, dp0, theta, log10_m1, log10_m2], although we allow flexible usage. 
# => We compute proper lower p0 bounds later, so we can add the dp0 value to it.  
def produce_samples_from_parameters( 
    sample_number = 1, 
    sample_dimension = None, 
    P_fraction_array = None, 
    F_fraction_array = None, 
    minimum_bounds_array = None, 
    maximum_bounds_array = None, 
    extremal_values_array = None, 
    sample_location = "bulk", # Options: "bulk" or "boundary". 
    verbose_bool = False,
    seed_number = None,
):
    
    valid_locations = {"bulk", "boundary"}
    if sample_location not in valid_locations:
        raise ValueError(f"Invalid location definition '{sample_location}'. Expected one of {valid_locations}")

    # Resolve and validate sample_dimension & F_fraction_array
    if sample_dimension is None and F_fraction_array is None:
        raise ValueError(
            "You must provide either 'sample_dimension' or 'F_fraction_array' to determine the dimensionality."
        )
    
    if sample_dimension is None:
        # Infer dimension from F_fraction_array
        sample_dimension = len(F_fraction_array)
    elif F_fraction_array is None:
        # If dimension is provided but F is missing, initialize with 0.5 and print notice
        F_fraction_array = np.full(sample_dimension, 0.5)
        print(f"[INFO] No 'F_fraction_array' provided. Initialized with uniform 0.5 values by default for dimension {sample_dimension}.")
    else:
        # Safety check: If both are provided, make sure they don't contradict each other
        if len(F_fraction_array) != sample_dimension:
            raise ValueError(
                f"Mismatch: 'sample_dimension' is {sample_dimension}, "
                f"but 'F_fraction_array' has a length of {len(F_fraction_array)}."
            )

    # Initialize P_fraction_array if missing (default to 0.5)
    if P_fraction_array is None:
        P_fraction_array = np.full(sample_dimension, 0.5)
    else:
        # Ensure it matches the dimension
        if len(P_fraction_array) != sample_dimension:
            raise ValueError(
                f"Length of 'P_fraction_array' ({len(P_fraction_array)}) "
                f"does not match 'sample_dimension' ({sample_dimension})."
            )

    # Initialize minimum and maximum bounds if missing (default to 0.0 and 1.0)
    if minimum_bounds_array is None:
        minimum_bounds_array = np.zeros(sample_dimension)
    else:
        if len(minimum_bounds_array) != sample_dimension:
            raise ValueError(
                f"Length of 'minimum_bounds_array' ({len(minimum_bounds_array)}) "
                f"does not match 'sample_dimension' ({sample_dimension})."
            )

    if maximum_bounds_array is None:
        maximum_bounds_array = np.ones(sample_dimension)
    else:
        if len(maximum_bounds_array) != sample_dimension:
            raise ValueError(
                f"Length of 'maximum_bounds_array' ({len(maximum_bounds_array)}) "
                f"does not match 'sample_dimension' ({sample_dimension})."
            )

    # Verbose logging
    if verbose_bool:
        print(f"[INFO] Resolved sample_dimension: {sample_dimension}")
        print(f"[INFO] F_fraction_array: {F_fraction_array}")
        print(f"[INFO] P_fraction_array: {P_fraction_array}")
        print(f"[INFO] Min Bounds: {minimum_bounds_array}")
        print(f"[INFO] Max Bounds: {maximum_bounds_array}")


    ### DRAWING BULK POINTS ### 
    if sample_location == "bulk": 

        uniform_samples_draw = uniform_samples(
            sample_number=sample_number, 
            dimension_number=sample_dimension, 
            seed_number=seed_number, 
        )

        transformed_samples_draw = transform_samples( 
            samples=uniform_samples_draw, 
            minimum_bounds_array=minimum_bounds_array, 
            maximum_bounds_array=maximum_bounds_array, 
            P_fraction_array=P_fraction_array, 
            F_fraction_array=F_fraction_array, 
        ) 

        return transformed_samples_draw 


    ### DRAWING BOUNDARY POINTS ###
    elif sample_location == "boundary":
        # 1. Safety verification of extremal values
        if extremal_values_array is None:
            raise ValueError(
                "You must provide 'extremal_values_array' when requesting boundary samples."
            )
        
        extremal_values_array = np.asarray(extremal_values_array)
        if len(extremal_values_array) != sample_dimension:
            raise ValueError(
                f"Length of 'extremal_values_array' ({len(extremal_values_array)}) "
                f"must match 'sample_dimension' ({sample_dimension})."
            )

        # Allocate sample allocation per dimension loop
        individual_sample_number = int(sample_number / sample_dimension)
        if individual_sample_number < 1:
            raise ValueError(
                f"The requested sample_number ({sample_number}) is too small to split "
                f"among {sample_dimension} dimensions. Please increase sample_number."
            )
        
        boundary_blocks = []

        # Loop through each parameter dimension to sweep it individually
        for dim_idx in range(sample_dimension):
            # Start with a block filled with your base extremal values
            block = np.tile(extremal_values_array, (individual_sample_number, 1))

            # Draw 1D uniform samples for the active sweep dimension
            sweep_uniform = uniform_samples(
                sample_number=individual_sample_number, 
                dimension_number=1, 
                seed_number=seed_number
            )

            # Map the 1D samples through your transform_samples function
            # Using only the bounds and fractions associated with the current dimension
            sweep_transformed = transform_samples(
                samples=sweep_uniform,
                minimum_bounds_array=[minimum_bounds_array[dim_idx]],
                maximum_bounds_array=[maximum_bounds_array[dim_idx]],
                P_fraction_array=[P_fraction_array[dim_idx]],
                F_fraction_array=[F_fraction_array[dim_idx]]
            )

            # Overwrite the static column of the active dimension with your transformed sweep samples
            block[:, dim_idx] = sweep_transformed.flatten()

            boundary_blocks.append(block)

        # Merge all boundary blocks into a single dataset
        return np.vstack(boundary_blocks)

