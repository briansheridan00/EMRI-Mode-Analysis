### Interpolant for $p_0$ at $T$ yr

The interpolant yields the initial semi-latus rectum $p_0$ as a continuous function across a unified 4D parameter space consisting of:
- Primary mass, $\log_{10}(m_1)$
- Secondary mass, $\log_{10}(m_2)$
- Central black hole spin, $a$
- Initial orbital eccentricity, $e_0$

All values are evaluated at a fixed, constant inspiral time $T$ years until merger. 


**Resolving Boundary Failures**

The upper right-hand corner of the parameter space (extremely high spins combined with high initial eccentricities) occasionally fails to solve because the FEW software package cannot reliably resolve these extreme relativistic trajectories. To handle these edge cases without breaking the grid, the generation script utilizes nearest-neighbor grid patching at the 2D slice level to cleanly fill in any NaN values before writing to the HDF5 file.


**Grid Generation Toggles**

The 4D data grid is generated based on the configuration defined in `/ParameterSearchDirectory/ configuration_interpolant.toml`. You can configure: 
- Parameter Boundary Values: The minimum and maximum values for $\log_{10}(m_1)$, $\log_{10}(m_2)$, $a$, and $e_0$. 
- Number of Points: The number of grid points can be set individually for each parameter axis. This allows a high-resolution coverage of parameter space without comprimising accuracy. 
- Skewing Exponents: The exponents, $\beta$, used to skew the uniform distributions into non-uniform ones, namely $\mathcal{V} = \mathcal{U}^{\beta}$. These can be set for each parameter. 
- Validation Settings: The number of validation points to use to test the absolute and relative errors between the interpolant and the true method. Additionally we can define the interpolant method, i.e. the curve method connecting nearby grid points. It is recommended to use the cubic method, which requires a minimum of four points per grid axis. 
- Contour plot grid size: Define the number of rows and columns for the illustrative contour plots. The rows are the primary masses, the columns are the secondary masses, and each contour plot runs over spin and initial eccentricity. We choose a number of samples uniformly between the defined mass range bounds to comprise the row and column values. 



**Loading the 4D Interpolant** 

Because the updated database structure is stored as a true 4D array, you no longer need to find the "closest match" indices or load individual 2D slices. Instead, we instantiate a single `RegularGridInterpolator` across all four dimensions simultaneously. This allows you to evaluate any arbitrary coordinate $(\log_{10}(m_1), \log_{10}(m_2), a, e_0)$ using fast, vectorized multi-dimensional interpolation.

```Python
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

# Path to the updated 4D HDF5 file
file_path = "saved_interpolant.h5" 

with h5py.File(file_path, "r") as hf:
    # Read the 4D grid coordinate axes
    log10_m1_range = hf["log10_m1_range"][:]
    log10_m2_range = hf["log10_m2_range"][:]
    a_range = hf["a_range"][:]
    e0_range = hf["e0_range"][:]
    
    # Read the raw 4D value dataset: shape (len(m1), len(m2), len(a), len(e0))
    p0_grid_4d = hf["p0_grid_4d"][:]

# Reconstruct the unified 4D interpolator
# Note: Masses are interpolated in continuous log10 space!
unified_interpolator = RegularGridInterpolator(
    points=(log10_m1_range, log10_m2_range, a_range, e0_range),
    values=p0_grid_4d,
    method="cubic", 
    bounds_error=False,
    fill_value=None,
)

print("[+] 4D Interpolator successfully reconstructed.")

# Example evaluation: Querying arbitrary continuous physical values
target_m1 = 7.5e5       # Continuous mass, not restricted to grid nodes
target_m2 = 25.3        # Continuous mass
target_a = 0.72
target_e0 = 0.45

# Convert masses to log10 coordinates to match the interpolator's grid space
query_point = [np.log10(target_m1), np.log10(target_m2), target_a, target_e0]
predicted_p0 = unified_interpolator(query_point)[0]

print(f"Interpolated p0 for m1={target_m1:.2e}, m2={target_m2:.1f}, a={target_a}, e0={target_e0}: {predicted_p0:.6f}")
```
