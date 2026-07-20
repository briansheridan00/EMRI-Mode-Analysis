### Interpolant for $p_0$ at $T$ yr

The interpolant yields the initial semi-latus rectum $p_0$ as a continuous function across a unified 4D parameter space consisting of:
- Primary mass, $\log_{10}(m_1)$
- Secondary mass, $\log_{10}(m_2)$
- Central black hole spin, $a$
- Initial orbital eccentricity, $e_0$

All values are evaluated at a fixed, constant inspiral time $T$ years until merger. 


**Pipeline Scripts**

The workflow is split into three scripts, all driven by `configuration_interpolant.toml` and writing to `ResultsData/InterpolantResults/`:

1. `create_new_interpolant_mp.py [NCPUS]` — builds the 4D $p_0$ data grid in parallel (one worker task per fixed $(m_1, m_2)$ slice) and writes `{save_file_name}.h5`. Worker count resolves as: explicit argument > `SLURM_CPUS_PER_TASK` > 1 (serial).
2. `verify_interpolant_mp.py [NCPUS]` — draws `number_of_testing_points` random samples across the 4D space, computes the ground-truth $p_0$ and inspiral durations in parallel, prints the cross-validation table, and writes the verification dataset to `{save_file_name}_verification.h5` (sample coordinates, `p0_true`, `p0_interp`, `abs_err`, `rel_err`, `t_true_yr`, `t_interp_yr`, `dt_yr`, plus provenance attributes).
3. `plot_interpolant_checks.py` — loads the saved interpolant (and verification summary, if present) and produces the multi-panel contour visualization `interpolated_values_plot.png`.

`create_new_interpolant.py` is the original serial script combining all three stages.

**SLURM submission**

`run_interpolant_pipeline.sbatch` runs all three stages sequentially on one node; the mp scripts read `SLURM_CPUS_PER_TASK` for their worker count. Submit from this directory:

```bash
mkdir -p logs && sbatch run_interpolant_pipeline.sbatch
```

Stages toggle via `RUN_GENERATE`/`RUN_VERIFY`/`RUN_PLOT` (e.g. `sbatch --export=ALL,RUN_GENERATE=0 ...` to re-verify an existing grid), and the conda environment via `CONDA_ENV` (default `few-kerr-amp-dev`). Adjust the `#SBATCH` resource directives and the environment-activation block to the target cluster.


**Installing `few` on the cluster**

The pipeline depends on FastEMRIWaveforms (`few`). This project currently runs against the `mode-indices-analysis` branch of the fork `https://github.com/briansheridan00/FastEMRIWaveforms` (upstream is `BlackHolePerturbationToolkit/FastEMRIWaveforms`), installed with pip from a git clone. `few` builds C++/Cython extensions via scikit-build-core, so the cleanest route is a conda environment that provides the compiler toolchain, then a pip install of the clone into that environment.

On a login node (compute nodes usually have no internet access):

```bash
# 1. Create the build/run environment from conda-forge
conda create -n few-kerr-amp-dev -c conda-forge --override-channels \
    python=3.12 pip cxx-compiler cmake ninja liblapacke
conda activate few-kerr-amp-dev

# 2. Clone the repository and check out the working branch
git clone https://github.com/briansheridan00/FastEMRIWaveforms.git
cd FastEMRIWaveforms
git checkout mode-indices-analysis

# 3. Build and install into the active environment
pip install .
# ...or an editable install if you intend to modify the source:
# pip install -e .

# 4. Pre-fetch the few data files (compute nodes cannot download them)
few_files fetch

# 5. Verify
python -c "import few; print(few.__version__, few.__file__)"
```

Notes:

- The package version is derived from git tags, so clone with full history (no `--depth 1`); a successful install reports a version like `2.0.0.post1.dev94+g314bdff6c`.
- If CMake fails to locate LAPACKE despite the `liblapacke` conda package, set `FEW_LAPACKE_FETCH=ON` in the environment before `pip install .` and the build will download and compile LAPACKE itself.
- `few_files fetch` downloads every registered data file (trajectory/amplitude data) into few's storage directory so runtime never needs network access. Use `few_files list` to inspect what is present, and `--storage-dir` (or a few config file) to redirect storage onto a shared filesystem visible from compute nodes — home directories work but check quota.
- GPU nodes (optional): the CPU build above suffices for this pipeline; a CUDA backend is available separately via `pip install fastemriwaveforms-cuda12x` (or `-cuda11x`), matching the cluster's CUDA version.
- The interpolant scripts pin `OMP_NUM_THREADS=1` in the sbatch wrapper so few's internal threading does not oversubscribe cores under the multiprocessing pool.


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
