# SearchCode

Parameter sample generation and the parallel parameter sweep: for every sample, the integrated
power of every mode (flat and LISA PSD weighting) and the modes selected at each power
threshold / luminosity distance. Outputs: `src/OutputResults/SearchResults/`.

| File | What it does | Produces |
|---|---|---|
| `script_sample_generation.py` | Generates the parameter samples (needs the $p_0$ interpolant). Settings: `configuration_parameter_generation.toml`. | samples `.h5`, plots |
| `sample_generation.py` | Functions to draw skewed samples in the bulk / on the boundary of parameter space. | |
| `p0_manipulation.py` | Loads the $p_0$ interpolant and converts $\delta p_0$ to $p_0$. | |
| `parameter_sweep.py [NCPUS]` | Runs the mode selection over all samples in parallel. Settings: `configuration.toml`. | sweep results `.h5`, log |
| `trajectory_analysis.py` | Trajectory, amplitudes, integrated mode powers and mode selection for one sample. | |
| `file_utils.py` | Aggregates and saves the sweep results (per-worker shards merged into one file). | |
| `run_parameter_sweep.sbatch` | Runs `parameter_sweep.py` on a SLURM cluster. | |

Order: interpolant (`../Interpolant/`) -> `script_sample_generation.py` -> `parameter_sweep.py`.

```bash
cd src/SearchCode && mkdir -p logs && sbatch run_parameter_sweep.sbatch
```
