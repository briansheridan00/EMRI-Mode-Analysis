# ConfigFiles

| File | Used by |
|---|---|
| `configuration_interpolant.toml` | `src/Interpolant/`: parameter bounds, grid sizes and skewing of the $p_0$ interpolant grid. |
| `configuration_parameter_generation.toml` | `src/SearchCode/script_sample_generation.py`: parameter bounds, sample numbers and sections ("exploratory", "validation"). |
| `configuration.toml` | `src/SearchCode/parameter_sweep.py`: input/output files, thresholds, PSD curves and output options of the sweep. |
