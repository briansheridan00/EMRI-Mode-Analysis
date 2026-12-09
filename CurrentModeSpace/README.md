# CurrentModeSpace

Which modes of the current FEW (KerrEccEq) mode space are selected over parameter space, and
whether they stay inside the old (reduced) mode space. Settings: `config.toml`.

| File | What it does |
|---|---|
| `run_current_mode_space.py` | Run this. Loads (or generates with FEW, if missing) the data and makes the figures. |
| `current_mode_space_data_gen.py` | Generates the data: mode powers for sweeps over $a$ and $e_0$, and for random samples. |
| `current_mode_space_analysis.py` | Turns the data into mode occurrence maps and minimum sufficient thresholds. |
| `current_mode_space_plots.py` | Plotting functions. |

**Data** (`Data/current-mode-space-results/`): `parameter_sweeps.h5`, `CurrentSpaceModalInclusionSamples.h5`.

**Figures** (`Data/Figures/CurrentModeSpace/`): `mode_space_sweeps_isolated.pdf`, `modal_space_clean.pdf`.

```bash
python CurrentModeSpace/run_current_mode_space.py
```
