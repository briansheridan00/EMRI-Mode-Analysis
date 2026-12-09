# AnalysisCode

Functions shared by the analysis folders.

| File | What it does |
|---|---|
| `global_utility_functions.py` | Config loading and paths, overwrite safeguards (`can_write`, `save_figure`, `require_new_files`), and helpers for reading and filtering the sweep results files. |
| `plotting_functions.py` | Global plot style (`apply_plot_style`, figure widths) and shared plots of samples and modes. |
| `sweep_file_initial_analysis.py` | Loads a sweep results file, filters samples and rebuilds the union mask / convergence curve over any subset. |
