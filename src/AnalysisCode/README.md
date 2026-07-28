### Analysis Code 

Contained in this folder is a collection of useful files and functions to analyse results. 

- **Plotting:** The file `plotting_functions.py` houses a variety of useful functions. 
    - There exists a function which dynamically plots parameter samples, namely `plot_parameter_grid()`. The function takes as input the multidimensional array of samples and names of the samples, among other inputs, and creates a visualisaiton of the samples. The numbers of rows and columns are dynamically created based on the dimensionality of the samples array. 
    - Another function, called `plot_selected_modes()`, is defined to plot the retained selected modes as a function of threshold values, with the full existing modes also plotted along with the optional boundary around the previously defined limits in old FEW versions. 


- **Sweep re-analysis:** The file `sweep_analysis.py` loads the aggregated output of the parallel parameter sweep (`parameter_sweep.py`) and lets you re-aggregate over arbitrary subsets of samples *without re-running the sweep*. This works because the sweep stores per-sample sparse selected-mode indices (requires `save_sample_masks = true`).
    - `load_sweep_section(file_path, section, psd="flat")` returns a `SweepSection` — an in-memory view of one section. Index it to get any raw per-sample scalar (`a`, `e0`, `p0`, `theta`, `m1`, `m2`, `T_inspiral_sec`, `effective_LISA_SNR_value`) or a derived alias: `T_yr` (inspiral time in years), `log10_m1`, `log10_m2`, `q` (mass ratio $m_2/m_1$), `M` (total mass), `snr`.
    - `build_sample_mask(section, conditions)` returns a boolean sample mask. `conditions` is either a dict of `{quantity: (op, value)}` (or a list of such tuples per quantity), AND-combined — e.g. `{"m1": ("<", 1e6), "T_yr": (">", 0.2)}` — or a callable `section -> bool array` for OR/arbitrary logic, e.g. `lambda s: (s["m1"] < 1e6) | (s["e0"] > 0.5)`. Operators: `<, <=, >, >=, ==, !=, between, in`.
    - `rebuild_union_mask(section, sample_mask, threshold_idx=None)` rebuilds the union (OR) of selected modes over the masked samples, shape `(n_thresholds, num_modes)`. `rebuild_convergence_curve(section, sample_mask, order=None)` rebuilds the cumulative distinct-mode count versus sample over the subset. Helpers `union_counts()` and `modes_in_union()` give the per-threshold counts and the actual `[l, m, k, n]` rows.
    - Invariant (also a correctness check): with an all-`True` mask, `rebuild_union_mask` equals the stored `union_mask_*` and the convergence curve's final column equals `running_counts_global_*[:, -1]`.





