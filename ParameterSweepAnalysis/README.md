# ParameterSweepAnalysis

Analysis of the parameter sweep results (`src/SearchCode/parameter_sweep.py`): builds the new
mode set and makes the mode occurrence, coverage and validation figures. Settings and data
locations: `config.toml` (read by `config.py`).

**Input data** (`Data/`): extended mode set sweep (`extended-mode-set-sweep/`), new mode set
sweep (`new-mode-set-sweep/`), new mode set (`new_mode_set_results/global_merged_union_mask.npy`,
`full_modes_list.npy`) and the $p_0$ solver failure mask (`p0_solver/`).

**Outputs**: caches and text results in `Data/new_mode_set_results/<Script>/`, figures in
`Data/Figures/ParameterSweepAnalysis/<Script>/`. Cached data are reused on later runs.

| File | What it does | Produces |
|---|---|---|
| `creating_containment_mask.py` | Builds the new mode set from the extended mode set sweep (run once). | mask + mode list, `containment_modes.pdf` |
| `p0_solver.py` | Finds where the $p_0$ solver fails over $(a, e_0)$ (FEW). | `failed_mask_results.npy` |
| `occurrence_coverage_computation.py` | Computes sample containment and mode occurrence data. | caches |
| `plotting_occurrences_coverage.py` | Mode occurrence and parameter coverage figures. | `emri_mode_occurrence_2x2_flat_LISA.pdf`, `emri_param_coverage_2x2_flat_LISA_binned.pdf`, `mode_containment_2x3*.pdf` |
| `validation_statistics.py` | Breach-rate upper bounds of the new mode set on the validation samples. | `validation_statistics.txt` |
| `old_mode_set.py` | Same containment analysis for the old mode set. | `old_range_containment_binned_2x1_*.pdf`, `old_range_validation_statistics.txt` |
| `plotting_lmn_summary.py` | The new mode set in $(l, m)$ and $(l, n)$. | `lmn_summary_panel_*.pdf` |
| `plotting_maximum_l_indices.py` | Maximum $l$ reached over $(\log_{10}(1-a), p_0)$. | `max_l_binned*.pdf` |
| `primary_mass_variation.py` | Maximum $l$ and $n$ versus primary mass. | `max_l_n_vs_mass.pdf` |
| `further_plotting.py` | Parameter counts over mode space, effective SNR vs $m_1$, mean mode number vs $\theta$. | `mode_parameter_counts_lm_ln.pdf`, `effective_snr_vs_m1.pdf`, `mean_modes_vs_theta.pdf` |
| `general_analysis.py` | Effective vs applied threshold, mode footprints over varying parameters. | `effective_kappa.pdf`, `parameter_sweep_mode_occurrences.pdf` |
| `config.py`, `data_checks.py` | Settings, and checks that the input data exist (generating them where possible). | |

Run any script from the project root, e.g. `python ParameterSweepAnalysis/further_plotting.py`.
