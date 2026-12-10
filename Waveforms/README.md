# Waveforms

Full FEW waveform runs comparing the new (full) mode set with the old mode set
($l \le 10$, $|n| \le 55$). Settings and data locations: `config.toml` (read by `config.py`).

| File | What it does | Produces |
|---|---|---|
| `waveform_sweep_over_parameters.py` | Generates waveforms for random parameter points: SNRs and mismatches per power threshold and taper, optionally the effective SNR (long run, GPU recommended). | `Data/waveform_data/<output_file_name>` |
| `waveform_data_analysis.py` | Analysis of that file: SNR ratio contour, SNR selections, SNR vs $m_1$, mismatch plots, retained modes, effective vs waveform SNR. | figures + `waveform_analysis_results.txt` |
| `mismatch_kappa0_vs_snr.py` | Mismatch at $\kappa = 0$ versus SNR (needs a file with $\kappa = 0$). | `mismatch_th0_vs_snr_taper*.pdf` |
| `plot_effective_vs_full_snr.py` | Effective SNR versus waveform SNR (`--modes full` or `10_55`). | `effective_vs_waveform_snr_*.pdf` |
| `modal_frequencies.py` | Characteristic strain of the strongest modes against the LISA noise curve. | `modal_characteristic_strain.pdf` |
| `config.py` | Shared settings from `config.toml`. | |

**Data files** (`Data/waveform_data/`, set in `config.toml`): `waveform_sweep_results_taper_random_v2.h5`
(main runs, thresholds 1e-5 to 1e-1), `waveform_sweep_results_taper_random_v3.h5` (runs with
$\kappa = 0$) and `effective_snr_results_random.h5` (effective SNRs), all for the same parameter points.

Figures go to `Data/Figures/Waveforms/<Script>/`, text results to `Data/waveform_results/`.

```bash
python Waveforms/waveform_data_analysis.py
```
