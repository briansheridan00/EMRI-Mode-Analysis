# EMRI Mode Analysis

Code for the analysis of which harmonic modes $(l, m, k, n)$ of the FastEMRIWaveforms (FEW)
Kerr eccentric equatorial waveform model are needed across the EMRI parameter space.

## Folders

| Folder | What it does |
|---|---|
| `src/` | Core code: the $p_0$ interpolant, parameter sample generation, the (HPC) parameter sweep with mode selection, and shared analysis/plotting functions. |
| `CurrentModeSpace/` | Which modes of the current FEW mode space are selected over parameter space. |
| `ParameterSweepAnalysis/` | Builds the new mode set from the parameter sweep and makes the mode occurrence, coverage and validation figures. |
| `Waveforms/` | Full waveform runs: SNRs and mismatches of the new vs old mode sets, and modal frequency plots. |
| `AmplitudeInterpolation/` | Error analysis of the interpolated mode amplitudes. |

Each folder has its own `README.md` and (for the analysis folders) a `config.toml`.

## Workflow

1. `src/Interpolant/`: build the $p_0$ interpolant.
2. `src/SearchCode/`: generate parameter samples, then run the parameter sweep (HPC).
3. `ParameterSweepAnalysis/`: build the new mode set and make the figures.
4. `Waveforms/`, `CurrentModeSpace/`: waveform comparisons and the current mode space.
5. `AmplitudeInterpolation/`: interpolation error of the downsampled amplitude grids.

## Data

Data: [Zenodo https://doi.org/10.5281/zenodo.25016547](https://doi.org/10.5281/zenodo.25016547)

Input data and results live in `Data/` (not in the repository). Each analysis folder's
`config.toml` sets the file locations, with defaults inside `Data/`. Figures are saved to
`Data/Figures/<folder>/`. Existing files are never overwritten unless `overwrite = true` in
the folder's `config.toml`.

## Installation

Python >= 3.11. FEW is installed from the `mode-analysis-paper-v1.0` tag of
[https://github.com/briansheridan00/FastEMRIWaveforms/](https://github.com/briansheridan00/FastEMRIWaveforms/tree/mode-analysis-paper-v1.0):

```bash
conda create -n few-env -c conda-forge python=3.12 pip cxx-compiler cmake ninja liblapacke
conda activate few-env
pip install -r requirements.txt
few_files fetch    # download FEW's data files
```

Run every script from the project root, e.g. `python ParameterSweepAnalysis/further_plotting.py`.
