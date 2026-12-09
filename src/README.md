# src

Core code used by the analysis folders.

| Folder | What it does |
|---|---|
| `Interpolant/` | Builds the $p_0$ interpolant: $p_0(\log_{10} m_1, \log_{10} m_2, a, e_0)$ for an inspiral of fixed duration $T$. |
| `SearchCode/` | Parameter sample generation and the parallel parameter sweep (integrated mode powers and mode selection). |
| `AnalysisCode/` | Shared utilities and plotting functions. |
| `ConfigFiles/` | Configuration files for the interpolant, the samples and the sweep. |

Outputs are written to `src/OutputResults/` (not in the repository).
