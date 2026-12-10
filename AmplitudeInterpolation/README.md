# AmplitudeInterpolation

Error analysis of the interpolated Teukolsky mode amplitudes (paper App. "Amplitude interpolation
error" and Sec. "Amplitude interpolation grid"). Settings and data locations: `config.toml`.

The new mode set uses amplitude grids downsampled from those of the original FEW interpolant:
every other $u$ node is removed from the inner grid (h5 group `regionA`) and every other $Z$ node
from the outer grid (`regionB`). The original interpolant reproduces its stored amplitudes exactly
at its own nodes, so the removed nodes give a direct test of the downsampled interpolant. At each
removed node, over the $(l, m, n)$ modes shared by both files ($l \le 10$, $|n| \le 55$), the script
computes the mode-summed mismatch $\mathcal{M}_\mathcal{A}$ and the largest single-mode error
relative to the peak mode.

| File | What it does | Produces |
|---|---|---|
| `amp_interp_error.py` | Compares the original and downsampled interpolants at the removed grid nodes. | `amp_interp_error.pdf` (Fig. `interp-error`), `amp_interp_error_summary.txt` (Table `interp-error` and the numbers quoted in the text) |

**Input** (FEW amplitude files, set in `config.toml`): `ZNAmps_l10_m10_n55_DS2Outer.h5` (original)
and `ZNAmps_l24_m24_n183_DS2Outer_v8.h5` (downsampled). They are read from `data_dir`, else from
`$FEW_DATA_STORE`, else through FEW's file manager.

**Output**: cache `Data/amplitude_interpolation/amp_interp_error_data.npz` (the slow step; delete it
or pass `--recompute` to redo it), text results `Data/amplitude_interpolation/amp_interp_error_summary.txt`,
figures `Data/Figures/AmplitudeInterpolation/`.

```bash
FEW_DATA_STORE=/path/to/amplitude/files python AmplitudeInterpolation/amp_interp_error.py
```
