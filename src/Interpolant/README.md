# Interpolant

Builds the interpolant of the initial semi-latus rectum $p_0$ over
$(\log_{10} m_1, \log_{10} m_2, a, e_0)$ giving an inspiral of fixed duration $T$ years, used to
place the parameter samples. Settings: `src/ConfigFiles/configuration_interpolant.toml`.
Outputs: `src/OutputResults/InterpolantResults/`.

| File | What it does | Produces |
|---|---|---|
| `create_new_interpolant_mp.py [NCPUS]` | Builds the 4D $p_0$ grid in parallel. | `<save_file_name>.h5` |
| `verify_interpolant_mp.py [NCPUS]` | Checks the interpolant against random test points. | `<save_file_name>_verification.h5` |
| `plot_interpolant_checks.py` | Contour plots of $p_0$ over $(a, e_0)$. | `interpolated_values_plot.png` |
| `create_new_interpolant.py` | Original serial version of all three steps. | as above |
| `run_interpolant_pipeline.sbatch` | Runs the three parallel steps on a SLURM cluster. | |

```bash
cd src/Interpolant && mkdir -p logs && sbatch run_interpolant_pipeline.sbatch
```
