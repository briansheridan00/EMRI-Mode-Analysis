"""Plot the effective (mode-selector) SNR against the full-waveform SNR.

Reads the waveform data file (Data/waveform_data/<data_file_name> from
Waveforms/config.toml, or --data-file) and the effective SNR file
(<effective_snr_file_name>, or --eff-file; empty -> the waveform data file), which hold
the same parameter points (checked to match):
    parameters                          [a, e0, p0, theta, m1, m2]
    snr_eff_full / snr_eff_10_55        effective SNR (all modes / l <= 10, |n| <= 55)
    snr_full_by_taper / snr_10_55_by_taper   waveform SNR per taper (taper_cycles)
    snr_full / snr_10_55                waveform SNR, untapered (legacy datasets)
The effective SNR already counts both polarisations, so it is plotted directly
(no sqrt(2)). Bottom panel shows the fractional residual (rho_eff - rho_wf) / rho_wf.
By default the full mode set is plotted; the l <= 10, |n| <= 55 box (--modes 10_55)
is skipped if snr_eff_10_55 is not in the file.

Usage (from any directory):
    python Waveforms/plot_effective_vs_full_snr.py \
        [--data-file path.h5] [--eff-file path.h5] [--taper 2 | --taper none] [--modes full|10_55] \
        [--color-by a] [-o effective_vs_full_snr.pdf] [--show]
"""

import argparse
from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import save_figure
from src.AnalysisCode.plotting_functions import apply_plot_style
from Waveforms.config import (
    EFFECTIVE_SNR_DATASETS,
    EFFECTIVE_SNR_FILE,
    FIGURES_ROOT,
    OVERWRITE,
    SNR_COMPARISON_COLOR_PARAM,
    TAPER_CYCLES,
    WAVEFORM_DATA_FILE,
    WAVEFORM_SNR_DATASETS,
)

# Global plot style (rcParams) from src/AnalysisCode/plotting_functions.py
apply_plot_style()

FIG_DIR = FIGURES_ROOT / "EffectiveSNR"

PARAM_NAMES =["a", "e0", "p0", "theta", "m1", "m2"]
PARAM_LABELS = {"a": r"$a$", "e0": r"$e_0$", "p0": r"$p_0$", "theta": r"$\theta$",
                "m1": r"$\log_{10} m_1$", "m2": r"$m_2$"}


def parse_taper(value):
    """--taper value: a number of cycles (-1 = untapered column) or 'none' (legacy snr_<modes>)."""
    return None if str(value).lower() == "none" else float(value)


def load_snrs(data_file, modes="full", taper=TAPER_CYCLES, eff_file=None):
    """Parameters, effective SNR and waveform SNR of one mode set ("full" or "10_55").
    The effective SNR is read from eff_file (None -> data_file), whose parameter points must
    match those of data_file.
    The waveform SNR is the snr_<modes>_by_taper column at `taper`; with taper None (or
    no per-taper dataset / no such taper in the file) the untapered snr_<modes> is used.
    Returns (params, rho_eff, rho_wf, label) or None if the effective SNR is not found."""
    if eff_file is None:
        eff_file = data_file
    eff_name = EFFECTIVE_SNR_DATASETS[modes]
    by_taper_name = WAVEFORM_SNR_DATASETS[modes]
    legacy_name = f"snr_{modes}"
    with h5py.File(eff_file, "r") as f:
        if eff_name not in f:
            print(f"Dataset '{eff_name}' not in {eff_file}: skipping the '{modes}' plot "
                  "(set effective_snr_file_name in Waveforms/config.toml, or run "
                  "waveform_sweep_over_parameters.py with calculate_eff_snr = true).")
            return None
        rho_eff = f[eff_name][()]
        params_eff = f["parameters"][()] if "parameters" in f else None
    with h5py.File(data_file, "r") as f:
        params = f["parameters"][()]
        if params_eff is not None and (params_eff.shape != params.shape
                                       or not np.allclose(params_eff, params)):
            raise ValueError(f"The parameter points of {eff_file} and {data_file} differ: "
                             "the SNRs cannot be compared one-to-one.")

        k = None
        if taper is not None and by_taper_name in f and "taper_cycles" in f:
            matches = np.flatnonzero(np.isclose(f["taper_cycles"][()], taper))
            if len(matches) > 0:
                k = int(matches[0])
            else:
                print(f"Taper {taper:g} not in the file's taper_cycles {f['taper_cycles'][()]}; "
                      f"using '{legacy_name}' instead.")
        if k is not None:
            rho_wf = f[by_taper_name][:, k]
            label = f"taper{taper:g}"
        elif legacy_name in f:
            rho_wf = f[legacy_name][()]
            label = "untapered"
        else:
            raise KeyError(f"Neither '{by_taper_name}' (at taper {taper}) nor '{legacy_name}' "
                           f"found in {data_file}.")

    if rho_eff.ndim != 1 or len(rho_eff) != len(params) or len(rho_wf) != len(params):
        raise ValueError(f"Shapes do not match: parameters {params.shape}, '{eff_name}' "
                         f"{rho_eff.shape}, waveform SNR {rho_wf.shape}.")
    return params, rho_eff, rho_wf, label


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-file", default=None,
                        help="waveform data file (default: [waveform_snr_runs] in Waveforms/config.toml)")
    parser.add_argument("--eff-file", default=None,
                        help="effective SNR file (default: [waveform_snr_runs] effective_snr_file_name)")
    parser.add_argument("--taper", type=parse_taper, default=TAPER_CYCLES,
                        help="waveform taper in cycles (-1 = untapered column); 'none' uses the "
                             "legacy untapered snr_<modes> dataset (default: taper_cycles in config.toml)")
    parser.add_argument("--modes", choices=["full", "10_55"], default="full")
    parser.add_argument("--color-by", choices=PARAM_NAMES, default=SNR_COMPARISON_COLOR_PARAM)
    parser.add_argument("-o", "--output", default=None,
                        help="output figure (default: <figures_dir>/EffectiveSNR/...pdf)")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    data_file = Path(args.data_file) if args.data_file else WAVEFORM_DATA_FILE
    if not data_file.exists():
        raise FileNotFoundError(
            f"Waveform data file not found: {data_file}. Generate it with "
            "Waveforms/waveform_sweep_over_parameters.py or pass --data-file path/to/file.h5."
        )
    eff_file = Path(args.eff_file) if args.eff_file else EFFECTIVE_SNR_FILE
    if not eff_file.exists():
        raise FileNotFoundError(f"Effective SNR file not found: {eff_file}. Pass --eff-file "
                                "path/to/file.h5 or set effective_snr_file_name in config.toml.")
    print(f"[data] Using waveform data file: {data_file}")
    print(f"[data] Using effective SNR file: {eff_file}")

    loaded = load_snrs(data_file, modes=args.modes, taper=args.taper, eff_file=eff_file)
    if loaded is None:
        return
    params, rho_eff, rho_wf, taper_label = loaded
    n = len(rho_eff)

    valid = np.isfinite(rho_eff) & np.isfinite(rho_wf) & (rho_wf > 0) & (rho_eff > 0)
    if not np.any(valid):
        print("No valid samples to plot.")
        return
    resid = np.full(n, np.nan)
    resid[valid] = (rho_eff[valid] - rho_wf[valid]) / rho_wf[valid]
    med = np.median(resid[valid])
    print(f"{valid.sum()} / {n} valid points; median residual {100 * med:+.1f}%, "
          f"16-84%: [{100 * np.percentile(resid[valid], 16):+.1f}%, {100 * np.percentile(resid[valid], 84):+.1f}%]")

    cvals = params[:, PARAM_NAMES.index(args.color_by)]
    if args.color_by == "m1":
        cvals = np.log10(cvals)

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(3.15, 3.7), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))

    sc = ax.scatter(rho_wf[valid], rho_eff[valid], c=cvals[valid], cmap="viridis",
                    s=3, alpha=0.7, lw=0, rasterized=True)
    lo = min(rho_wf[valid].min(), rho_eff[valid].min())
    hi = max(rho_wf[valid].max(), rho_eff[valid].max())
    lims = (lo / 1.3, hi * 1.3)
    ax.plot(lims, lims, "k--", lw=1, label="1:1")
    ax.plot(lims, np.multiply(lims, 1 + med), "C3--", lw=1, label=rf"Median residual (${100 * med:+.1f}\%$)")
    ax.set(xscale="log", yscale="log", xlim=lims, ylim=lims)
    ax.set_ylabel(r"$\rho_{\rm eff}$")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, which="major", alpha=0.3)

    axr.scatter(rho_wf[valid], resid[valid], c=cvals[valid], cmap="viridis",
                s=3, alpha=0.7, lw=0, rasterized=True)
    axr.axhline(0, color="k", ls="--", lw=1)
    axr.axhline(med, color="C3", ls="--", lw=1)
    axr.set_xscale("log")
    axr.set_xlabel(r"$\rho_{\rm wf}$")
    axr.set_ylabel(r"$\Delta \rho / \rho_{\rm wf}$")
    axr.grid(True, which="major", alpha=0.3)

    cb = fig.colorbar(sc, ax=[ax, axr], pad=0.02, aspect=30)
    cb.set_label(PARAM_LABELS[args.color_by])
    cb.solids.set_alpha(1)

    output = (Path(args.output) if args.output
              else FIG_DIR / f"effective_vs_waveform_snr_{args.modes}_{taper_label}_{args.color_by}.pdf")
    # scatter is rasterized, axes/text vector; never overwrites unless overwrite = true
    save_figure(fig, output, overwrite=OVERWRITE, dpi=300, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
