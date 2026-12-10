"""Amplitude interpolation error (paper App. "Amplitude interpolation error", sec:interp-error,
and Sec. "Amplitude interpolation grid", sec:limitations.grid).

Point-wise comparison of the original FEW amplitude interpolant (ZNAmps_l10_m10_n55_DS2Outer.h5,
Ref. chapman2025efficient) with the downsampled interpolant of the new mode set
(ZNAmps_l24_m24_n183_DS2Outer_v8.h5) at the original grid nodes that the downsampled grids drop:
  inner grid (h5 group regionA): dropped u nodes (every other u),
  outer grid (h5 group regionB): dropped Z nodes (every other Z).
The original interpolant reproduces its stored data exactly at its own nodes, so the error there
measures the downsampled interpolant against the true amplitudes. Both interpolants are evaluated
directly from the stored spline coefficients (bicubic in (w, u) on each Z slice, linear in Z, as in
few.amplitude.ampinterp2d.AmpInterpKerrEccEq); FEW is only used for the (u, w, Z) -> (a, p, e)
map and the separatrix.

At each node, over the (l, m, n) modes common to both files, two metrics are computed:
  M_A = 1 - Re sum A_old A_new^* / sqrt(sum |A_old|^2 sum |A_new|^2)   (paper Eq. mode-mismatch)
  eps = max |A_new - A_old| / max |A_old|          (worst mode error relative to the peak mode)

Produces
  Figure amp_interp_error.pdf (Fig. interp-error): M_A vs p - p_sep for both grids.
  Text summary with the numbers quoted in the paper (number of common modes, outer-grid median
  and maximum M_A and maximum eps, inner-grid medians, and Table interp-error: max M_A at the
  dropped inner-grid nodes with e <= 0.8 for p - p_sep >= 0, 0.1, 0.5, 1).

Usage (from the project root):
    python AmplitudeInterpolation/amp_interp_error.py [--recompute]
The expensive step (reading both amplitude files) is cached; --recompute redoes it.
"""
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import BSpline
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import NullFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import (can_write, config_path, load_config,
                                                       save_figure)

CONFIG = load_config(Path(__file__).with_name("config.toml"))
_files, _out = CONFIG["amplitude_files"], CONFIG["output"]
OVERWRITE = bool(_out.get("overwrite", False))
CACHE = config_path(_out.get("cache_file"),
                    default="Data/amplitude_interpolation/amp_interp_error_data.npz")
RESULTS = config_path(_out.get("results_file"),
                      default="Data/amplitude_interpolation/amp_interp_error_summary.txt")
FIG_OUT = config_path(_out.get("figures_dir"),
                      default="Data/Figures/AmplitudeInterpolation") / "amp_interp_error.pdf"

MM_FLOOR = 1e-16  # mismatches at round-off are shown at this floor
GRID_NAME = {"A": "Inner grid", "B": "Outer grid"}  # h5 regionA/regionB -> paper naming
KEYS = ("mm", "eps", "dp", "e", "a")


def amplitude_file(name):
    """Path of a FEW amplitude file: config data_dir, else $FEW_DATA_STORE, else FEW's file manager."""
    data_dir = config_path(_files.get("data_dir")) or (
        Path(os.environ["FEW_DATA_STORE"]) if os.environ.get("FEW_DATA_STORE") else None)
    if data_dir is not None:
        return data_dir / name
    from few import get_file_manager
    return Path(get_file_manager().get_file(name))


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------
def common_mode_indices(new_file):
    """Indices of the (l, m, n) modes shared by the original and new files."""
    md = np.array([(l, m, n) for l in range(2, 11) for m in range(l + 1)
                   for n in range(-55, 56)])
    md = np.concatenate([md[md[:, 1] == 0], md[md[:, 1] != 0]])  # FEW v2 ordering
    with h5py.File(new_file) as f:
        lookup = {tuple(x): j for j, x in enumerate(f["modes/mode_indices"][()][:, [0, 1, 3]])}
    i_orig = [i for i, x in enumerate(md) if tuple(x) in lookup]
    i_new = [lookup[tuple(md[i])] for i in i_orig]
    return np.array(i_orig), np.array(i_new)


def basis(knots, x, k=3):
    x = np.clip(x, knots[k], knots[-k - 1])
    return BSpline.design_matrix(x, knots, k).toarray()


class Interpolant:
    """Bicubic spline in (w, u) on each z slice, linear in z (as in AmpInterpKerrEccEq)."""

    def __init__(self, path, region, idx):
        self.g = h5py.File(path, "r")[f"region{region}"]
        self.r, self.idx = region, idx
        self.wk, self.uk, self.zk = (self.g[f"{c}_knots"][()] for c in "wuz")

    def _slice(self, iz, wg, ug):
        C = self.g[f"CoeffsRegion{self.r}"][iz][self.idx]
        C = C.reshape(len(self.idx) * 2, len(self.wk) - 4, len(self.uk) - 4)
        v = np.einsum("iw,qwu,ju->qij", basis(self.wk, wg), C, basis(self.uk, ug), optimize=True)
        v = v.reshape(len(self.idx), 2, len(wg), len(ug))
        return np.moveaxis(v[:, 0] + 1j * v[:, 1], 0, -1)  # (w, u, mode)

    def __call__(self, z, wg, ug):
        hit = np.flatnonzero(np.isclose(self.zk, z, atol=1e-12))
        if hit.size:
            return self._slice(int(hit[0]), wg, ug)
        hi = int(np.clip(np.searchsorted(self.zk, z), 1, len(self.zk) - 1))
        t = (z - self.zk[hi - 1]) / (self.zk[hi] - self.zk[hi - 1])
        return (1 - t) * self._slice(hi - 1, wg, ug) + t * self._slice(hi, wg, ug)


def mode_mismatch(a, b):
    ip = np.real(np.sum(a * b.conj(), -1))
    return 1 - ip / np.sqrt(np.sum(abs(a) ** 2, -1) * np.sum(abs(b) ** 2, -1))


def max_mode_error(a, b):
    """Largest error in any mode relative to the peak mode of the reference a."""
    return np.max(abs(b - a), -1) / np.max(abs(a), -1)


def on_grid(x, xg):
    return np.any(np.isclose(x[:, None], xg[None, :], atol=1e-10), axis=1)


def dropped_node_errors(region, orig_file, new_file, i_orig, i_new):
    from few.utils.mappings.kerrecceq import kerrecceq_backward_map
    from few.utils.geodesic import get_separatrix

    orig, new = Interpolant(orig_file, region, i_orig), Interpolant(new_file, region, i_new)
    attrs_o, attrs_n = orig.g.attrs, new.g.attrs
    wn, un, zn = (np.linspace(0, 1, int(attrs_o[k])) for k in ("NW", "NU", "NZ"))
    un_new, zn_new = (np.linspace(0, 1, int(attrs_n[k])) for k in ("NU", "NZ"))
    # inner grid (regionA) is downsampled in u, outer grid (regionB) in Z
    drop_u = ~on_grid(un, un_new) if region == "A" else np.zeros_like(un, bool)
    drop_z = ~on_grid(zn, zn_new) if region == "B" else np.zeros_like(zn, bool)

    mm, eps, Z, W, U = [], [], [], [], []
    for z, dz in zip(zn, drop_z):
        cols = un if dz else un[drop_u]
        if cols.size == 0:
            continue
        a_old, a_new = orig(z, wn, cols), new(z, wn, cols)
        mm.append(mode_mismatch(a_old, a_new).ravel())
        eps.append(max_mode_error(a_old, a_new).ravel())
        Wg, Ug = np.meshgrid(wn, cols, indexing="ij")
        W.append(Wg.ravel()); U.append(Ug.ravel()); Z.append(np.full(Wg.size, z))
    mm, eps, u, w, z = (np.concatenate(X) for X in (mm, eps, U, W, Z))

    u, w, z = (np.clip(X, 1e-5, 1 - 1e-5) for X in (u, w, z))
    a, p, e, _ = kerrecceq_backward_map(u, w, np.ones_like(u), z,
                                        regionA=(region == "A"), kind="amplitude")
    dp = p - get_separatrix(np.abs(a), e, np.where(a < 0, -1.0, 1.0))
    return dict(mm=np.maximum(np.abs(mm), MM_FLOOR), eps=eps, dp=dp, e=e, a=a)


def load(recompute=False):
    if CACHE.exists() and not recompute:
        d = np.load(CACHE)
        if all(f"{r}_{k}" in d for r in "AB" for k in KEYS):
            print(f"Loaded cached errors: {CACHE}")
            return {r: {k: d[f"{r}_{k}"] for k in KEYS} for r in "AB"}, int(d["n_common_modes"])
        print(f"{CACHE} is missing some fields; recomputing.")
    if not can_write(CACHE, OVERWRITE or recompute):
        raise FileExistsError(f"Cannot write {CACHE}: set overwrite = true in config.toml.")
    orig_file = amplitude_file(_files["original_file"])
    new_file = amplitude_file(_files["new_file"])
    print(f"Comparing {orig_file.name} (original) with {new_file.name} (downsampled)")
    i_orig, i_new = common_mode_indices(new_file)
    res = {r: dropped_node_errors(r, orig_file, new_file, i_orig, i_new) for r in "AB"}
    np.savez(CACHE, n_common_modes=len(i_orig),
             **{f"{r}_{k}": v for r, d in res.items() for k, v in d.items()})
    print(f"Saved cached errors: {CACHE}")
    return res, len(i_orig)


# ---------------------------------------------------------------------------
# Numbers quoted in the paper
# ---------------------------------------------------------------------------
def summarize(res, n_common):
    lines = [f"Common (l, m, n) modes: {n_common}", ""]
    for r, d in res.items():
        mm, eps, dp, e, a = d["mm"], d["eps"], d["dp"], d["e"], d["a"]
        lines += [f"{GRID_NAME[r]} (region{r}), dropped nodes: N = {mm.size}, "
                  f"p - p_sep in [{dp.min():.2e}, {dp.max():.2e}]",
                  f"  all e:     M_A median {np.median(mm):.1e}  95% {np.percentile(mm, 95):.1e}  "
                  f"max {mm.max():.1e} | eps max {eps.max():.1e}"]
        near = dp < 0.03
        if near.any():
            lines.append(f"  p - p_sep < 0.03: M_A median {np.median(mm[near]):.1e}  (N = {near.sum()})")
        lines.append("  e <= 0.8" + (" (Table interp-error):" if r == "A" else ":"))
        for lo in (0.0, 0.1, 0.5, 1.0):
            s = (e <= 0.8 + 1e-9) & (dp >= lo)
            if s.any():
                lines.append(f"    p - p_sep >= {lo:<4}: N = {s.sum():5d}  M_A median "
                             f"{np.median(mm[s]):.1e}  max {mm[s].max():.1e}  "
                             f"max (a <= 0.99) {mm[s & (a <= 0.99 + 1e-9)].max():.1e} | "
                             f"eps max {eps[s].max():.1e}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if can_write(RESULTS, OVERWRITE):
        RESULTS.write_text(text)
        print(f"Saved results: {RESULTS}")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def binned(x, y, nbins=30):
    """Max and median of y in log-spaced bins of x."""
    edges = np.geomspace(x.min(), x.max() * (1 + 1e-12), nbins + 1)
    k = np.digitize(x, edges) - 1
    xc, ymax, ymed = [], [], []
    for b in range(nbins):
        s = k == b
        if s.sum() >= 5:
            xc.append(np.sqrt(edges[b] * edges[b + 1]))
            ymax.append(y[s].max()); ymed.append(np.median(y[s]))
    return np.array(xc), np.array(ymax), np.array(ymed)


def plot(res):
    # Computer Modern for text (cmr10 ships with matplotlib) and math, so no LaTeX install is
    # needed; use_mathtext makes tick labels use CM glyphs (cmr10 has no unicode minus).
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 9,
                         "axes.labelsize": 9, "legend.fontsize": 8})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True,
                             gridspec_kw=dict(wspace=0.06))
    norm = Normalize(0, 0.9)
    for ax, r, lab in zip(axes, "AB", (r"Inner grid (dropped $u$ nodes)",
                                       r"Outer grid (dropped $Z$ nodes)")):
        d = res[r]
        sc = ax.scatter(d["dp"], d["mm"], c=d["e"], norm=norm, cmap="viridis",
                        s=2, lw=0, alpha=0.6, rasterized=True)
        xc, _, ymed = binned(d["dp"], d["mm"])
        ax.plot(xc, ymed, color="k", ls="--", lw=0.8, alpha=0.5, label="median")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$p - p_{\rm sep}$")
        ax.set_title(lab, fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel(r"$\mathcal{M}_\mathcal{A}$")
    axes[0].set_ylim(MM_FLOOR / 2, 1)
    axes[1].legend(loc="lower left", frameon=False)
    fig.colorbar(sc, ax=axes, label=r"$e$", pad=0.015, aspect=25)
    save_figure(fig, FIG_OUT, OVERWRITE, bbox_inches="tight", dpi=300)
    save_figure(fig, FIG_OUT.with_suffix(".png"), OVERWRITE, bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    res, n_common = load(recompute="--recompute" in sys.argv)
    summarize(res, n_common)
    plot(res)
