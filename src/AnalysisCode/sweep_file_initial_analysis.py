### === Post-hoc analysis of parallel parameter-sweep output ===
# Loads the aggregated sweep file written by AggregateSaver, lets you filter
# samples by physical quantities, and rebuilds the union mask and convergence
# curve over any subset -- without re-running the sweep. This is possible only
# because the sweep stored per-sample sparse selected-mode indices
# (save_sample_masks = true).

import numpy as np
import h5py
from few.utils.constants import YRSID_SI


# Derived quantities available to filters in addition to the raw per-sample
# scalars. Each maps a name to a function of the loaded section.
_ALIASES = {
    "T_yr":     lambda s: s.scalars["T_inspiral_sec"] / YRSID_SI,
    "log10_m1": lambda s: np.log10(s.scalars["m1"]),
    "log10_m2": lambda s: np.log10(s.scalars["m2"]),
    "q":        lambda s: s.scalars["m2"] / s.scalars["m1"],   # mass ratio m2/m1
    "M":        lambda s: s.scalars["m1"] + s.scalars["m2"],    # total mass
    "snr":      lambda s: s.scalars["effective_LISA_SNR_value"],
}


class SweepSection:
    """
    In-memory view of one section of a sweep output file, for re-aggregation.

    Access any raw per-sample scalar (a, e0, p0, theta, m1, m2, T_inspiral_sec,
    effective_LISA_SNR_value) or a derived alias (T_yr, log10_m1, log10_m2, q, M,
    snr) by indexing: section["T_yr"]. The sparse per-sample masks are held as a
    flat CSR buffer plus an index pointer so any (sample, threshold) selection is
    a cheap slice.
    """

    def __init__(self, section, psd, scalars, thresholds, full_modes, counts, flat):
        self.section = section
        self.psd = psd
        self.scalars = scalars
        self.thresholds = thresholds
        self.full_modes = full_modes
        self.counts = counts                       # (n, nt) per-(sample,threshold) counts
        self.flat = flat                           # flat CSR index buffer
        self.n, self.nt = counts.shape
        self.num_modes = full_modes.shape[0]
        # CSR pointer over blocks ordered sample-major then threshold.
        self.indptr = np.concatenate(([0], np.cumsum(counts.reshape(-1).astype(np.int64))))
        self._cache = {}

    def __getitem__(self, name):
        if name in self.scalars:
            return self.scalars[name]
        if name in self._cache:
            return self._cache[name]
        if name in _ALIASES:
            val = _ALIASES[name](self)
            self._cache[name] = val
            return val
        raise KeyError(
            f"Unknown quantity '{name}'. Known: "
            f"{sorted(self.scalars) + sorted(_ALIASES)}"
        )

    def indices(self, i, t):
        """Selected mode indices for sample i at threshold index t."""
        b = i * self.nt + t
        return self.flat[self.indptr[b]:self.indptr[b + 1]]


def load_sweep_section(file_path, section, psd="flat"):
    """
    Load one section of a sweep output file into a SweepSection.

    Requires the file to have been written with save_sample_masks = true (the
    sparse per-sample indices). Raises a clear error otherwise.
    """
    with h5py.File(file_path, "r") as f:
        if section not in f:
            raise KeyError(f"Section '{section}' not in {file_path}. "
                           f"Available: {[k for k in f.keys()]}")
        g = f[section]
        ps = g["per_sample"]

        idx_key = f"selected_mode_indices_{psd}"
        if idx_key not in ps:
            raise KeyError(
                f"'{idx_key}' not found -- this sweep was run without "
                "save_sample_masks, so per-sample masks were not stored and the "
                "union/convergence cannot be rebuilt over subsets."
            )

        scalar_names = [k for k in ps.keys() if not k.startswith("selected_mode_")]
        scalars = {k: ps[k][:] for k in scalar_names}
        counts = ps[f"selected_mode_number_{psd}"][:]
        flat = ps[idx_key][:]
        thresholds = f["thresholds"][:]
        full_modes = f["full_modes_reference"][:]

    return SweepSection(section, psd, scalars, thresholds, full_modes, counts, flat)


def _apply_op(arr, op, val):
    """Apply one comparison operator, returning a boolean array."""
    if op == "<":
        return arr < val
    if op == "<=":
        return arr <= val
    if op == ">":
        return arr > val
    if op == ">=":
        return arr >= val
    if op == "==":
        return arr == val
    if op == "!=":
        return arr != val
    if op == "between":
        lo, hi = val
        return (arr >= lo) & (arr <= hi)
    if op == "in":
        return np.isin(arr, val)
    raise ValueError(f"Unknown operator '{op}'. Use one of "
                     "<, <=, >, >=, ==, !=, between, in.")


def build_sample_mask(section, conditions):
    """
    Build a boolean sample mask of shape (n,) from a filter specification.

    conditions may be:
      * a dict {quantity: (op, value)} or {quantity: [(op, value), ...]},
        AND-combined across all entries. Quantities may be raw scalars or
        aliases (T_yr, q, ...). Example:
            {"m1": ("<", 1e6), "T_yr": (">", 0.2)}
      * a callable taking the SweepSection and returning a bool (n,) array, for
        OR / arbitrary logic. Example:
            lambda s: (s["m1"] < 1e6) | (s["e0"] > 0.5)
    """
    if callable(conditions):
        mask = np.asarray(conditions(section))
        if mask.shape != (section.n,):
            raise ValueError(f"Callable filter must return shape ({section.n},), "
                             f"got {mask.shape}.")
        return mask.astype(bool)

    mask = np.ones(section.n, dtype=bool)
    for key, spec in conditions.items():
        arr = section[key]
        for op, val in (spec if isinstance(spec, list) else [spec]):
            mask &= _apply_op(arr, op, val)
    return mask


def rebuild_union_mask(section, sample_mask, threshold_idx=None):
    """
    Rebuild the union (OR) of selected modes over the samples where sample_mask
    is True. Returns bool array (n_thresholds_used, num_modes).

    threshold_idx: optional list of threshold indices to restrict to (default all).
    """
    ts = list(range(section.nt)) if threshold_idx is None else list(threshold_idx)
    union = np.zeros((len(ts), section.num_modes), dtype=bool)
    for i in np.flatnonzero(sample_mask):
        for oi, t in enumerate(ts):
            union[oi, section.indices(i, t)] = True
    return union


def rebuild_convergence_curve(section, sample_mask, order=None):
    """
    Cumulative union mode-count vs sample, over the selected samples.

    Returns int array (n_thresholds, n_selected): column j is the number of
    distinct modes in the union after the first j+1 selected samples.

    order: optional sequence of sample indices giving the accumulation order
    (e.g. a shuffle, or np.argsort on a scalar). Default is stored order among
    the selected samples. Because samples are independent, stored order is a
    representative convergence sequence.
    """
    sel = np.flatnonzero(sample_mask)
    seq = sel if order is None else np.asarray(order)

    seen = np.zeros((section.nt, section.num_modes), dtype=bool)
    count = np.zeros(section.nt, dtype=np.int64)
    curve = np.empty((section.nt, len(seq)), dtype=np.int64)
    for col, i in enumerate(seq):
        for t in range(section.nt):
            idx = section.indices(i, t)
            newly = idx[~seen[t, idx]]
            if newly.size:
                seen[t, newly] = True
                count[t] += newly.size
        curve[:, col] = count
    return curve


def union_counts(union_mask):
    """Number of distinct modes per threshold row of a union mask -> (n_rows,)."""
    return union_mask.sum(axis=1)


def modes_in_union(section, union_mask, row=0):
    """The [l, m, k, n] rows selected in a given threshold row of a union mask."""
    return section.full_modes[union_mask[row]]
