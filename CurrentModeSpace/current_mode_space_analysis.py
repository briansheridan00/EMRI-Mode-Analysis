### === Current mode space: analysis ===
# Functions to load the saved current-mode-space data (see current_mode_space_data_gen.py)
# and reduce it to the quantities plotted in current_mode_space_plots.py:
#   * mode-occurrence maps in (l, |m|) and (l, |n|) for the a / e0 sweeps,
#   * mode-occurrence maps over a set of thresholds for the random samples,
#   * the minimum threshold for which the selected modes are contained in the old (reduced)
#     mode space, interpolated over (a, e0).

import h5py
import numpy as np
from scipy.interpolate import griddata

from src.AnalysisCode.plotting_functions import format_sci_label


### === General mode-selection helpers ===
def selected_modes(powers, full_modes, th=1e-5):
    """Keep the loudest modes until the cumulative power reaches sum(powers) * (1 - th)^2."""
    powers = np.asarray(powers)
    valid_mask = np.isfinite(powers) & (powers >= 0)
    powers_mask = powers[valid_mask]
    modes_mask = full_modes[valid_mask]

    if len(powers_mask) == 0:
        return np.array([]), np.empty((0, 4))

    idx = np.argsort(powers_mask)[::-1]
    powers_sorted = powers_mask[idx]
    modes_sorted = modes_mask[idx]
    cum_power = np.cumsum(powers_sorted)
    target = np.sum(powers_sorted) * (1.0 - th) ** 2
    n_keep = np.searchsorted(cum_power, target) + 1
    return powers_sorted[:n_keep], modes_sorted[:n_keep]


def mode_axes(full_modes):
    """Unique l, |m|, |n| values and their index lookups for the mode-space grids."""
    l_vals = np.unique(full_modes[:, 0]).astype(int)
    abs_m_vals = np.unique(np.abs(full_modes[:, 1])).astype(int)
    abs_n_vals = np.unique(np.abs(full_modes[:, 3])).astype(int)
    l_index = {l: i for i, l in enumerate(l_vals)}
    abs_m_index = {m: i for i, m in enumerate(abs_m_vals)}
    abs_n_index = {n: i for i, n in enumerate(abs_n_vals)}
    return l_vals, abs_m_vals, abs_n_vals, l_index, abs_m_index, abs_n_index


def init_mode_maps(full_modes):
    """Empty (l, |m|) and (l, |n|) grids with 1 wherever a mode exists in full_modes (0 otherwise).
    Returns (lm_map, ln_map) along with the outputs of mode_axes()."""
    l_vals, abs_m_vals, abs_n_vals, l_index, abs_m_index, abs_n_index = mode_axes(full_modes)
    lm_map = np.zeros((len(abs_m_vals), len(l_vals)), dtype=int)
    ln_map = np.zeros((len(abs_n_vals), len(l_vals)), dtype=int)

    for l, m, k, n in full_modes:
        lm_map[abs_m_index[int(abs(m))], l_index[int(l)]] = 1
        ln_map[abs_n_index[int(abs(n))], l_index[int(l)]] = 1

    axes = (l_vals, abs_m_vals, abs_n_vals, l_index, abs_m_index, abs_n_index)
    return lm_map, ln_map, axes


def compact_levels(maps, value_labels):
    """Keep only the value indices (>= 2) that actually appear in the maps, renumbered 2, 3, ...
    (0 = N/A and 1 = Never are left as they are). Returns the remapped maps and kept labels."""
    present = np.unique(np.concatenate([m[m >= 2] for m in maps]))
    lookup = np.arange(max(m.max() for m in maps) + 1)
    lookup[present] = 2 + np.arange(len(present))
    return [lookup[m] for m in maps], [value_labels[i - 2] for i in present]


### === Mode Number over Parameter Variation (a / e0 sweeps) ===
def load_sweep_runs(sweep_file):
    """Load the sweep runs, split by sweep and sorted by the swept parameter.
    Returns (full_modes, section1_runs, section2_runs) for the a sweep and e0 sweep, where each
    run is a dict {"a", "e0", "powers"}."""
    # --- Load runs, split by sweep and sort by the swept parameter ---
    section1_runs, section2_runs = [], []  # a sweep, e0 sweep
    with h5py.File(sweep_file, "r") as f:
        full_modes = f["all_modes"][:]  # (N_modes, 4) -> [l, m, k, n]
        for run_grp in f["runs"].values():
            params = run_grp.attrs["params"]  # [a, e0, dp0, theta]
            record = {"a": float(params[0]), "e0": float(params[1]), "powers": run_grp["powers"][:]}
            sweep_tag = run_grp.attrs.get("sweep_tag", "")
            if sweep_tag == "a_sweep":
                section1_runs.append(record)
            elif sweep_tag == "e0_sweep":
                section2_runs.append(record)

    section1_runs = sorted(section1_runs, key=lambda x: x["a"])
    section2_runs = sorted(section2_runs, key=lambda x: x["e0"])
    return full_modes, section1_runs, section2_runs


def build_sweep_maps(full_modes, section1_runs, section2_runs, th_selection=1e-5):
    """Mode-space grids for the sweeps: (l, |m|) coloured by the a sweep and (l, |n|) coloured
    by the e0 sweep. th_selection is the relative power threshold passed to selected_modes()."""
    # --- Mode-space grids ---
    # 0 = not in all_modes (white), 1 = exists but never selected (grey), i+2 = selected in run i
    lm_map, ln_map, (l_vals, abs_m_vals, abs_n_vals, l_index, abs_m_index, abs_n_index) = \
        init_mode_maps(full_modes)

    # (l, |m|) from the a sweep; reversed so the lowest parameter value is drawn on top
    for i, run in reversed(list(enumerate(section1_runs))):
        _, active_modes = selected_modes(run["powers"], full_modes, th=th_selection)
        for l, m, k, n in active_modes:
            lm_map[abs_m_index[int(abs(m))], l_index[int(l)]] = i + 2

    # (l, |n|) from the e0 sweep
    for i, run in reversed(list(enumerate(section2_runs))):
        _, active_modes = selected_modes(run["powers"], full_modes, th=th_selection)
        for l, m, k, n in active_modes:
            ln_map[abs_n_index[int(abs(n))], l_index[int(l)]] = i + 2

    # Keep only the parameter values that are visible in each map
    (lm_map,), values_sec1 = compact_levels([lm_map], [f"{run['a']:.3g}" for run in section1_runs])
    (ln_map,), values_sec2 = compact_levels([ln_map], [f"{run['e0']:.2f}" for run in section2_runs])

    return {
        "lm_map": lm_map, "ln_map": ln_map,
        "values_sec1": values_sec1, "values_sec2": values_sec2,
        "l_vals": l_vals, "abs_m_vals": abs_m_vals, "abs_n_vals": abs_n_vals,
    }


### === Parameter Space Sweep - Analysis (random samples) ===
def load_sample_params(samples_file):
    """Parameters [a, e0, dp0, theta] of every saved random-sample run (in run order).
    Returns (file attributes, P) with P of shape (N_runs, 4)."""
    with h5py.File(samples_file, "r") as f:
        attrs = dict(f.attrs)
        keys = sorted(f["runs"].keys(), key=int)
        P = np.array([f["runs"][k].attrs["params"] for k in keys], dtype=float)
    return attrs, P


def print_sample_diagnostics(P, short_names=("a", "e0", "dp0", "theta")):
    """Print the range, number of unique values and step sizes per parameter."""
    print("N runs:", len(P))

    # Range, number of unique values and step sizes per parameter
    for j, nm in enumerate(short_names):
        u = np.unique(np.round(P[:, j], 10))
        d = np.diff(u)
        print(f"{nm:6s} range=[{u.min():.5f}, {u.max():.5f}]  n_unique={len(u):5d}  "
              f"min step={d.min() if len(d) else np.nan:.3e}  median step={np.median(d) if len(d) else np.nan:.3e}")
        if len(u) > 1:
            k = (u - u.min()) / d.min()
            print(f"{'':6s} on-grid fraction={np.mean(np.isclose(k, np.round(k), atol=1e-6)):.2f}")
    n_unique = [len(np.unique(np.round(P[:, j], 10))) for j in range(4)]
    print("Product of unique counts:", np.prod(n_unique), " vs N runs:", len(P),
          " unique 4-tuples:", len(np.unique(np.round(P, 10), axis=0)))


def passes_containment_filter(e0, dp0, theta, e0_max, dp0_target, dp0_tol, theta_target, theta_tol):
    """True for runs near (dp0, theta) = (dp0_target, theta_target) with e0 <= e0_max, i.e. the
    runs used for the containment contour. Works on scalars or arrays."""
    return (
        (e0 <= e0_max)
        & (np.abs(dp0 - dp0_target) <= dp0_tol)
        & (np.abs(theta - theta_target) <= theta_tol)
    )


def smallest_contained_threshold(powers, full_modes, threshold_list_asc, l_max, m_max, n_max):
    """Smallest threshold whose selected modes are contained in the reduced space
    l < l_max, |m| < m_max, |n| < n_max (None if no threshold satisfies this)."""
    for thresh in threshold_list_asc:
        _, modes_selected = selected_modes(powers, full_modes, thresh)
        if len(modes_selected) == 0:
            continue
        if (np.max(modes_selected[:, 0]) < l_max
                and np.max(np.abs(modes_selected[:, 1])) < m_max
                and np.max(np.abs(modes_selected[:, 3])) < n_max):
            return thresh
    return None


def analyse_samples(samples_file, thresholds, threshold_list_asc, containment_filter, l_max, m_max, n_max):
    """Single pass over the random-sample runs.

    - For each threshold in `thresholds`, the union of selected modes over all runs.
    - For runs passing the containment filter (kwargs of passes_containment_filter() except
      e0, dp0, theta), the index in threshold_list_asc of the smallest threshold whose selected
      modes lie within l < l_max, |m| < m_max, |n| < n_max (NaN if none).

    Returns (full_modes, modes_by_thresh, pairs, z_vals) with pairs the (a, e0) of each filtered run.
    """
    threshold_to_int = {th: i for i, th in enumerate(threshold_list_asc)}

    # --- Single pass over the runs ---
    selected_by_thresh = {alpha: set() for alpha in thresholds}
    pairs, z_vals = [], []

    with h5py.File(samples_file, "r") as f:
        full_modes = np.array(f["all_modes"])
        for run in f["runs"].values():
            params = np.asarray(run.attrs["params"], dtype=float)
            powers = np.array(run["powers"])

            # Union of selected modes over all runs, per threshold
            for alpha in thresholds:
                _, modes_this_run = selected_modes(powers, full_modes, alpha)
                selected_by_thresh[alpha].update(map(tuple, modes_this_run))

            # Smallest threshold whose selected modes are contained in the reduced space
            a, e0, dp0, theta = params
            if not passes_containment_filter(e0, dp0, theta, **containment_filter):
                continue
            smallest_threshold = smallest_contained_threshold(
                powers, full_modes, threshold_list_asc, l_max, m_max, n_max
            )
            pairs.append((a, e0))
            z_vals.append(threshold_to_int[smallest_threshold] if smallest_threshold is not None else np.nan)

    modes_by_thresh = {alpha: np.array(sorted(s)).reshape(-1, 4) for alpha, s in selected_by_thresh.items()}
    for alpha in thresholds:
        print(f"α={alpha:.0e}: {len(modes_by_thresh[alpha])} unique modes")
    pairs = np.array(pairs, dtype=float)
    z_vals = np.array(z_vals, dtype=float)
    print("Runs used in panel (c):", len(pairs))
    return full_modes, modes_by_thresh, pairs, z_vals


def interpolate_containment(pairs, z_vals, n_grid=50):
    """Interpolate containment index onto an (a, e0) grid. Returns (A, E0, Z_interp)."""
    a_grid = np.linspace(0.0, 1.0, n_grid)
    e0_grid = np.linspace(0.0, 1.0, n_grid)
    A, E0 = np.meshgrid(a_grid, e0_grid, indexing="ij")
    Z_interp = griddata(pairs, z_vals, (A, E0), method="linear")
    return A, E0, Z_interp


def build_threshold_maps(full_modes, modes_by_thresh, thresholds):
    """Mode-occurrence grids in (l, |m|) and (l, |n|) coloured by threshold."""
    # --- Mode-occurrence grids ---
    # 0 = not in all_modes (white), 1 = never selected (grey), i+2 = selected at thresholds[i]
    # Larger thresholds are applied last, so each cell shows the largest threshold keeping that mode
    lm_map, ln_map, (l_vals, abs_m_vals, abs_n_vals, l_index, abs_m_index, abs_n_index) = \
        init_mode_maps(full_modes)

    for idx, alpha in enumerate(thresholds, start=2):
        for l, m, k, n in modes_by_thresh[alpha]:
            li = l_index[int(l)]
            lm_map[abs_m_index[int(abs(m))], li] = idx
            ln_map[abs_n_index[int(abs(n))], li] = idx

    # Keep only the thresholds visible in (a) or (b) (shared colorbar)
    (lm_map, ln_map), threshold_labels = compact_levels(
        [lm_map, ln_map], [format_sci_label(alpha) for alpha in thresholds]
    )

    return {
        "lm_map": lm_map, "ln_map": ln_map, "threshold_labels": threshold_labels,
        "l_vals": l_vals, "abs_m_vals": abs_m_vals, "abs_n_vals": abs_n_vals,
    }
