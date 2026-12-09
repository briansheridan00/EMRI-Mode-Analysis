### === Global utility functions ===
# Common helpers for reading and filtering the parameter-sweep output files
# (written by src/SearchCode/parameter_sweep.py), shared across the analysis folders.
#
# Per-sample datasets live in f[section_name]["per_sample"]; for each PSD key the selected
# modes are stored sparsely as
#   selected_mode_number_<psd>  : (n_samples, n_thresholds) number of selected modes
#   selected_mode_indices_<psd> : flat buffer of mode indices (into full_modes_reference),
#                                 ordered sample-major then threshold.

from pathlib import Path
import tomllib

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


### === Configuration files ===
# Each analysis folder has a config.toml with the locations of its data files. Paths in the
# config files are relative to the project root (EMRI-Mode-Analysis/) unless absolute.
def load_config(config_file):
    """Read a TOML configuration file into a dict."""
    config_file = Path(config_file)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")
    with open(config_file, "rb") as fh:
        return tomllib.load(fh)


def config_path(value, root=PROJECT_ROOT, default=None):
    """Path from a config entry (relative paths are taken from the project root).
    An empty string or None falls back to `default` (None if no default is given)."""
    if value is None or str(value).strip() == "":
        if default is None:
            return None
        value = default
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(root) / path


def config_paths(values, root=PROJECT_ROOT, default=None):
    """List of paths from a list of config entries (empty entries are dropped).
    An empty or missing list falls back to `default` (a list of entries)."""
    paths = [p for p in (config_path(v, root) for v in (values or [])) if p is not None]
    if not paths and default:
        paths = [p for p in (config_path(v, root) for v in default) if p is not None]
    return paths


def require_paths(paths, description):
    """Raise a clear error if a required path (or list of paths) is unset or missing."""
    if paths is None or (isinstance(paths, list) and len(paths) == 0):
        raise ValueError(f"No {description} specified in the configuration file.")
    missing = [p for p in (paths if isinstance(paths, list) else [paths]) if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{description} not found: " + ", ".join(str(p) for p in missing))
    return paths


def can_write(path, overwrite=False):
    """True if `path` may be written: it does not exist yet, or overwrite is True.
    Otherwise the existing file is kept, a note is printed and False is returned.
    Creates the parent folder when writing is allowed."""
    path = Path(path)
    if path.exists() and not overwrite:
        print(f"[kept] {path} already exists and was not overwritten "
              "(set overwrite = true under [output] in the folder's config.toml to replace it).")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    return True


def save_figure(fig, path, overwrite=False, **savefig_kwargs):
    """fig.savefig(path) unless the file already exists and overwrite is False."""
    if can_write(path, overwrite):
        fig.savefig(path, **savefig_kwargs)
        print(f"Saved figure: {path}")
        return True
    return False


def require_new_files(paths, overwrite=False, description="output file"):
    """Raise before an expensive computation if any of its output files already exists
    (unless overwrite is True), so that saved data are never silently replaced."""
    paths = [Path(p) for p in (paths if isinstance(paths, (list, tuple)) else [paths])]
    existing = [p for p in paths if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{description} already exists: " + ", ".join(str(p) for p in existing)
            + ". Delete it, or set overwrite = true in the folder's config.toml to re-create it."
        )
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
    return paths


# PSD keys that refer to the LISA PSD (their "thresholds" are luminosity distances in Gpc)
LISA_KEYS = ("LISA_SNR", "LISA_PSD", "LISA")


def is_lisa_key(psd_key):
    return psd_key in LISA_KEYS


def resolve_mode_dataset_keys(grp, psd_key):
    """Dynamically resolves mode dataset keys, aliasing between LISA_SNR, LISA_PSD, LISA, and flat."""
    direct_num = f"selected_mode_number_{psd_key}"
    direct_idx = f"selected_mode_indices_{psd_key}"
    if direct_num in grp and direct_idx in grp:
        return direct_num, direct_idx

    # Check common aliases
    if psd_key in LISA_KEYS:
        candidates = ["LISA_SNR", "LISA_PSD", "LISA"]
    elif psd_key in ["flat", "FLAT"]:
        candidates = ["flat", "FLAT"]
    else:
        candidates = [psd_key]

    for cand in candidates:
        num_k = f"selected_mode_number_{cand}"
        idx_k = f"selected_mode_indices_{cand}"
        if num_k in grp and idx_k in grp:
            return num_k, idx_k

    # Single dataset fallback
    all_num_keys = [
        k for k in grp.keys() if k.startswith("selected_mode_number_")
    ]
    if len(all_num_keys) == 1:
        num_k = all_num_keys[0]
        suffix = num_k.replace("selected_mode_number_", "")
        idx_k = f"selected_mode_indices_{suffix}"
        if idx_k in grp:
            return num_k, idx_k

    available = [k for k in grp.keys() if "selected_mode" in k]
    raise KeyError(
        f"Could not resolve mode dataset for psd_key='{psd_key}'. "
        f"Available mode keys in HDF5 file: {available}"
    )


def csr_offsets(counts):
    """Flattened per-(sample, threshold) mode counts and their cumulative offsets into the
    flat selected_mode_indices buffer: the modes of flat position i are
    indices[offsets[i] : offsets[i] + flat_counts[i]]. Returns (flat_counts, offsets)."""
    # Cumulative offsets for flattened index access
    flat_counts = counts.ravel()
    offsets = np.zeros(len(flat_counts) + 1, dtype=np.int64)
    np.cumsum(flat_counts, out=offsets[1:])
    return flat_counts, offsets


def load_param_concat(file_locations, name, section_name="exploratory"):
    """Per-sample parameter `name` concatenated over the files, in file order."""
    if isinstance(file_locations, (str, Path)):
        file_locations = [file_locations]
    out = []
    for loc in file_locations:
        with h5py.File(loc, "r") as f:
            out.append(f[section_name]["per_sample"][name][()])
    return np.concatenate(out)


def load_eps_array(file_location, psd_key):
    """Threshold levels (flat PSD) or luminosity distance levels in Gpc (LISA PSD) of a sweep
    file. Falls back to the thresholds if the file has no distances (None if neither exists)."""
    with h5py.File(file_location, "r") as f:
        thresholds = np.array(f["thresholds"]) if "thresholds" in f else None
        dists = (
            np.array(f["snr_distances_gpc"])
            if "snr_distances_gpc" in f
            else None
        )
    return dists if (dists is not None and is_lisa_key(psd_key)) else thresholds


def load_parameter_data(
    file_locations,
    section_name="exploratory",
    parameter_labels=("a", "e0", "p0", "theta", "m1", "m2", "T_inspiral_sec"),
):
    """Concatenates per-sample parameters across all files (adds log10_m1 / log10_m2)."""
    if isinstance(file_locations, (str, Path)):
        file_locations = [file_locations]

    chunks = {p: [] for p in parameter_labels}
    for loc in file_locations:
        with h5py.File(loc, "r") as f:
            grp = f[section_name]["per_sample"]
            for p in parameter_labels:
                if p in grp:
                    chunks[p].append(grp[p][()])

    param_data = {p: np.concatenate(v) for p, v in chunks.items() if len(v) > 0}
    for m in ("m1", "m2"):
        if m in param_data:
            param_data[f"log10_{m}"] = np.log10(param_data[m])
    return param_data


def get_matching_indices(parameters, bounds_dict):
    """Lazily evaluates parameter bounds against HDF5 group columns.

    bounds_dict maps a parameter name (or "log10_<name>") to one of:
      - (low, high)                     -> low <= value <= high
      - {"val": v, "atol": tol}         -> |value - v| <= tol
      - {"val": v, "log10_tol": tol}    -> |log10(value) - log10(v)| <= tol
      - {"min": lo} and/or {"max": hi}  -> one-sided bounds
      - a number v                      -> value == v (np.isclose)
    An empty bounds_dict returns all sample indices. Malformed specs raise an error.
    """
    if not bounds_dict:
        first_key = next(iter(parameters.keys()))
        return np.arange(len(parameters[first_key]))

    def get_param_array(name):
        if name in parameters:
            return parameters[name][()]
        elif name.startswith("log10_") and name[6:] in parameters:
            return np.log10(parameters[name[6:]][()])
        elif f"log10_{name}" in parameters:
            return 10 ** parameters[f"log10_{name}"][()]
        else:
            raise KeyError(f"Parameter '{name}' not found in HDF5 group/dict.")

    first_param = next(iter(bounds_dict.keys()))
    first_vals = get_param_array(first_param)
    match_mask = np.ones(len(first_vals), dtype=bool)

    for param_name, spec in bounds_dict.items():
        vals = (
            get_param_array(param_name)
            if param_name != first_param
            else first_vals
        )

        if isinstance(spec, (tuple, list)):
            if len(spec) != 2:
                raise ValueError(
                    f"Range for '{param_name}' must be a (min, max) tuple or list."
                )
            low, high = spec
            match_mask &= (vals >= low) & (vals <= high)

        elif isinstance(spec, dict):
            if "val" in spec and "log10_tol" in spec:
                target_log = np.log10(spec["val"])
                match_mask &= (
                    np.abs(np.log10(vals) - target_log) <= spec["log10_tol"]
                )
            elif "val" in spec and "atol" in spec:
                match_mask &= np.abs(vals - spec["val"]) <= spec["atol"]
            elif "min" in spec or "max" in spec:
                if "min" in spec:
                    match_mask &= vals >= spec["min"]
                if "max" in spec:
                    match_mask &= vals <= spec["max"]
            else:
                raise ValueError(
                    f"Invalid spec dict for '{param_name}': {spec}"
                )

        elif isinstance(spec, (int, float, np.number)):
            match_mask &= np.isclose(vals, spec)

        else:
            raise TypeError(
                f"Unsupported spec type for '{param_name}': {type(spec)}"
            )

    return np.where(match_mask)[0]


# Function to open HDF5 file and print metadata and structure (moved from src/SearchCode/file_utils.py) 
# => Works for all types of HDF5 files 
#   => (i.e. especially parameter samples file, and sweep results file from SweepAggregate and AggregateSaver classes). 
def analyse_hdf5_file(filepath):
    """Recursively prints the metadata, structure, and contents of an HDF5 file."""

    def _print_structure(name, obj, indent=0):
        spacing = "  " * indent

        if isinstance(obj, h5py.Group):
            print(f"{spacing}• Group: {name}")
            # Recursively step into group items
            for key, item in obj.items():
                _print_structure(key, item, indent + 1)

        elif isinstance(obj, h5py.Dataset):
            # Scalar dataset (shape is () or size is 1)
            if obj.shape == () or obj.size == 1:
                val = obj[()]
                if isinstance(val, bytes):
                    val = val.decode("utf-8")
                print(
                    f"{spacing}* Dataset: {name} = {val} (Scalar, type: {obj.dtype})"
                )
            else:
                print(
                    f"{spacing}* Dataset: {name} | Shape: {obj.shape} | Type: {obj.dtype}"
                )

    print("=== Complete Automated HDF5 Deep Analysis ===")
    with h5py.File(filepath, "r") as f:
        print("[Global File Metadata]")
        if f.attrs:
            for attr_name, attr_val in f.attrs.items():
                print(f"  • {attr_name}: {attr_val}")
        else:
            print("  (No global attributes found)")

        print("\n[File Hierarchy and Data]")
        for key, item in f.items():
            _print_structure(key, item, indent=1)
