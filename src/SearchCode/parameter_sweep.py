### === Parallel parameter sweep ===
# Reads the parameter samples produced by script_sample_generation.py, applies
# selection_from_parameters() from trajectory_analysis.py to each sample across a
# multiprocessing pool, and stores WORKER-AGGREGATED results.
#
# Design (see SearchCode README):
#   * Each section's samples are split into contiguous chunks, one per worker.
#   * A worker drives a single SweepAggregator over its chunk: each sample's
#     selected-mode masks are OR-ed into a local master mask (union) and compact
#     per-sample scalars are appended. The heavy 0.5+ MiB power/mode arrays are
#     never stored. At the end of the chunk the worker flushes ONE shard HDF5 file
#     (one file open, no per-run groups) so it scales to 1e5-1e6 samples.
#   * The parent merges the shard files with AggregateSaver.merge_shards: master
#     masks OR together (order-independent), per-sample arrays concatenate, and
#     per-worker convergence curves stack. A single final file is written.
#
# Usage:
#   python parameter_sweep.py [NCPUS]
#   (NCPUS resolves as: explicit arg > SLURM_CPUS_PER_TASK > 1)

from pathlib import Path
import tomllib
import os
import sys
sys.dont_write_bytecode = True
import time
import shutil
import multiprocessing as mp
import h5py
import numpy as np

# ==================== PATH SYSTEM ====================
# Must run at module level: under the 'spawn' start method every worker
# re-imports this module and needs the same import paths available.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT.parent)):
    if _p not in sys.path:
        sys.path.append(_p)

CONFIG_DIR = PROJECT_ROOT / "src" / "ConfigFiles"
config_path = CONFIG_DIR / "configuration.toml"

RESULTS_DIR = PROJECT_ROOT / "src" / "OutputResults" / "SearchResults"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES_DIR = RESULTS_DIR  # samples file lives alongside sweep output


# --- Dual Output Logger for Printing to both Console and File ---
class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# The heavy analysis entry point, sensitivity curve, and the in-memory reducer.
# Imported at module level so both the parent and every spawned worker share them.
from scipy.interpolate import CubicSpline
import few
from few import get_file_manager
from src.SearchCode.trajectory_analysis import selection_from_parameters
from src.SearchCode.file_utils import SweepAggregator

# FEW configuration: log level "info"
few.get_config_setter(reset=True).set_log_level("info")

# LISA sensitivity curve S_n(f): FEW's LPA.txt ASD, squared, as a cubic spline
_lpa_data = np.loadtxt(get_file_manager().get_file("LPA.txt"), skiprows=1)
_lpa_data[:, 1] = _lpa_data[:, 1] ** 2
get_sensitivity = CubicSpline(*_lpa_data.T)


# ==================== WORKER MACHINERY ====================
# Per-worker FEW modules: not picklable, so each worker builds its own once via
# the Pool initializer and reuses them across every sample in its chunk.
_traj = None
_amp = None
_ylm = None


def init_worker():
    global _traj, _amp, _ylm
    from few.trajectory.inspiral import EMRIInspiral
    from few.trajectory.ode.flux import KerrEccEqFlux
    from few.amplitude.ampinterp2d import AmpInterpKerrEccEqExtended
    from few.utils.ylm import GetYlms

    _traj = EMRIInspiral(func=KerrEccEqFlux)
    _amp = AmpInterpKerrEccEqExtended()
    _ylm = GetYlms(lmax=int(np.max(_amp.lmax)))


def _sample_params(row, col_idx):
    """Extract (a, e0, p0, theta, m1, m2) from one sample row given its label map."""
    a = float(row[col_idx["a"]])
    e0 = float(row[col_idx["e0"]])
    theta = float(row[col_idx["theta"]])

    if "p0" in col_idx:
        p0 = float(row[col_idx["p0"]])
    else:
        raise KeyError(
            "Samples have no 'p0' column. Run script_sample_generation.py with "
            "find_p0_base = true so the dp0 column is converted to p0."
        )

    if "log10_m1" in col_idx:
        m1 = 10.0 ** float(row[col_idx["log10_m1"]])
    elif "m1" in col_idx:
        m1 = float(row[col_idx["m1"]])
    else:
        raise KeyError("Samples have no 'm1' or 'log10_m1' column.")

    if "log10_m2" in col_idx:
        m2 = 10.0 ** float(row[col_idx["log10_m2"]])
    elif "m2" in col_idx:
        m2 = float(row[col_idx["m2"]])
    else:
        raise KeyError("Samples have no 'm2' or 'log10_m2' column.")

    return a, e0, p0, theta, m1, m2


def process_chunk(args):
    """
    Evaluate a contiguous chunk of samples into one SweepAggregator shard.

    Returns a small dict: the section, the shard path (or None if the chunk had
    no successful samples), and the success/failure counts. No aggregate data is
    shipped through the pipe -- it lives in the shard file on disk.
    """
    section, chunk, col_idx, params, save_running, save_masks, shard_path = args

    psd_curve = params["PSD_curve"]
    psd_keys = ["flat", "LISA", "LISA_SNR"] if psd_curve == "all" else [psd_curve]

    agg = SweepAggregator( 
        section=section,
        thresholds=params["threshold_list"],
        psd_keys=psd_keys,
        snr_distances_gpc=params.get("SNR_distances", None),
        T_maximum_yr=params.get("T_duration_pad"),
        save_running=save_running,
        save_masks=save_masks,
    )

    for row in chunk:
        try:
            a, e0, p0, theta, m1, m2 = _sample_params(row, col_idx)
            results = selection_from_parameters(
                a, e0, p0, theta, m1, m2,
                _traj, _amp, _ylm,
                threshold_list=params["threshold_list"],
                snr_distances=params.get("SNR_distances", None), 
                num_params=params["number_free_parameters"],
                min_l_tail=params["min_l_tail"], 
                phi=params["phi"], xI0=params["xI0"],
                T_duration_pad=params["T_duration_pad"],
                PSD_curve=psd_curve,
                sensitivity_function=get_sensitivity,
                aggregate_bool=params["aggregate_bool"],
                include_refined_results=True,
                verbose=params["verbose_bool"],
            )
        except Exception as exc:
            agg.note_failure()
            print(f"[{section}] sample eval failed: {exc}", flush=True)
            continue
        agg.update(results)

    wrote = agg.write_shard(shard_path)
    return {
        "section": section,
        "shard_path": shard_path if wrote else None,
        "n_ok": agg.n_ok,
        "n_fail": agg.n_fail,
    }


def _split_indices(n, nchunks):
    """Contiguous chunk boundaries for n items across nchunks workers."""
    nchunks = max(1, min(nchunks, n)) if n > 0 else 1
    bounds = np.linspace(0, n, nchunks + 1).astype(int)
    return [(bounds[i], bounds[i + 1]) for i in range(nchunks)
            if bounds[i + 1] > bounds[i]]


if __name__ == "__main__":
    start_time = time.perf_counter()

    # Worker count: explicit arg > SLURM env > 1
    if len(sys.argv) > 2:
        print("Usage: parameter_sweep.py [NCPUS]", file=sys.stderr)
        sys.exit(1)
    elif len(sys.argv) == 2:
        NCPUS = int(sys.argv[1])
    else:
        NCPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

    # --- Load configuration ---
    with open(config_path, "rb") as file:
        config = tomllib.load(file)

    save_file_name = config["save_file_name"]

    log_file_path = RESULTS_DIR / f"parameter_sweep_output_log_{save_file_name}.txt" 
    sys.stdout = DualLogger(log_file_path)

    import few
    print(rf"Few version: {few.__version__}")
    print(rf"Few module location: {few.__file__}")
    print(rf"Number of worker processes: {NCPUS}")

    from src.SearchCode.file_utils import AggregateSaver

    samples_file_name = config["samples_file_name"]
    save_file_path = RESULTS_DIR / f"{save_file_name}.h5"
    samples_file_path = SAMPLES_DIR / f"{samples_file_name}.h5"
    shard_dir = RESULTS_DIR / f"shards_{save_file_name}"

    requested_sections = config["file_sections"]
    PSD_curve = config["PSD_curve"]
    save_running_curves = config["save_running_curves"]
    save_sample_masks = config.get("save_sample_masks", True)
    keep_shards = config.get("keep_shards", False)

    sweep_params = {
        "threshold_list": list(config["threshold_list"]),
        "PSD_curve": PSD_curve,
        "aggregate_bool": config["aggregate_bool"],
        "SNR_distances": config["SNR_distances"],
        "T_duration_pad": config["T_duration_pad"],
        "phi": config["phi"],
        "xI0": config["xI0"],
        "verbose_bool": config["verbose_bool"],
        "min_l_tail": config["min_l_tail"], 
        "number_free_parameters": config.get("number_free_parameters", 10),  # D; defaults to 10 if absent from config
    }
    psd_keys = ["flat", "LISA", "LISA_SNR"] if PSD_curve == "all" else [PSD_curve] 

    if not samples_file_path.exists():
        sys.exit(f"Samples file not found: {samples_file_path}. Run script_sample_generation.py first.")

    # --- Read samples and their label ordering ---
    with h5py.File(samples_file_path, "r") as hf:
        parameter_labels = list(hf.attrs["parameter_labels"])
        available_sections = list(hf.keys())
        sections = requested_sections if requested_sections else available_sections
        section_samples = {}
        for sec in sections:
            if sec not in hf:
                print(f"[!] Section '{sec}' not in samples file; skipping.")
                continue
            section_samples[sec] = hf[sec][:]

    col_idx = {label: i for i, label in enumerate(parameter_labels)}
    print(f"Parameter labels: {parameter_labels}")
    print(f"Sweeping sections: {list(section_samples.keys())}")
    print(f"PSD curve(s): {psd_keys}")

    # --- Fresh shard directory ---
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    # --- Build one task (and shard path) per (section, worker chunk) ---
    tasks = []
    for sec, samples in section_samples.items():
        n = len(samples)
        for ci, (lo, hi) in enumerate(_split_indices(n, NCPUS)):
            shard_path = str(shard_dir / f"shard_{sec}_{ci:05d}.h5")
            tasks.append((sec, samples[lo:hi], col_idx, sweep_params,
                          save_running_curves, save_sample_masks, shard_path))
    print(f"Total chunks across all sections: {len(tasks)}")

    # --- Run the pool (or serial fallback) ---
    if NCPUS > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=NCPUS, initializer=init_worker) as pool:
            chunk_results = list(pool.imap_unordered(process_chunk, tasks))
    else:
        init_worker()
        chunk_results = [process_chunk(t) for t in tasks]

    eval_time = time.perf_counter()
    print(f"\n[+] Sample evaluation finished in {eval_time - start_time:.1f} secs")

    total_ok = sum(r["n_ok"] for r in chunk_results)
    total_fail = sum(r["n_fail"] for r in chunk_results)
    shard_paths = [r["shard_path"] for r in chunk_results if r["shard_path"] is not None]

    for r in chunk_results:
        tag = "wrote shard" if r["shard_path"] else "no successful samples"
        print(f"[{r['section']}] {r['n_ok']} ok, {r['n_fail']} failed -> {tag}")

    # --- Merge shards into the final aggregated file ---
    if not shard_paths:
        print("\n[!] No successful samples across any section; no output written.")
    else:
        saver = AggregateSaver(save_file_path)
        summary = saver.merge_shards(
            shard_paths,
            author=config["author_list"],
            description=config["description"],
            parameter_labels=parameter_labels,
            extra_attrs={
                "num_workers": NCPUS,
                "samples_file": str(samples_file_path),
                "PSD_curve": PSD_curve,
                "threshold_list": sweep_params["threshold_list"],
                "SNR_distances": sweep_params["SNR_distances"],
                "number_free_parameters": sweep_params["number_free_parameters"],
                "T_duration_pad": sweep_params["T_duration_pad"],
                **({"creation_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}
                   if config["include_date_time"] else {}),
            },
        )
        for sec, info in summary.items():
            print(f"[{sec}] merged {info['n_ok']} samples into group '/{sec}'.")
        print(f"\n[+] Sweep complete. {total_ok} samples evaluated, {total_fail} failed.")
        print(f"[+] Aggregated results written to {save_file_path}")

        if not keep_shards:
            shutil.rmtree(shard_dir)
            print(f"[+] Removed intermediate shard directory {shard_dir}")
        else:
            print(f"[+] Intermediate shards retained in {shard_dir}")

    end_time = time.perf_counter()
    print(f"[+] Log archived at: {log_file_path}")
    print(f"[+] Total elapsed time = {end_time - start_time:.1f} secs")
