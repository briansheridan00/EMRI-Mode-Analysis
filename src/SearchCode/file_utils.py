### === Saving the parallel parameter sweep results ===
# SweepAggregator: in-memory reducer used by each worker of parameter_sweep.py (union of the
# selected-mode masks, compact per-sample scalars, optional sparse per-sample masks), written
# to one shard HDF5 file per worker. AggregateSaver.merge_shards(): merges the shard files
# into the final sweep results file.

import os
import datetime
import numpy as np
import h5py


### In-memory incremental reducer for the parallel parameter sweep.
# => This is the single source of aggregation truth. A worker builds one
#    SweepAggregator, feeds it each sample's selection_from_parameters output via
#    update(), and flushes ONE shard HDF5 file at the end of its chunk. No per-run
#    groups and no per-sample file open, so it scales
#    to 1e5-1e6 samples. The parent later merges shards with AggregateSaver.merge_shards.
#    Only the small aggregate products are kept; the heavy power/mode arrays are dropped.


# Extended scalar key list to collect dynamic tail, fit, and power metrics
SWEEP_SCALAR_KEYS = [
    # Intrinsic / Extrinsic parameters
    "a", "e0", "p0", "theta", "m1", "m2", "T_inspiral_sec",

    # Flat PSD scalar metrics 
    "power_alpha_decay_flat", 
    "power_alpha_decay_flat_max_mode",

    # LISA PSD scalar metrics 
    "power_alpha_decay_LISA", 
    "power_alpha_decay_LISA_max_mode",

    # LISA_SNR PSD scalar metrics 
    "power_alpha_decay_LISA_SNR", 
    "power_alpha_decay_LISA_SNR_max_mode",
]


class SweepAggregator:
    """
    Accumulates one worker's chunk in memory, then writes a single shard file.

    Parameters
    ----------
    section : str
        Section name this chunk belongs to (e.g. "exploratory").
    thresholds : array-like
        Mode-selection power thresholds.
    psd_keys : list of str
        PSD curve keys produced per sample, e.g. ["flat", "LISA", "LISA_SNR"].
    snr_distances_gpc : array-like, optional
        SNR distance grid in Gpc.
    T_maximum_yr : float, optional
        Maximum integration time in years.
    epsilon_LISA_SNR : float, optional
        Target relative accuracy / threshold parameter for LISA_SNR.
    save_running : bool
        Whether to record the per-worker cumulative mode-count curve.
    save_masks : bool
        Whether to store per-sample sparse selected-mode indices. 
    """

    def __init__(
        self,
        section,
        thresholds,
        psd_keys,
        snr_distances_gpc=None,
        T_maximum_yr=None,
        epsilon_LISA_SNR=None,
        save_running=True,
        save_masks=True,
        sweep_scalars=SWEEP_SCALAR_KEYS,
    ):
        self.section = section
        self.thresholds = np.asarray(thresholds) if thresholds is not None else None
        self.snr_distances_gpc = np.asarray(snr_distances_gpc) if snr_distances_gpc is not None else None
        self.T_maximum_yr = T_maximum_yr
        self.epsilon_LISA_SNR = epsilon_LISA_SNR
        self.psd_keys = list(psd_keys)
        self.save_running = save_running
        self.save_masks = save_masks

        self.nt_k = {}  # Dynamic map: psd_key -> threshold dimension length
        self.union_mask = {k: None for k in self.psd_keys}  # (nt_k, num_modes) bool union
        self.running = {k: [] for k in self.psd_keys}       # list of (nt_k,) cumulative counts
        self.mode_numbers = {k: [] for k in self.psd_keys}  # list of (nt_k,) per-sample counts
        self.sel_indices = {k: [] for k in self.psd_keys}   # per (sample, threshold) sparse indices
        self.scalars = {name: [] for name in sweep_scalars}
        self.full_modes_ref = None
        self.num_modes = None
        self.n_ok = 0
        self.n_fail = 0

    def note_failure(self):
        """Record a sample that failed to evaluate (skipped)."""
        self.n_fail += 1

    def update(self, results):
        if self.full_modes_ref is None:
            self.full_modes_ref = np.asarray(results["full_modes"])
            self.num_modes = self.full_modes_ref.shape[0]

        for k in self.psd_keys:
            sel = np.asarray(results[f"selected_modes_{k}"], dtype=bool)
            if sel.ndim == 1:
                sel = sel[None, :]

            nt_k = sel.shape[0]
            self.nt_k[k] = nt_k

            if self.union_mask[k] is None:
                self.union_mask[k] = np.zeros((nt_k, self.num_modes), dtype=bool)

            self.union_mask[k] |= sel
            mode_nums = np.asarray(results[f"selected_mode_number_{k}"])
            self.mode_numbers[k].append(mode_nums)

            if self.save_masks:
                for t in range(nt_k):
                    self.sel_indices[k].append(np.flatnonzero(sel[t]).astype(np.int32))

            if self.save_running:
                self.running[k].append(self.union_mask[k].sum(axis=1).copy())

        # Dynamically register any new keys output by selection_from_parameters
        array_prefixes = ("effective_", "epsilon_", "power_per_l_", "cutoff_")
        for key in results.keys():
            if (key.startswith(array_prefixes) or key == "T_inspiral_sec") and key not in self.scalars:
                self.scalars[key] = []        
        
        # Collect scalar/array metrics with proper array-shaped NaN fallback
        for name in list(self.scalars.keys()):
            if name in results and results[name] is not None:
                self.scalars[name].append(results[name])
            else:
                # Fallback matching expected shape if previous valid samples exist
                if len(self.scalars[name]) > 0 and isinstance(self.scalars[name][-1], np.ndarray):
                    shape = self.scalars[name][-1].shape
                    nan_arr = np.full(shape, np.nan)
                    self.scalars[name].append(nan_arr)
                else:
                    self.scalars[name].append(np.nan)

        self.n_ok += 1

    @property
    def is_empty(self):
        return self.n_ok == 0

    def write_shard(self, path):
        """Flush the accumulated chunk to a single shard HDF5 file."""
        if self.is_empty:
            return False

        with h5py.File(path, "w") as f:
            f.attrs["section"] = self.section
            f.attrs["n_ok"] = int(self.n_ok)
            f.attrs["n_fail"] = int(self.n_fail)
            f.attrs["psd_keys"] = list(self.psd_keys)
            f.attrs["save_running"] = bool(self.save_running)
            f.attrs["save_masks"] = bool(self.save_masks)
            if self.T_maximum_yr is not None:
                f.attrs["T_maximum_yr"] = float(self.T_maximum_yr)
            if self.epsilon_LISA_SNR is not None:
                f.attrs["epsilon_LISA_SNR"] = float(self.epsilon_LISA_SNR)

            if self.thresholds is not None:
                f.create_dataset("thresholds", data=self.thresholds)
            if self.snr_distances_gpc is not None:
                f.create_dataset("snr_distances_gpc", data=self.snr_distances_gpc)

            f.create_dataset("full_modes_reference", data=self.full_modes_ref,
                             compression="gzip", chunks=True)

            for k in self.psd_keys:
                f.create_dataset(f"union_mask_{k}", data=self.union_mask[k],
                                 compression="gzip", chunks=True)
                if self.save_running and self.running[k]:
                    f.create_dataset(f"running_counts_{k}",
                                     data=np.asarray(self.running[k]).T,  # (nt_k, n_chunk)
                                     compression="gzip", chunks=True)

            ps = f.create_group("per_sample")
            for name, vals in self.scalars.items():
                ps.create_dataset(name, data=np.asarray(vals),
                                  compression="gzip", chunks=True)
            for k in self.psd_keys:
                ps.create_dataset(f"selected_mode_number_{k}",
                                  data=np.asarray(self.mode_numbers[k]),
                                  compression="gzip", chunks=True)
                if self.save_masks:
                    flat = (np.concatenate(self.sel_indices[k]) if self.sel_indices[k]
                            else np.empty(0, dtype=np.int32))
                    ps.create_dataset(f"selected_mode_indices_{k}", data=flat,
                                      compression="gzip", chunks=True)
        return True

# -----------------------------

### Class to write WORKER-AGGREGATED results from the parallel parameter sweep.
# => This stores the reduced products of an entire sweep: a global union mode-mask per PSD curve
#    (union of selected modes across all samples), compact per-sample scalar
#    datasets, and per-worker convergence curves. It is written ONCE by the parent
#    process after the multiprocessing pool has combined all worker outputs, so it
#    is NOT concurrency-safe by itself and is not meant to be (see parameter_sweep.py).
class AggregateSaver:
    """
    Writer for the aggregated output of a parallel parameter sweep.
    """

    def __init__(self, file_path):
        self.file_path = os.path.abspath(file_path)
        dir_name = os.path.dirname(self.file_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)

    def initialise_file(
        self,
        author,
        description,
        thresholds,
        psd_curves,
        parameter_labels,
        full_modes_reference,
        snr_distances_gpc=None,
        T_maximum_yr=None,
        epsilon_LISA_SNR=None,
        extra_attrs=None,
    ):
        """Create the file and write global metadata and reference datasets."""
        with h5py.File(self.file_path, "w") as f:
            f.attrs["author"] = author
            f.attrs["created_at"] = datetime.datetime.now().isoformat()
            f.attrs["description"] = description
            f.attrs["parameter_labels"] = list(parameter_labels)
            f.attrs["PSD_curves"] = list(psd_curves)
            if T_maximum_yr is not None:
                f.attrs["T_maximum_yr"] = float(T_maximum_yr)
            if epsilon_LISA_SNR is not None:
                f.attrs["epsilon_LISA_SNR"] = float(epsilon_LISA_SNR)

            if extra_attrs:
                for key, val in extra_attrs.items():
                    f.attrs[key] = val

            if thresholds is not None:
                f.create_dataset("thresholds", data=np.asarray(thresholds))
            if snr_distances_gpc is not None:
                f.create_dataset("snr_distances_gpc", data=np.asarray(snr_distances_gpc))

            f.create_dataset(
                "full_modes_reference",
                data=np.asarray(full_modes_reference),
                compression="gzip", chunks=True,
            )

    def save_section(
        self,
        section_name,
        n_samples,
        scalars,
        mode_numbers,
        union_masks,
        running_per_worker=None,
        running_global=None,
        sample_mask_indices=None,
        worker_offsets=None,
    ):
        """Write one section's aggregated results."""
        with h5py.File(self.file_path, "a") as f:
            g = f.create_group(section_name)
            g.attrs["n_samples"] = int(n_samples)

            for psd_key, mask in union_masks.items():
                g.create_dataset(
                    f"union_mask_{psd_key}",
                    data=np.asarray(mask),
                    compression="gzip",
                    chunks=True,
                )

            if running_per_worker is not None:
                for psd_key, curve in running_per_worker.items():
                    g.create_dataset(
                        f"running_counts_per_worker_{psd_key}",
                        data=np.asarray(curve),
                        compression="gzip",
                        chunks=True,
                    )
            if running_global is not None:
                for psd_key, curve in running_global.items():
                    g.create_dataset(
                        f"running_counts_global_{psd_key}",
                        data=np.asarray(curve),
                        compression="gzip",
                        chunks=True,
                    )
            if worker_offsets is not None:
                g.create_dataset("worker_offsets", data=np.asarray(worker_offsets))

            ps = g.create_group("per_sample")
            for key, arr in scalars.items():
                ps.create_dataset(
                    key,
                    data=np.asarray(arr),
                    compression="gzip",
                    chunks=True,
                )
            for psd_key, arr in mode_numbers.items():
                ps.create_dataset(
                    f"selected_mode_number_{psd_key}",
                    data=np.asarray(arr),
                    compression="gzip",
                    chunks=True,
                )
            if sample_mask_indices is not None:
                for psd_key, arr in sample_mask_indices.items():
                    ps.create_dataset(
                        f"selected_mode_indices_{psd_key}",
                        data=np.asarray(arr),
                        compression="gzip",
                        chunks=True,
                    )

    def merge_shards(
        self,
        shard_paths,
        author,
        description,
        parameter_labels,
        extra_attrs=None,
    ):
        """
        Merge per-worker SweepAggregator shard files into the final output file.
        """
        by_section = {}
        thresholds = snr_distances_gpc = psd_keys = full_modes = None
        T_maximum_yr = epsilon_LISA_SNR = None
        save_running = save_masks = None

        for path in shard_paths:
            with h5py.File(path, "r") as f:
                sec = f.attrs["section"]
                if isinstance(sec, bytes):
                    sec = sec.decode()
                by_section.setdefault(sec, []).append(path)
                if full_modes is None:
                    thresholds = f["thresholds"][:] if "thresholds" in f else None
                    snr_distances_gpc = f["snr_distances_gpc"][:] if "snr_distances_gpc" in f else None
                    T_maximum_yr = f.attrs.get("T_maximum_yr", None)
                    epsilon_LISA_SNR = f.attrs.get("epsilon_LISA_SNR", None)
                    psd_keys = [
                        k.decode() if isinstance(k, bytes) else k
                        for k in f.attrs["psd_keys"]
                    ]
                    full_modes = f["full_modes_reference"][:]
                    save_running = bool(f.attrs["save_running"])
                    save_masks = bool(f.attrs.get("save_masks", False))

        if full_modes is None:
            return {}

        self.initialise_file(
            author=author,
            description=description,
            thresholds=thresholds,
            psd_curves=psd_keys,
            parameter_labels=parameter_labels,
            full_modes_reference=full_modes,
            snr_distances_gpc=snr_distances_gpc,
            T_maximum_yr=T_maximum_yr,
            epsilon_LISA_SNR=epsilon_LISA_SNR,
            extra_attrs=extra_attrs,
        )

        num_modes = full_modes.shape[0]
        summary = {}

        def _is_scalar(name):
            return not (name.startswith("selected_mode_number_")
                        or name.startswith("selected_mode_indices_"))

        for sec, paths in by_section.items():
            # Determine dynamic threshold lengths per key (nt_k) from the first shard
            nt_k_map = {}
            with h5py.File(paths[0], "r") as f:
                for k in psd_keys:
                    nt_k_map[k] = f[f"union_mask_{k}"].shape[0]

            union_masks = {k: np.zeros((nt_k_map[k], num_modes), dtype=bool) for k in psd_keys}
            scalar_acc = None
            mode_acc = {k: [] for k in psd_keys}
            run_acc = {k: [] for k in psd_keys} if save_running else None
            sel_acc = {k: [] for k in psd_keys} if save_masks else None

            # Replay state per key with key-specific leading dimension nt_k_map[k]
            g_union = ({k: np.zeros((nt_k_map[k], num_modes), dtype=bool) for k in psd_keys}
                       if save_masks else None)
            g_count = ({k: np.zeros(nt_k_map[k], dtype=np.int64) for k in psd_keys}
                       if save_masks else None)
            g_curve = {k: [] for k in psd_keys} if save_masks else None
            offsets = [0]
            n_tot = 0
            n_fail = 0

            for path in paths:
                with h5py.File(path, "r") as f:
                    n_ok = int(f.attrs["n_ok"])
                    n_fail += int(f.attrs["n_fail"])
                    n_tot += n_ok
                    ps = f["per_sample"]

                    for k in psd_keys:
                        nt_k = nt_k_map[k]
                        union_masks[k] |= f[f"union_mask_{k}"][:]
                        counts_k = ps[f"selected_mode_number_{k}"][:]  # (n_ok, nt_k)
                        mode_acc[k].append(counts_k)
                        if save_running and f"running_counts_{k}" in f:
                            run_acc[k].append(f[f"running_counts_{k}"][:])

                        if save_masks:
                            idx_k = ps[f"selected_mode_indices_{k}"][:]
                            sel_acc[k].append(idx_k)
                            # Replay this shard's samples into global union
                            um, cnt = g_union[k], g_count[k]
                            ptr = 0
                            for i in range(counts_k.shape[0]):
                                for t in range(nt_k):
                                    c = int(counts_k[i, t])
                                    if c:
                                        idx = idx_k[ptr:ptr + c]
                                        newly = idx[~um[t, idx]]
                                        if newly.size:
                                            um[t, newly] = True
                                            cnt[t] += newly.size
                                        ptr += c
                                g_curve[k].append(cnt.copy())

                    cur = {n: ps[n][:] for n in ps.keys() if _is_scalar(n)}
                    if scalar_acc is None:
                        scalar_acc = {n: [v] for n, v in cur.items()}
                    else:
                        for n, v in cur.items():
                            scalar_acc[n].append(v)
                    offsets.append(offsets[-1] + n_ok)

            scalars_final = {n: np.concatenate(v) for n, v in scalar_acc.items()}
            mode_final = {k: np.concatenate(v) for k, v in mode_acc.items() if v}
            run_pw_final = None
            if save_running:
                run_pw_final = {k: np.concatenate(v, axis=1) for k, v in run_acc.items() if v}
            run_global_final = sel_final = None
            if save_masks:
                run_global_final = {k: np.asarray(g_curve[k]).T for k in psd_keys if g_curve[k]}
                sel_final = {k: np.concatenate(v) for k, v in sel_acc.items() if v}

            self.save_section(
                section_name=sec,
                n_samples=n_tot,
                scalars=scalars_final,
                mode_numbers=mode_final,
                union_masks=union_masks,
                running_per_worker=run_pw_final,
                running_global=run_global_final,
                sample_mask_indices=sel_final,
                worker_offsets=np.asarray(offsets),
            )
            summary[sec] = {"n_ok": n_tot, "n_fail": n_fail}

        return summary
