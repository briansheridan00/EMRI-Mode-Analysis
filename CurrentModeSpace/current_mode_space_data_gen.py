### === Current mode space: data generation ===
# Functions to generate the data used to analyse the current FEW (KerrEccEq) mode space.
#
# Two HDF5 files are produced, each storing the (non-PSD) time-integrated power of every
# mode for every run, together with the full mode list "all_modes" ([l, m, k, n] rows):
#   * generate_parameter_sweeps(): sweeps over spin (a) and eccentricity (e0) about a
#     baseline point (one parameter varied at a time).
#   * generate_random_samples(): random (a, e0, dp0, theta) samples.
#
# The FEW modules (trajectory, amplitudes, mode selector) are only needed if some data has
# to be (re)generated; set them up with load_few_modules().

from datetime import datetime

import h5py
import numpy as np

import few
from few.amplitude.ampinterp2d import AmpInterpKerrEccEq
from few.trajectory.inspiral import EMRIInspiral
from few.trajectory.ode.flux import KerrEccEqFlux
from few.utils.geodesic import get_separatrix
from few.utils.modeselector import ModeSelector
from few.utils.ylm import GetYlms


def load_few_modules(log_level="info", amplitude_file=None):
    """Set up the FEW trajectory and all-mode selector.
    amplitude_file: FEW amplitude data file (None -> FEW's default for AmpInterpKerrEccEq).
    Returns (traj, mode_selector, all_modes), with all_modes the (N_modes, 4) [l, m, k, n] array."""
    # FEW configuration
    cfg_set = few.get_config_setter(reset=True)
    cfg_set.set_log_level(log_level)

    traj = EMRIInspiral(func=KerrEccEqFlux)
    amp_module = AmpInterpKerrEccEq(**({"filename": amplitude_file} if amplitude_file else {}))
    ylm_gen = GetYlms(lmax=np.max(amp_module.lmax))
    mode_selector = ModeSelector(amp_module, ylm_generator=ylm_gen, force_backend="cpu")
    all_modes = np.array([
        amp_module.l_arr_no_mask,
        amp_module.m_arr_no_mask,
        amp_module.k_arr_no_mask,
        amp_module.n_arr_no_mask,
    ]).T
    print(f"Shape of modes: {all_modes.shape}")
    return traj, mode_selector, all_modes


def power_eval_full(data, t, f_phi=None, f_theta=None, f_r=None, sensitivity_fn=None, aggregate=False):
    """Time-integrated mode powers, optionally PSD-weighted (i.e. SNR^2 per mode)."""
    teuk, ylms, ls, ms, ks, ns = data
    num_modes = teuk.shape[1]
    m0mask = ms != 0  # non-zero m modes (these also have a -m partner)

    # +m (and m=0) and -m powers
    power_pos = np.abs(teuk * ylms[:num_modes][None, :]) ** 2
    power_neg = np.abs(np.conj(teuk[:, m0mask]) * ylms[num_modes:][None, m0mask]) ** 2

    # Optional PSD weighting
    if sensitivity_fn is not None:
        if f_phi is None or f_theta is None or f_r is None:
            raise ValueError("Frequencies must be provided when sensitivity_fn is used")
        mode_freqs = np.abs(
            f_phi[:, None] * ms[None, :]
            + f_theta[:, None] * ks[None, :]
            + f_r[:, None] * ns[None, :]
        )
        mode_psds = sensitivity_fn(mode_freqs.flatten()).reshape(mode_freqs.shape)
        power_pos /= mode_psds
        power_neg /= mode_psds[:, m0mask]

    # Time integration
    dt = np.diff(t)
    snr2_pos = (power_pos[:-1] * dt[:, None]).sum(axis=0)
    snr2_neg = np.zeros_like(snr2_pos)
    snr2_neg[m0mask] = (power_neg[:-1] * dt[:, None]).sum(axis=0)

    if aggregate:
        # FEW-style: sum +/-m contributions
        snr2 = snr2_pos.copy()
        snr2[m0mask] += snr2_neg[m0mask]
        modes = np.stack([ls, ms, ks, ns], axis=1)
    else:
        # Keep +/-m separate for diagnostics
        modes_pos = np.stack([ls, ms, ks, ns], axis=1)
        modes_neg = np.stack([ls[m0mask], -ms[m0mask], -ks[m0mask], -ns[m0mask]], axis=1)
        snr2 = np.concatenate([snr2_pos, snr2_neg[m0mask]])
        modes = np.vstack([modes_pos, modes_neg])

    return snr2, modes


def integrated_powers_func(
    traj, mode_selector,
    a, e0, dp0, theta,
    m1=1e6, m2=10.0, xI0=1.0, phi=np.pi / 2.0,
    maximum_T=25.0,
    return_duration=False,
):
    """Run trajectory + all-mode selector and return the (non-PSD) time-integrated powers.
    p0 is set relative to the separatrix: p0 = p_sep + 0.05 + dp0.
    traj and mode_selector are the FEW modules returned by load_few_modules()."""
    p0 = get_separatrix(a, e0, xI0) + 0.05 + dp0
    t, p, e, x, Phi_phi, Phi_theta, Phi_r = traj(m1, m2, a, p0, e0, xI0, T=maximum_T)
    duration_yr = (t[-1] - t[0]) / (60 * 60 * 24 * 365.25)

    data_powers = mode_selector(t, a, p, e, x, theta, phi, mode_selection="all")
    powers, modes = power_eval_full(data_powers, t, aggregate=True)

    if return_duration:
        return powers, modes, duration_yr
    return powers, modes


def generate_parameter_sweeps(
    file_path, traj, mode_selector, all_modes, sweeps,
    base_a, base_e0, base_dp0, base_theta, base_m1, base_m2,
    xI0, phi, max_T,
):
    """Generate the a / e0 sweep data and save it to file_path (~40 s).
    Each sweep in `sweeps` ({"a_sweep": [...], "e0_sweep": [...]}) varies one of a, e0
    about the baseline parameters; all other parameters stay at their baseline values."""
    # Mode "x": create the file, raising an error if it already exists (never overwrite saved data)
    with h5py.File(file_path, "x") as f:
        f.attrs["author"] = "User"
        f.attrs["description"] = "Parameter sweeps over spin (a) and eccentricity (e0)"
        f.attrs["time_created"] = datetime.now().isoformat()
        f.create_dataset("all_modes", data=all_modes, compression="gzip")
        runs_grp = f.create_group("runs")
        next_run_id = 0

        for sweep_tag, values in sweeps.items():
            print(f"--- {sweep_tag} ---")
            for idx, val in enumerate(values):
                a_val, e0_val = (val, base_e0) if sweep_tag == "a_sweep" else (base_a, val)
                params_array = np.array([a_val, e0_val, base_dp0, base_theta], dtype=np.float64)
                try:
                    powers_temp, modes_temp, t_duration = integrated_powers_func(
                        traj, mode_selector,
                        a_val, e0_val, base_dp0, base_theta,
                        m1=base_m1, m2=base_m2, xI0=xI0, phi=phi,
                        maximum_T=max_T, return_duration=True,
                    )
                except Exception as e:
                    print(f"WARNING: Skipping {params_array} due to {type(e).__name__}: {e}")
                    continue
                if not np.array_equal(modes_temp, all_modes):
                    print(f"WARNING: modes mismatch for {params_array}. Skipping.")
                    continue

                print(f"[{idx + 1}/{len(values)}] a = {a_val}, e0 = {e0_val} - T_yr = {t_duration}")
                run_grp = runs_grp.create_group(str(next_run_id))
                run_grp.attrs["params"] = params_array
                run_grp.attrs["sweep_tag"] = sweep_tag
                run_grp.attrs["m1"] = base_m1
                run_grp.attrs["m2"] = base_m2
                run_grp.create_dataset("powers", data=powers_temp, compression="gzip")
                next_run_id += 1
    print("All parameter sweeps finished and stored successfully.")


def generate_random_samples(
    file_path, traj, mode_selector, all_modes,
    a_range, e_range, dp_range, theta_range, num_samples,
    m1, m2, xI0, phi, max_T,
    seed=None,
):
    """Generate random (a, e0, dp0, theta) samples drawn from the given grids and save the
    powers of each run to file_path.
    NOTE: some samples in the saved file were hand-placed with specific values that were not
    recorded. A high number of samples over the ranges below should return the same result."""
    rng = np.random.default_rng(seed)
    samples = np.column_stack([
        rng.choice(a_range, size=num_samples),
        rng.choice(e_range, size=num_samples),
        rng.choice(dp_range, size=num_samples),
        rng.choice(theta_range, size=num_samples),
    ])
    samples = np.unique(samples, axis=0)  # drop repeated grid points

    # Mode "x": create the file, raising an error if it already exists (never overwrite saved data)
    with h5py.File(file_path, "x") as f:
        f.attrs["description"] = "Parameter sampling with saved powers"
        f.attrs["time_created"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.create_dataset("all_modes", data=all_modes, compression="gzip")
        runs_grp = f.create_group("runs")
        next_run_id = 0

        for p_idx, params_array in enumerate(samples):
            print(f"Processing idx: {p_idx}/{len(samples)}")
            try:
                powers_temp, modes_temp = integrated_powers_func(
                    traj, mode_selector,
                    *params_array, m1=m1, m2=m2, xI0=xI0, phi=phi, maximum_T=max_T
                )
            except Exception as e:
                print(f"WARNING: Skipping {params_array} due to {type(e).__name__}: {e}")
                continue
            if not np.array_equal(modes_temp, all_modes):
                print(f"WARNING: modes mismatch for {params_array}. Skipping.")
                continue

            run_grp = runs_grp.create_group(str(next_run_id))
            run_grp.attrs["params"] = params_array
            run_grp.create_dataset("powers", data=powers_temp)
            next_run_id += 1
