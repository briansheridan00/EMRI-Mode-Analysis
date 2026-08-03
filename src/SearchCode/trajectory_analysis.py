### === Trajectory generation, analysis, and mode selection functions ===

from pathlib import Path
import tomllib  
import os
import sys 
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Add PROJECT_ROOT to sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT)) 

# Import Few and print versions and locations. 
import few
print(rf"Few version: {few.__version__}")
print(rf"Few module location: {few.__file__}")  

from few.utils.modeselector import ModeSelector

from src.imports_file import * 

from few.utils.constants import GM_SUN
from few.utils.constants import PARSEC
from few.utils.constants import SPEED_OF_LIGHT 


### For a parameter combination, 
# 1) generate a trajectory, 
# 2) extract the integrated powers,
# 3) output relevant info and mode selection in a dictionary format,
# 4) analyse that info to create refined analysis info. 



# Customised function to extract amplitudes from a trajectory. 
def amplitudes_custom(a, p, e, xI, theta, phi, amplitude_module, harmonics_module): 
    xp = np
    teuk_amps = amplitude_module(a, p, e, xI) 
    ylm_vals = harmonics_module(amplitude_module.unique_l, amplitude_module.unique_m, theta, phi)[amplitude_module.inverse_lm]

    m0mask = amplitude_module.m_arr_no_mask != 0 
    num_m0 = len(xp.arange(len(m0mask))[~m0mask]) 
    num_m_1_up = len(xp.arange(len(m0mask))[m0mask]) 
    keep_modes = xp.arange(teuk_amps.shape[1])
    temp2 = keep_modes * (keep_modes < num_m0) + (keep_modes + num_m_1_up) * (keep_modes >= num_m0)
    ylmkeep = xp.concatenate([keep_modes, temp2])
    ylms_out = ylm_vals[ylmkeep]
    
    modes_stacked = xp.array([
        amplitude_module.l_arr_no_mask, 
        amplitude_module.m_arr_no_mask, 
        amplitude_module.k_arr_no_mask, 
        amplitude_module.n_arr_no_mask
        ]).T

    out_tuple = ( teuk_amps, ylms_out, modes_stacked ) 

    return out_tuple 



# Function to return integrated powers over trajectory for each mode. 
def integrated_powers(
    data, # Data is of format: ( teukolsky_amplitudes, spherical_harmonic_ylms, modes_array )  
    t, 
    f_phi=None, f_theta=None, f_r=None, sensitivity_fn=None, 
    aggregate=True,
): 
    teuk, ylms, modes = data # Assume data is a tuple 
    ls, ms, ks, ns = modes.T
    xp = np 

    num_modes = teuk.shape[1]
    m0mask = ms != 0  # mask for non-zero m 

    power_pos = xp.abs(teuk * ylms[:num_modes][None, :])**2 

    teuk_m0 = teuk[:, m0mask]
    ylms_neg = ylms[num_modes:][None, m0mask]
    power_neg = xp.abs(xp.conj(teuk_m0) * ylms_neg)**2 

    if sensitivity_fn is not None:
        if f_phi is None or f_theta is None or f_r is None:
            raise ValueError("Frequencies must be provided when sensitivity_fn is used")
        mode_freqs = xp.abs(
            f_phi[:, None] * ms[None, :]
            + f_theta[:, None] * ks[None, :]
            + f_r[:, None] * ns[None, :]
        )
        mode_psds = sensitivity_fn(mode_freqs.flatten()).reshape(mode_freqs.shape)
        power_pos /= mode_psds
        power_neg /= mode_psds[:, m0mask]

    node_times = xp.diff(t)
    snr2_pos = (power_pos[:-1] * node_times[:, None]).sum(axis=0)
    snr2_neg = xp.zeros_like(snr2_pos)
    snr2_neg[m0mask] = (power_neg[:-1] * node_times[:, None]).sum(axis=0)

    if aggregate:
        snr2 = snr2_pos.copy()
        snr2[m0mask] += snr2_neg[m0mask]
        corresponding_modes = xp.stack([ls, ms, ks, ns], axis=1)
    else:
        snr2 = xp.concatenate([snr2_pos, snr2_neg[m0mask]]) 
        modes_pos = xp.stack([ls, ms, ks, ns], axis=1)
        modes_neg = xp.stack([ls[m0mask], -ms[m0mask], -ks[m0mask], -ns[m0mask]], axis=1)
        corresponding_modes = xp.vstack([modes_pos, modes_neg]) 

    return snr2, corresponding_modes 



# Function to output integrated powers from trajectory given an inputted parameter combination. 
def parameters_to_powers(
    a, e0, p0, theta, m1, m2, # Should pass array of: *[a, e0, p0, theta, m1, m2]. 
    trajectory_module, 
    amplitude_generator, 
    harmonics_generator, 
    phi = np.pi/2.0, 
    xI0 = 1.0, 
    PSD_curve = "flat",       # Options: "flat" or "LISA". 
    sensitivity_function = None, 
    T_duration_pad = 10.0,    # Define long inspiral duration to pad values to reach merger (given arbitrary p0).     
    amplitudes_gen_method = "custom", # Options are: "custom", or "mode_selector_amps"
    amplitudes_gen_mode_selector_module = None, # Instantiate with: ModeSelector(amp_module, ylm_generator=ylm_gen, force_backend="cpu") 
    aggregate_bool = True, 
    verbose = False, 
): 
    xp = np 
    # Trajectory evaluation 
    traj_pars = [m1, m2, a, p0, e0, xI0] 
    t, p, e, xI, Phi_phi, Phi_theta, Phi_r = trajectory_module(*traj_pars, T=T_duration_pad) 
    traj_inspiral_time_seconds = ( t[-1] - t[0] ) 
    if verbose: 
        traj_inspiral_time_days = traj_inspiral_time_seconds / (60 * 60 * 24) 
        traj_inspiral_time_years = traj_inspiral_time_seconds / (60 * 60 * 24 * 365.25)  
        print(f"\nTraj. duration: {traj_inspiral_time_years} yr, \n"
              +f"-> equivalently  {traj_inspiral_time_days} days, \n"
              +f"-> equivalently  {traj_inspiral_time_seconds} seconds. \n" 
              ) 
        
    valid_methods = {"custom", "mode_selector_amps"}
    if amplitudes_gen_method not in valid_methods:
        raise ValueError(f"Invalid amplitudes_method '{amplitudes_gen_method}'. Expected one of {valid_methods}")   

    if amplitudes_gen_method == "mode_selector_amps" and amplitudes_gen_mode_selector_module is None: 
        raise ValueError(
            f"No instantiated mode selector module provided. Please pass instantiated version using: \n"
            +f"mode_selector_module = ModeSelector(amp_module, ylm_generator=ylm_gen, force_backend='cpu') \n" 
            +f"or similar.\n" 
            ) 

    # Amplitude and harmonic evaluation 
    if amplitudes_gen_method == "mode_selector_amps":  
        (teuk_amps, ylms_out, lmodes_all, mmodes_all, kmodes_all, nmodes_all) = amplitudes_gen_mode_selector_module(
            t, a, p, e, xI, 
            theta, phi, 
            mode_selection="all"
            ) 
        modes_stacked = xp.array([ lmodes_all, mmodes_all, kmodes_all, nmodes_all, ]).T 
    elif amplitudes_gen_method == "custom":        
        teuk_amps, ylms_out, modes_stacked = amplitudes_custom(
            a, p, e, xI, theta, phi, amplitude_generator, harmonics_generator
            ) 
    else:
        raise ValueError(f"Amplitude generation method not recognised") 

    # Integrated power evaluation 
    power_input_data = ( teuk_amps, ylms_out, modes_stacked ) 
    if verbose == True: 
        print(f"Amplitude module contains {np.shape(modes_stacked)[0]} modes")

    # Check for accepted PSD curve weightings. 
    accepted_PSD_curve_options = {"flat", "LISA"}
    if PSD_curve not in accepted_PSD_curve_options: 
        raise ValueError(f"PSD_curve option not recognised. Please choose from {accepted_PSD_curve_options}.")

    if verbose == True: 
        print(f"\nGenerating powers with {PSD_curve} PSD curve ...") 

    # Produce noise weighted power arrays. 
    if PSD_curve == "LISA":
        if sensitivity_function:
            # Frequencies 
            freqs = ( trajectory_module.inspiral_generator.eval_integrator_derivative_spline(
                t, order=1
                )[:, 3:6] / (2 * xp.pi) ) 
            online_args = dict( 
                f_phi=freqs[:, 0], 
                f_theta=freqs[:, 1], 
                f_r=freqs[:, 2],
                )  
            output_powers, output_modes = integrated_powers(
                power_input_data, t, 
                f_phi = online_args["f_phi"], 
                f_theta = online_args["f_theta"], 
                f_r = online_args["f_r"], 
                sensitivity_fn = sensitivity_function, 
                aggregate = aggregate_bool,
                )
        else: 
            raise ValueError(f"No sensitivity function provided") 
        return output_powers, output_modes, traj_inspiral_time_seconds 
        
    elif PSD_curve == "flat": 
        output_powers, output_modes = integrated_powers(power_input_data, t, aggregate=aggregate_bool, ) 
        return output_powers, output_modes, traj_inspiral_time_seconds 



# Given an array of powers, an array of modes, and a threshold value; extract selected modes. 
# Note: 
# => If a single threshold is passed, returns 1D array. 
# => If a list of thresholds is passed, returns a multidimensional array. 
def mode_selector_th(
    powers,
    full_modes,
    selection_mode="snr",    # Options: "snr", "power", "both"
    power_thresholds=1e-5,   # Single float or array of epsilon values    
    snr_thresholds=1e-6,     # Single float or array of eta values (e.g. [1e-6, 1e-5])
    snr_distance_gpc=1.0,
    m2_mass=10.0,
    min_snr_floor=0.0,       # Absolute hard floor for per-mode SNR
    filter_strategy="detectability",  # Used only if mode="both": "detectability" or "waveform_accuracy"
):
    """Select gravitational wave modes based on SNR filtering, cumulative power thresholding, or both.

    Parameters
    ----------
    powers : array-like
        1D array of unscaled mode powers from FEW generator.
    full_modes : array-like
        2D array of shape (N, 4) containing (l, m, n, k) mode indices.
    selection_mode : str, optional
        Filtering approach:
        - "snr": Pure SNR filtering based on `snr_thresholds` (eta).
        - "power": Pure cumulative power accumulation based on `power_thresholds` (epsilon).
        - "both": Combined SNR and power filtering using `filter_strategy`.
    snr_thresholds : float or array-like, optional
        Fractional SNR limit eta. Cutoff per mode is total_SNR * sqrt(2 * eta).
    power_thresholds : float or array-like, optional
        Cumulative power fraction threshold epsilon.
    snr_distance_gpc : float, optional
        LISA source luminosity distance in Gpc.
    m2_mass : float, optional
        Secondary object mass in solar masses.
    min_snr_floor : float, optional
        Absolute minimum per-mode SNR cutoff floor.
    filter_strategy : str, optional
        Execution order when mode="both":
        - "detectability": Filter modes by SNR cutoff first, then apply cumulative power threshold.
        - "waveform_accuracy": Accumulate power against full signal first, then apply SNR cutoff.

    Returns
    -------
    mask : ndarray (bool)
        1D boolean mask if a single threshold was provided, or 2D array of shape (num_thresholds, N).
    """
    xp = np
    powers = xp.asarray(powers, dtype=float)
    full_modes = xp.asarray(full_modes)

    valid_selection_modes = ("snr", "power", "both")
    if selection_mode not in valid_selection_modes:
        raise ValueError(
            f"mode must be one of {valid_selection_modes}, got '{selection_mode}'"
        )

    valid_strategies = ("detectability", "waveform_accuracy")
    if filter_strategy not in valid_strategies:
        raise ValueError(
            f"filter_strategy must be one of {valid_strategies}, got"
            f" '{filter_strategy}'"
        )

    if powers.ndim != 1:
        raise ValueError(f"powers must be a 1D array, got shape {powers.shape}")
    if full_modes.ndim != 2 or full_modes.shape[1] != 4:
        raise ValueError(
            "full_modes must be a 2D array of shape (N, 4), got shape"
            f" {full_modes.shape}"
        )
    if len(powers) != len(full_modes):
        raise ValueError(
            f"Length mismatch: powers ({len(powers)}) must match full_modes"
            f" ({len(full_modes)})"
        )

    # Format threshold arrays
    snr_thresh_arr = xp.atleast_1d(xp.asarray(snr_thresholds, dtype=float))
    power_thresh_arr = xp.atleast_1d(xp.asarray(power_thresholds, dtype=float))

    # Validate non-finite or non-positive power values
    valid_mask = xp.isfinite(powers) & (powers >= 0)
    if not xp.any(valid_mask):
        num_t = (
            len(snr_thresh_arr)
            if selection_mode == "snr"
            else len(power_thresh_arr)
        )
        empty_mask = xp.zeros((num_t, len(full_modes)), dtype=bool)
        return (empty_mask.reshape(-1) if num_t == 1 else empty_mask)

    valid_indices = xp.where(valid_mask)[0]
    p_valid = powers[valid_indices]

    # Physical scaling factor for SNR calculation
    SNR_CONVERSION_1GPC = GM_SUN / (1e9 * PARSEC * (SPEED_OF_LIGHT**2))
    snr_valid = (
        xp.sqrt(p_valid)
        * m2_mass
        * SNR_CONVERSION_1GPC
        * (1.0 / snr_distance_gpc)
    )

    # Calculate total full SNR
    total_power_full = xp.sum(p_valid)
    if total_power_full <= 0:
        num_t = (
            len(snr_thresh_arr)
            if selection_mode == "snr"
            else len(power_thresh_arr)
        )
        empty_mask = xp.zeros((num_t, len(full_modes)), dtype=bool)
        return (empty_mask.reshape(-1) if num_t == 1 else empty_mask) 

    total_eff_snr = (
        xp.sqrt(total_power_full)
        * m2_mass
        * SNR_CONVERSION_1GPC
        * (1.0 / snr_distance_gpc)
    )

    # Map per-mode SNR back to original length
    snr_full = xp.zeros_like(powers)
    snr_full[valid_indices] = snr_valid

    # Method 1: SNR filtering
    if selection_mode == "snr":
        masks = xp.zeros((len(snr_thresh_arr), len(full_modes)), dtype=bool)
        for i, eta in enumerate(snr_thresh_arr):
            cutoff = max(
                total_eff_snr * xp.sqrt(2.0 * float(eta)), min_snr_floor
            )
            pass_idx = valid_indices[snr_valid >= cutoff]
            masks[i, pass_idx] = True

        output_mask = (
            masks.reshape(-1) if len(snr_thresh_arr) == 1 else masks
        )
        return output_mask

    # Method 2: Relative integrated power threhsolding 
    elif selection_mode == "power":
        masks = xp.zeros((len(power_thresh_arr), len(full_modes)), dtype=bool)

        sort_idx = xp.argsort(p_valid)[::-1]
        p_sorted = p_valid[sort_idx]
        original_sorted_indices = valid_indices[sort_idx]
        cum_power = xp.cumsum(p_sorted)

        for i, eps in enumerate(power_thresh_arr):
            target = total_power_full * ((1.0 - eps) ** 2)
            n_keep = xp.searchsorted(cum_power, target) + 1
            n_keep = min(n_keep, len(p_sorted))

            keep_indices = original_sorted_indices[:n_keep]
            masks[i, keep_indices] = True

        output_mask = (
            masks.reshape(-1) if len(power_thresh_arr) == 1 else masks
        )
        return output_mask


    # Method 3: Combined SNR filtering and relative integrated power thresholding 
    else:  # selection_mode == "both"
        # We loop over power_thresholds (epsilon) using the scalar/first snr_threshold (eta)
        eta = snr_thresh_arr[0]
        dynamic_snr_cutoff = max(
            total_eff_snr * xp.sqrt(2.0 * float(eta)), min_snr_floor
        )

        masks = xp.zeros((len(power_thresh_arr), len(full_modes)), dtype=bool)

        if filter_strategy == "detectability":
            snr_pass = snr_valid >= dynamic_snr_cutoff
            if not xp.any(snr_pass):
                output_mask = (
                    masks.reshape(-1)
                    if len(power_thresh_arr) == 1
                    else masks
                )
                return output_mask

            p_filtered = p_valid[snr_pass]
            indices_filtered = valid_indices[snr_pass]

            sort_idx = xp.argsort(p_filtered)[::-1]
            p_sorted = p_filtered[sort_idx]
            original_sorted_indices = indices_filtered[sort_idx]

            cum_power = xp.cumsum(p_sorted)
            sub_total_power = cum_power[-1]

            for i, eps in enumerate(power_thresh_arr):
                target = sub_total_power * ((1.0 - eps) ** 2)
                n_keep = xp.searchsorted(cum_power, target) + 1
                n_keep = min(n_keep, len(p_sorted))

                keep_indices = original_sorted_indices[:n_keep]
                masks[i, keep_indices] = True

        else:  # filter_strategy == "waveform_accuracy"
            sort_idx = xp.argsort(p_valid)[::-1]
            p_sorted = p_valid[sort_idx]
            snr_sorted = snr_valid[sort_idx]
            original_sorted_indices = valid_indices[sort_idx]

            cum_power = xp.cumsum(p_sorted)
            max_snr_keep = xp.searchsorted(
                -snr_sorted, -dynamic_snr_cutoff, side="right"
            )

            for i, eps in enumerate(power_thresh_arr):
                target = total_power_full * ((1.0 - eps) ** 2)
                n_keep = xp.searchsorted(cum_power, target) + 1
                n_keep_final = min(n_keep, max_snr_keep, len(p_sorted))

                keep_indices = original_sorted_indices[:n_keep_final]
                masks[i, keep_indices] = True

        output_mask = (
            masks.reshape(-1) if len(power_thresh_arr) == 1 else masks
        )
        return output_mask


### Function to provide full output information as dictionary from input parameters. 
def selection_from_parameters( 
    a, e0, p0, theta, m1, m2,     # Array of: *[a, p0, e0, theta, m1, m2] 
    trajectory_module,            # Inspiral trajectory generator
    amplitude_generator,          # Amplitude module
    harmonics_generator,          # Spherical harmonics module
    threshold_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], # Threshold list
    selection_mode = "both",      # Options: "snr", "power", or "both"
    power_thresholds = None,      # If None, defaults to threshold_list
    snr_thresholds = None,        # If None, defaults to threshold_list
    min_l_tail = 12,              # Toggle for min l to fit tail alpha decay
    phi = np.pi/2.0, xI0 = 1.0,   # Fixed parameters
    T_duration_pad = 10.0,        # Padding duration
    PSD_curve = "flat",           # Options: "flat", "LISA", or "all"     
    sensitivity_function = None,  # LISA PSD spline/interpolant
    amplitudes_gen_method = "custom", # Options are: "mode_selector_amps", or "custom". 
    amplitudes_gen_mode_selector_module = None,  # Mode selector module if "amplitudes_gen_method" == "mode_selector_amps".
    aggregate_bool = True,        # Combine positive/negative m modes
    include_refined_results = True, 
    target_Snr_dist = 1.0,        # Reference distance in Gpc
    verbose = False,              
): 
    """ 
    Execute FEW mode generation and mode selection with extended diagnostic tracking
    of Integrated Power Fractions and SNR2 tail distributions.
    """

    results_dictionary = dict() 

    if verbose:
        labels = ["a", "e0", "p0", "theta", "m1", "m2"]
        values = [a, e0, p0, theta, m1, m2]
        header_row = "".join(f"{lbl:<15}" for lbl in labels)
        value_row  = "".join(f"{val:<15.3f}" if isinstance(val, (int, float)) else f"{str(val):<15}" for val in values)
        print(
            f"\n============================================================================"
            f"\n=== Analysing parameter combination: === "
            f"\n{header_row}"
            f"\n{value_row}"
            f"\n============================================================================"
        )    

    results_dictionary["a"] = a 
    results_dictionary["e0"] = e0
    results_dictionary["p0"] = p0
    results_dictionary["theta"] = theta  
    results_dictionary["m1"] = m1 
    results_dictionary["m2"] = m2 
    results_dictionary["T_maximum_yr"] = T_duration_pad 
    results_dictionary["thresholds"] = threshold_list 
    results_dictionary["selection_mode"] = selection_mode

    # Default threshold assignments if specific ones are not provided
    p_thresh = threshold_list if power_thresholds is None else power_thresholds
    s_thresh = threshold_list if snr_thresholds is None else snr_thresholds

    psd_base_options = {"flat", "LISA"}
    accepted_PSD_curve_options = psd_base_options | {"all"}
    if PSD_curve not in accepted_PSD_curve_options: 
        raise ValueError(f"PSD_curve option not recognised. Choose from {accepted_PSD_curve_options}.")

    if PSD_curve in ("LISA", "all") and sensitivity_function is None: 
        if verbose:
            print("No sensitivity function detected. Importing default LISA curve data...")
        noise = np.genfromtxt(get_file_manager().get_file("LPA.txt"), names=True)
        f, PSD = (
            np.asarray(noise["f"], dtype=np.float64),
            np.asarray(noise["ASD"], dtype=np.float64) ** 2,
        )
        sensitivity_function = CubicSplineInterpolant(f, PSD) 

    # --- Mode Generation & Selection Execution ---
    psds_to_process = ["flat", "LISA"] if PSD_curve == "all" else [PSD_curve]

    for psd_opt in psds_to_process:
        powers_temp, modes_full_temp, inspiral_time_seconds_temp = parameters_to_powers(
            a, e0, p0, theta, m1, m2, 
            trajectory_module, amplitude_generator, harmonics_generator, 
            phi, xI0, psd_opt, sensitivity_function, T_duration_pad, 
            amplitudes_gen_method, amplitudes_gen_mode_selector_module, 
            aggregate_bool, verbose, 
        ) 

        # Enforce selection_mode rule: Flat PSD can only run 'power' selection
        actual_sel_mode = "power" if psd_opt == "flat" else selection_mode

        selected_modes_temp = mode_selector_th(
            powers_temp, 
            modes_full_temp, 
            selection_mode=actual_sel_mode,
            power_thresholds=p_thresh,
            snr_thresholds=s_thresh,
            snr_distance_gpc=target_Snr_dist,
            m2_mass=m2
        ) 

        results_dictionary["full_modes"] = modes_full_temp
        results_dictionary["powers_" + psd_opt] = powers_temp
        results_dictionary["selected_modes_" + psd_opt] = selected_modes_temp  
        results_dictionary["T_inspiral_sec"] = inspiral_time_seconds_temp 

        if verbose:
            print(f"[+] Powers calculated and mode selection completed for {psd_opt} PSD.")

    # --- Post-processing & Refined Tail Analysis ---
    if include_refined_results:
        SNR_CONVERSION_1GPC = GM_SUN / (1e9 * PARSEC * (SPEED_OF_LIGHT**2))

        for psd_option in psd_base_options:
            power_key = "powers_" + str(psd_option)
            if power_key not in results_dictionary:
                continue

            powers_arr = results_dictionary[power_key]
            full_modes = results_dictionary["full_modes"]
            unique_l = np.unique(full_modes[:, 0]).astype(int)
            max_l = int(np.max(unique_l))

            # --- a) Integrated Power Fraction Calculations ---
            total_power = np.sum(powers_arr)
            
            # Integrated power aggregated over each l-index
            power_l = np.array([np.sum(powers_arr[full_modes[:, 0] == l]) for l in unique_l])
            power_frac_l = power_l / total_power if total_power > 0 else np.zeros_like(power_l)
            
            # Max power of an individual mode at max_l (l=18)
            mask_max_l = (full_modes[:, 0] == max_l)
            max_power_mode_at_max_l = np.max(powers_arr[mask_max_l]) if np.any(mask_max_l) else 0.0
            max_power_frac_at_max_l = max_power_mode_at_max_l / total_power if total_power > 0 else 0.0

            # Tail decay fit for Power Fraction (min_l_tail to max_l)
            power_l_max_l = power_l[unique_l == max_l][0] if max_l in unique_l else 0.0
            tail_mask_p = (unique_l >= min_l_tail) & (unique_l <= max_l) & (power_l > 0)
            
            if np.sum(tail_mask_p) > 1:
                slope_p, _ = np.polyfit(unique_l[tail_mask_p], np.log(power_l[tail_mask_p]), 1)
                alpha_power = -slope_p
            else:
                alpha_power = np.nan

            # Power estimates for l=19 and l > max_l tail
            if not np.isnan(alpha_power) and alpha_power > 0:
                power_est_l19 = power_l_max_l * np.exp(-alpha_power)
                r_p = np.exp(-alpha_power)
                power_est_tail = power_l_max_l * (r_p / (1.0 - r_p))
            else:
                power_est_l19 = 0.0
                power_est_tail = 0.0

            power_frac_est_l19 = power_est_l19 / total_power if total_power > 0 else 0.0
            power_frac_est_tail = power_est_tail / total_power if total_power > 0 else 0.0
            
            # Estimate missing missing power (sub-threshold dropped modes inside l<=max_l + l>max_l tail)
            sel_key = "selected_modes_" + str(psd_option)
            if sel_key in results_dictionary:
                # Use first threshold mask for representative missing power evaluation
                sel_mask = results_dictionary[sel_key]
                first_mask = sel_mask[0] if sel_mask.ndim > 1 else sel_mask
                dropped_calc_power = np.sum(powers_arr[~first_mask])
            else:
                dropped_calc_power = 0.0

            total_missing_power = dropped_calc_power + power_est_tail
            total_missing_power_frac = total_missing_power / total_power if total_power > 0 else 0.0
            mismatch_from_power = 0.5 * total_missing_power_frac

            # Store Power Results in Dictionary
            results_dictionary[f"power_frac_per_l_{psd_option}"] = power_frac_l
            results_dictionary[f"power_alpha_decay_{psd_option}"] = alpha_power
            results_dictionary[f"power_frac_max_at_max_l_{psd_option}"] = max_power_frac_at_max_l
            results_dictionary[f"power_frac_est_l19_{psd_option}"] = power_frac_est_l19
            results_dictionary[f"power_frac_est_tail_{psd_option}"] = power_frac_est_tail
            results_dictionary[f"power_frac_missing_total_{psd_option}"] = total_missing_power_frac
            results_dictionary[f"mismatch_est_from_power_{psd_option}"] = mismatch_from_power

            # --- b) SNR2 (Squared SNR) Calculations (LISA PSD Only) ---
            if psd_option == "LISA":
                snr_arr = (
                    np.sqrt(powers_arr)
                    * m2
                    * SNR_CONVERSION_1GPC
                    * (1.0 / target_Snr_dist)
                )
                snr2_arr = snr_arr**2
                total_snr2 = np.sum(snr2_arr)

                # Store effective LISA SNR
                results_dictionary["effective_LISA_SNR_distance_Gpc"] = target_Snr_dist
                results_dictionary["effective_LISA_SNR_value"] = np.sqrt(total_snr2)

                # SNR2 aggregated over each l-index
                snr2_l = np.array([np.sum(snr2_arr[full_modes[:, 0] == l]) for l in unique_l])
                
                # Max SNR2 of an individual mode at max_l
                max_snr2_at_max_l = np.max(snr2_arr[mask_max_l]) if np.any(mask_max_l) else 0.0

                # Tail decay fit for SNR2
                snr2_l_max_l = snr2_l[unique_l == max_l][0] if max_l in unique_l else 0.0
                tail_mask_snr = (unique_l >= min_l_tail) & (unique_l <= max_l) & (snr2_l > 0)

                if np.sum(tail_mask_snr) > 1:
                    slope_s, _ = np.polyfit(unique_l[tail_mask_snr], np.log(snr2_l[tail_mask_snr]), 1)
                    alpha_snr2 = -slope_s
                else:
                    alpha_snr2 = np.nan

                # SNR2 estimates for l=19 and l > max_l tail
                if not np.isnan(alpha_snr2) and alpha_snr2 > 0:
                    snr2_est_l19 = snr2_l_max_l * np.exp(-alpha_snr2)
                    r_s = np.exp(-alpha_snr2)
                    snr2_est_tail = snr2_l_max_l * (r_s / (1.0 - r_s))
                else:
                    snr2_est_l19 = 0.0
                    snr2_est_tail = 0.0

                # Calculate dropped SNR2 from calculated modes below threshold
                if sel_key in results_dictionary:
                    sel_mask = results_dictionary[sel_key]
                    first_mask = sel_mask[0] if sel_mask.ndim > 1 else sel_mask
                    dropped_calc_snr2 = np.sum(snr2_arr[~first_mask])
                else:
                    dropped_calc_snr2 = 0.0

                total_missing_snr2 = dropped_calc_snr2 + snr2_est_tail
                mismatch_from_snr2 = 0.5 * (total_missing_snr2 / total_snr2) if total_snr2 > 0 else 0.0

                # Store SNR2 Results in Dictionary
                results_dictionary["snr2_per_l_LISA"] = snr2_l
                results_dictionary["snr2_alpha_decay_LISA"] = alpha_snr2
                results_dictionary["snr2_max_at_max_l_LISA"] = max_snr2_at_max_l
                results_dictionary["snr2_est_l19_LISA"] = snr2_est_l19
                results_dictionary["snr2_est_tail_LISA"] = snr2_est_tail
                results_dictionary["snr2_missing_total_LISA"] = total_missing_snr2
                results_dictionary["mismatch_est_from_snr2_LISA"] = mismatch_from_snr2

            # Cardinality tracker per threshold
            if sel_key in results_dictionary:
                sel_mask = results_dictionary[sel_key]
                if sel_mask.ndim == 1:
                    retained_arr = np.array([np.sum(sel_mask)])
                else:
                    retained_arr = np.array([np.sum(m) for m in sel_mask])
                results_dictionary["selected_mode_number_" + str(psd_option)] = retained_arr

                if verbose:
                    print(f"\n=> Retained modes count for {psd_option} PSD:")
                    for idx, num_retained in enumerate(retained_arr):
                        th_val = p_thresh[idx] if len(p_thresh) > idx else p_thresh[0]
                        print(f"   -> Threshold {th_val}: {num_retained} retained modes.")

    return results_dictionary 
