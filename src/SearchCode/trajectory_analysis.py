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
    # Note: "LISA_SNR" uses the same LISA noise-weighted powers as "LISA"; the two
    # differ only in the later selection step (mode_selector_th applies per-mode SNR
    # filtering instead of cumulative power thresholding).
    accepted_PSD_curve_options = {"flat", "LISA", "LISA_SNR"}
    if PSD_curve not in accepted_PSD_curve_options:
        raise ValueError(f"PSD_curve option not recognised. Please choose from {accepted_PSD_curve_options}.")

    if verbose == True:
        print(f"\nGenerating powers with {PSD_curve} PSD curve ...")

    # Produce noise weighted power arrays.
    if PSD_curve in ("LISA", "LISA_SNR"):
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


# Function to calculate required mismatch. 
def compute_indistinguishability_epsilon(total_snr2_1gpc, dist_gpc, num_params=5):
    """ Compute mismatch target epsilon and cap at 1.0. """ 
    total_snr2_1gpc = np.asarray(total_snr2_1gpc)
    dist_gpc = np.asarray(dist_gpc) 

    total_snr2_dist = total_snr2_1gpc / (dist_gpc ** 2)
    eps = num_params / (2.0 * total_snr2_dist)
    
    eps = np.minimum(1.0, eps)
    eps = np.where(total_snr2_1gpc <= 0, 1.0, eps)
    
    return float(eps) if eps.ndim == 0 else eps


# Given an array of powers, an array of modes, and a threshold value; extract selected modes. 
# Note: 
# => If a single threshold is passed, returns 1D array. 
# => If a list of thresholds is passed, returns a multidimensional array. 
def mode_selector_th(
    powers,
    full_modes,
    PSD_curve="flat",  # Options: "flat", "LISA", "LISA_SNR"
    power_thresholds=1e-5,  # Single float or array of epsilon values
    snr_distances=None,  # Single float/array of distances (Gpc), or None
    m1_mass=1e6,
    m2_mass=10.0,
    num_params=5,  # Default number of parameters
    min_snr_floor=0.0,
    output_cutoff_power=False,  # Toggle to output the power of the last selected mode
):
    """Select gravitational wave modes based on PSD_curve selection options:

    - "flat" or "LISA": Cumulative power accumulation using `power_thresholds`
      (epsilon).
    - "LISA_SNR": If `snr_distances` is provided, computes distance-dependent
      epsilon = num_params * distance^2 / (2 * SNR_total^2).
      If `snr_distances=None`, falls back to standard cumulative thresholding
      using `power_thresholds`.
    """
    xp = np
    powers = xp.asarray(powers, dtype=float)
    full_modes = xp.asarray(full_modes)

    valid_psd_curves = ("flat", "LISA", "LISA_SNR")
    if PSD_curve not in valid_psd_curves:
        raise ValueError(f"PSD_curve must be one of {valid_psd_curves}, got '{PSD_curve}'")

    if powers.ndim != 1:
        raise ValueError(f"powers must be a 1D array, got shape {powers.shape}")
    if full_modes.ndim != 2 or full_modes.shape[1] != 4:
        raise ValueError(f"full_modes must be a 2D array of shape (N, 4), got shape {full_modes.shape}")
    if len(powers) != len(full_modes):
        raise ValueError(f"Length mismatch: powers ({len(powers)}) must match full_modes ({len(full_modes)})")

    # Format threshold/distance arrays
    power_thresh_arr = xp.atleast_1d(xp.asarray(power_thresholds, dtype=float))

    # Helper function for cumulative power thresholding
    def _apply_cum_power_thresholds(
        p_valid_vals, valid_idxs, total_pow, eps_arr
    ):
        """Internal helper to apply relative cumulative power thresholding for an array
        of epsilon values.
        """
        out_masks = xp.zeros((len(eps_arr), len(full_modes)), dtype=bool)
        cutoff_powers = xp.zeros(len(eps_arr), dtype=float)

        sort_idx = xp.argsort(p_valid_vals)[::-1]
        p_sorted = p_valid_vals[sort_idx]
        original_sorted_indices = valid_idxs[sort_idx]
        cum_power = xp.cumsum(p_sorted)

        for i, eps in enumerate(eps_arr):
            target = total_pow * ((1.0 - float(eps)) ** 2)
            n_keep = xp.searchsorted(cum_power, target) + 1
            n_keep = min(n_keep, len(p_sorted))

            keep_indices = original_sorted_indices[:n_keep]
            out_masks[i, keep_indices] = True
            
            # Record the power of the last selected mode (at threshold)
            if n_keep > 0:
                cutoff_powers[i] = p_sorted[n_keep - 1]
            else:
                cutoff_powers[i] = 0.0

        return out_masks, cutoff_powers

    # Determine whether to use distances or threshold values
    use_distances = (PSD_curve == "LISA_SNR") and (snr_distances is not None)

    if use_distances:
        snr_dist_arr = xp.atleast_1d(xp.asarray(snr_distances, dtype=float))
        num_output_configs = len(snr_dist_arr)
    else:
        num_output_configs = len(power_thresh_arr)

    # Validate non-finite or non-positive power values
    valid_mask = xp.isfinite(powers) & (powers >= 0)
    if not xp.any(valid_mask) or xp.sum(powers[xp.where(valid_mask)[0]]) <= 0:
        empty_mask = xp.zeros((num_output_configs, len(full_modes)), dtype=bool)
        empty_cutoff = xp.zeros(num_output_configs, dtype=float)
        
        out_m = empty_mask.reshape(-1) if num_output_configs == 1 else empty_mask
        out_c = empty_cutoff[0] if num_output_configs == 1 else empty_cutoff
        
        return (out_m, out_c) if output_cutoff_power else out_m

    valid_indices = xp.where(valid_mask)[0]
    p_valid = powers[valid_indices]
    total_power_full = xp.sum(p_valid)

    # Standard Cumulative Power Thresholding ("flat", "LISA", or "LISA_SNR" without distances)
    if not use_distances:
        masks, cutoff_p = _apply_cum_power_thresholds(p_valid, valid_indices, total_power_full, power_thresh_arr)
    else:
        SNR_CONVERSION_1GPC = (m1_mass * m2_mass) / (m1_mass + m2_mass) * GM_SUN / (1e9 * PARSEC * (SPEED_OF_LIGHT**2))
        total_snr2_1gpc = ( total_power_full * (SNR_CONVERSION_1GPC ** 2) ) 

        eps_list = [
            compute_indistinguishability_epsilon(
                total_snr2_1gpc, 
                dist, 
                num_params)
            for dist in snr_dist_arr 
        ] 
        eps_arr = xp.asarray(eps_list, dtype=float)
        masks, cutoff_p = _apply_cum_power_thresholds(p_valid, valid_indices, total_power_full, eps_arr)

    # Format outputs based on scalar vs array inputs
    if num_output_configs == 1:
        res_masks = masks.reshape(-1)
        res_cutoff = cutoff_p[0]
    else:
        res_masks = masks
        res_cutoff = cutoff_p

    if output_cutoff_power:
        return res_masks, res_cutoff
    return res_masks


### Function to provide full output information as dictionary from input parameters. 
def selection_from_parameters(
    a, e0, p0, theta, m1, m2,  # Array of: *[a, e0, p0, theta, m1, m2]
    trajectory_module,  # Inspiral trajectory generator
    amplitude_generator,  # Amplitude module
    harmonics_generator,  # Spherical harmonics module
    threshold_list=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],  # Threshold list
    snr_distances=None,  # Distances in Gpc. If None, falls back to threshold_list in mode_selector_th
    num_params=5,  # Number of intrinsic/extrinsic parameters
    min_l_tail=12,  # Toggle for min l to fit tail alpha decay
    phi=np.pi / 2.0,
    xI0=1.0,  # Fixed parameters
    T_duration_pad=10.0,  # Padding duration
    PSD_curve="all",  # Options: "flat", "LISA", "LISA_SNR" or "all"
    sensitivity_function=None,  # LISA PSD spline/interpolant
    amplitudes_gen_method="custom",  # Options: "mode_selector_amps" or "custom"
    amplitudes_gen_mode_selector_module=None,
    aggregate_bool=True,  # Combine positive/negative m modes
    include_refined_results=True,
    verbose=False,
):
    """Execute FEW mode generation and mode selection with extended diagnostic

    tracking of Integrated Power Fractions and SNR calculations.
    """

    results_dictionary = dict()

    if verbose:
        labels = ["a", "e0", "p0", "theta", "m1", "m2"]
        values = [a, e0, p0, theta, m1, m2]
        header_row = "".join(f"{lbl:<15}" for lbl in labels)
        value_row = "".join(
            f"{val:<15.3f}"
            if isinstance(val, (int, float))
            else f"{str(val):<15}"
            for val in values
        )
        print(
            "\n============================================================================"
            "\n=== Analysing parameter combination: === "
            f"\n{header_row}"
            f"\n{value_row}"
            "\n============================================================================"
        )

    results_dictionary["a"] = a
    results_dictionary["e0"] = e0
    results_dictionary["p0"] = p0
    results_dictionary["theta"] = theta
    results_dictionary["m1"] = m1
    results_dictionary["m2"] = m2
    results_dictionary["T_maximum_yr"] = T_duration_pad
    results_dictionary["thresholds"] = threshold_list

    # Store distance array if provided
    if snr_distances is not None:
        snr_dist_arr = np.atleast_1d(np.asarray(snr_distances, dtype=float))
        results_dictionary["snr_distances_gpc"] = snr_dist_arr
    else:
        results_dictionary["snr_distances_gpc"] = None

    psd_base_options = {"flat", "LISA", "LISA_SNR"}
    accepted_PSD_curve_options = psd_base_options | {"all"}
    if PSD_curve not in accepted_PSD_curve_options:
        raise ValueError(
            "PSD_curve option not recognised. Choose from"
            f" {accepted_PSD_curve_options}."
        )

    if (PSD_curve in ("LISA", "LISA_SNR", "all") and sensitivity_function is None):
        if verbose:
            print("No sensitivity function detected. Importing default LISA curve data...")
        noise = np.genfromtxt(get_file_manager().get_file("LPA.txt"), names=True)
        f, PSD = (np.asarray(noise["f"], dtype=np.float64), np.asarray(noise["ASD"], dtype=np.float64) ** 2,)
        sensitivity_function = CubicSplineInterpolant(f, PSD)

    # --- Mode Generation & Selection Execution ---
    psds_to_process = (["flat", "LISA", "LISA_SNR"] if PSD_curve == "all" else [PSD_curve])

    for psd_opt in psds_to_process:
        ( powers_temp, modes_full_temp, inspiral_time_seconds_temp, ) = parameters_to_powers(
            a, e0, p0, theta, m1, m2,
            trajectory_module, amplitude_generator, harmonics_generator,
            phi, xI0, psd_opt,
            sensitivity_function, T_duration_pad,
            amplitudes_gen_method, amplitudes_gen_mode_selector_module, aggregate_bool, verbose,
        )

        selected_modes_temp, cutoff_powers_temp = mode_selector_th( 
            powers_temp,
            modes_full_temp,
            PSD_curve=psd_opt,
            power_thresholds=threshold_list,
            snr_distances=snr_distances,  # Passes None if not provided
            m1_mass=m1,
            m2_mass=m2,
            num_params=num_params,
            output_cutoff_power=True,
        )

        results_dictionary["full_modes"] = modes_full_temp
        results_dictionary["powers_" + psd_opt] = powers_temp
        results_dictionary["selected_modes_" + psd_opt] = selected_modes_temp
        results_dictionary["T_inspiral_sec"] = inspiral_time_seconds_temp
        results_dictionary["cutoff_powers_" + psd_opt] = cutoff_powers_temp  

        if verbose:
            print(f"[+] Powers calculated and mode selection completed for {psd_opt} PSD.")

    # --- Post-processing & Refined Tail Analysis ---
    if include_refined_results: 
        for psd_option in psds_to_process:
            power_key = "powers_" + str(psd_option)
            if power_key not in results_dictionary:
                continue

            powers_arr = results_dictionary[power_key]
            full_modes = results_dictionary["full_modes"]
            unique_l = np.unique(full_modes[:, 0]).astype(int)

            # Dynamically set max_l as the maximum l available in the modes array
            max_l = int(np.max(unique_l))

            # --- a) Integrated Power Fraction Calculations ---
            total_power = np.sum(powers_arr)

            # Integrated power aggregated over each l-index
            power_l = np.array([np.sum(powers_arr[full_modes[:, 0] == l]) for l in unique_l])

            # Fit exponential tail decay between min_l_tail and max_l
            power_l_max_l = (power_l[unique_l == max_l][0] if max_l in unique_l else 0.0)
            tail_mask_p = ((unique_l >= min_l_tail) & (unique_l <= max_l) & (power_l > 0))

            # Note: exponent must be from natural log powers (as opposed to log10) to estimate tail power. 
            if np.sum(tail_mask_p) > 1:
                slope_p, _ = np.polyfit(unique_l[tail_mask_p], np.log(power_l[tail_mask_p]), 1)
                alpha_power = -slope_p
            else:
                alpha_power = np.nan

            # Estimates for l > max_l tail.
            if not np.isnan(alpha_power) and alpha_power > 0:
                r_p = np.exp(-alpha_power)
                power_est_tail = power_l_max_l * (r_p / (1.0 - r_p))
            else:
                power_est_tail = 0.0

            # Integrated power of old modal range
            l_vals = full_modes[:, 0]
            n_vals = full_modes[:, 1]

            old_box_valid_mask = (l_vals <= 10) & (np.abs(n_vals) <= 55)
            old_box_unique_l = np.unique(l_vals[old_box_valid_mask]) 

            powers_filtered = powers_arr[old_box_valid_mask]
            l_filtered = l_vals[old_box_valid_mask]
            power_per_l_old_box = np.array([
                np.sum(powers_filtered[l_filtered == l]) 
                for l in old_box_unique_l
            ])

            # Store Power Results in Dictionary 
            results_dictionary[f"power_per_l_{psd_option}"] = power_l 
            results_dictionary[f"power_alpha_decay_{psd_option}"] = alpha_power 
            results_dictionary[f"power_estimate_tail_{psd_option}"] = power_est_tail
            results_dictionary[f"power_per_l_old_range_{psd_option}"] = power_per_l_old_box 

            # Max mode power per l results
            max_power_per_l = np.array( [np.max(powers_arr[full_modes[:, 0] == l_val]) for l_val in unique_l] )
            slope_max, _ = np.polyfit( unique_l[tail_mask_p], np.log(max_power_per_l[tail_mask_p]), 1 )
            alpha_max = -slope_max

            results_dictionary[f"power_per_l_{psd_option}_max_mode"] = max_power_per_l 
            results_dictionary[f"power_alpha_decay_{psd_option}_max_mode"] = alpha_max 


            # --- b) SNR Calculations Across Distances (if snr_distances is supplied) ---
            if psd_option in ("LISA", "LISA_SNR") and snr_distances is not None:
                SNR_CONVERSION_1GPC = (m1 * m2) / (m1 + m2) * GM_SUN / (1e9 * PARSEC * (SPEED_OF_LIGHT**2))
                dist_arr = results_dictionary["snr_distances_gpc"]
                total_snr2_1gpc = total_power * (SNR_CONVERSION_1GPC ** 2)

                # Save the calculated effective SNR values over distances (only perform once between LISA and LISA_SNR options).
                snr_key = "effective_snr_value_over_dists"
                # Check if key exists or not. 
                if snr_key not in results_dictionary:
                    total_snr_values = np.array([np.sqrt(total_snr2_1gpc / (d**2)) for d in dist_arr])
                    results_dictionary[snr_key] = total_snr_values

                if psd_option == "LISA_SNR":
                    epsilon_array = np.array(
                        [
                            compute_indistinguishability_epsilon(
                                total_snr2_1gpc, 
                                d, 
                                num_params
                                )
                            for d in dist_arr
                        ]
                    )
                    results_dictionary["epsilon_LISA_SNR"] = epsilon_array

            # Cardinality tracker per configuration
            sel_key = "selected_modes_" + str(psd_option) 
            if sel_key in results_dictionary:
                sel_mask = results_dictionary[sel_key]
                if sel_mask.ndim == 1:
                    retained_arr = np.array([np.sum(sel_mask)])
                else:
                    retained_arr = np.array([np.sum(m) for m in sel_mask])
                results_dictionary["selected_mode_number_" + str(psd_option)] = retained_arr

                if verbose:
                    print(f"\n=> Retained modes count for {psd_option} PSD:")
                    using_dists = (psd_option == "LISA_SNR") and ( snr_distances is not None )
                    curr_config_arr = results_dictionary["snr_distances_gpc"] if using_dists else threshold_list
                    label_str = "Distance (Gpc)" if using_dists else "Threshold"
                    for idx, num_retained in enumerate(retained_arr):
                        cfg_val = curr_config_arr[idx] if len(curr_config_arr) > idx else curr_config_arr[0]
                        print(f"   -> {label_str} {cfg_val}: {num_retained} retained modes.")

    return results_dictionary
