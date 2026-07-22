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
def mode_selector_th(powers, full_modes, thresholds=1e-5):  
    xp = np 
    powers = xp.asarray(powers, dtype=float)
    full_modes = xp.asarray(full_modes)
    thresholds = xp.atleast_1d(xp.asarray(thresholds, dtype=float))

    if powers.ndim != 1:
        raise ValueError(f"powers must be a 1D array, got shape {powers.shape}")
    if full_modes.ndim != 2 or full_modes.shape[1] != 4:
        raise ValueError(f"full_modes must be a 2D array of shape (N, 4), got shape {full_modes.shape}")
    if len(powers) != len(full_modes):
        raise ValueError(f"Length mismatch: powers ({len(powers)}) must match full_modes ({len(full_modes)})")
 
    valid_mask = xp.isfinite(powers) & (powers >= 0)
    if not xp.any(valid_mask): 
        return xp.zeros((len(thresholds), len(full_modes)), dtype=bool)
 
    valid_indices = xp.where(valid_mask)[0]
    p_valid = powers[valid_indices]
    
    sort_idx = xp.argsort(p_valid)[::-1]
    p_sorted = p_valid[sort_idx]
    original_sorted_indices = valid_indices[sort_idx]
 
    cum_power = xp.cumsum(p_sorted)
    total_power = cum_power[-1]

    if total_power <= 0:
        return xp.zeros((len(thresholds), len(full_modes)), dtype=bool)
 
    masks = xp.zeros((len(thresholds), len(full_modes)), dtype=bool)

    for i, th in enumerate(thresholds): 
        target = total_power * ((1.0 - th) ** 2)
        n_keep = xp.searchsorted(cum_power, target) + 1
        n_keep = min(n_keep, len(p_sorted))
        keep_indices = original_sorted_indices[:n_keep]
        masks[i, keep_indices] = True

    return masks.reshape(-1) if len(masks) == 1 else masks.reshape(len(masks), -1)



### Function to provide full output information as dictionary from input parameters. 
def selection_from_parameters( 
    a, e0, p0, theta, m1, m2,     # Should pass array of: *[a, p0, e0, theta, m1, m2]. 
    trajectory_module,            # Inspiral generator from FEW. E.g: traj = EMRIInspiral(func=KerrEccEqFlux) 
    amplitude_generator,          # Amplitude module. E.g: amp_module = AmpInterpKerrEccEqExtended()  
    harmonics_generator,          # Spherical harmonics module. E.g: ylm_gen = GetYlms(lmax=np.max(amp_module.lmax))  
    threshold_list = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], # List of thresholds to perform mode selection on. 
    phi = np.pi/2.0, xI0 = 1.0,   # Fixed parameters. 
    T_duration_pad = 10.0,        # Define long inspiral duration to pad values to reach merger (given arbitrary p0). 
    PSD_curve = "flat",           # Options: "flat", "LISA", or "all".      
    sensitivity_function = None,  # If provided, will return weighted mode selection. Default to LISA if None.
    amplitudes_gen_method = "custom", # Options are: "mode_selector_amps", or "custom". 
    amplitudes_gen_mode_selector_module = None,  # Requires: ModeSelector(amp_module, ylm_generator=ylm_gen, force_backend="cpu")     
    aggregate_bool = True,        # Aggregate positive and negative m values. Should be kept to True. 
    include_refined_results = True, # Include some analysis results of the raw powers and selected modes. 
    target_Snr_dist = 1,          # Target effective SNR distance calculation in Gpc. 
    verbose = False,              # Print out the various progress statements within functions.
): 

    """ 
    Parameters
    ----------
    a : float
        Dimensionless spin parameter of the primary massive black hole (-0.998 <= a <= 0.998).
    e0 : float
        Initial eccentricity of the secondary compact object at the start of the trajectory.
    p0 : float
        Initial separation of the orbit in geometric units.
    theta : float
        Polar viewing angle of the observer relative to the binary's orbital plane.
    m1 : float
        Mass of the primary massive black hole in units of Solar Masses (M_sun).
    m2 : float
        Mass of the secondary compact object (the companion) in units of Solar Masses (M_sun).
    trajectory_module : object
        Instantiated FEW inspiral trajectory module (e.g., EMRIInspiral).
    amplitude_generator : object
        Instantiated FEW amplitude evaluation module.
    harmonics_generator : object
        Instantiated FEW spherical harmonics module.
    threshold_list : list of float, optional
        A list of cumulative power thresholds used to select dominant harmonic modes.
        Default is [1e-5, 1e-4, 1e-3, 1e-2, 1e-1].
    phi : float, optional
        Azimuthal viewing angle of the observer. Default is np.pi / 2.0.
    xI0 : float, optional
        Initial cosine of the orbital inclination (set to 1.0 for equatorial orbits). Default is 1.0.
    T_duration_pad : float, optional
        Padding duration in years to ensure the trajectory calculation spans up to the merger. Default is 10.0.
    PSD_curve : str, optional
        Determines the noise weighting method applied to the mode powers. Options are "flat", "LISA", 
        or "all" to compute both. Default is "flat".
    sensitivity_function : function, optional
        The analytical or numerical LISA noise Power Spectral Density (PSD) profile function.
        Required if PSD_curve is set to "LISA" or "all". Default is None.
    amplitudes_gen_method : str, optional
        The pipeline routine used for amplitude calculations. Options are "mode_selector_amps" or "custom".
        Default is "custom".
    amplitudes_gen_mode_selector_module : object, optional
        An instantiated FEW ModeSelector class object. Required if amplitudes_gen_method is "mode_selector_amps".
        Default is None.
    aggregate_bool : bool, optional
        If True, combines the mode tracking array data over symmetric positive and negative azimuthal 
        harmonic indexes m. Default is True.
    include_refined_results : bool, optional
        If True, post-processes raw arrays to attach extra diagnostic properties inside the output data. 
        Default is True.
    target_Snr_dist : float, optional
        The reference target astrophysical distance profile evaluated in Gigaparsecs (Gpc) for optimal 
        effective SNR estimations. Default is 1.
    verbose : bool, optional
        If True, triggers status logs and physical execution timescales directly to the stdout console.
        Default is False.

    Returns
    -------
    results_dictionary : dict
        A compiled payload mapping tracking properties, mode indices, and power footprints.
        Key contents include:
            - parameters      : List tracking the original physical configuration array. 
                                More specifically, these are individually "a", "e0", "p0", "theta", "m1", "m2",
                                "T_maximum_yr", "T_inspiral_sec"
            - "thresholds"    : A list of the threshold values with which mode selection is performed. 
            - "powers_flat"   : Array of raw unweighted mode powers (if PSD_curve is "flat" or "all").
            - "powers_LISA"   : Array of instrument noise-weighted mode powers (if PSD_curve is "LISA" or "all").
            - "full_modes"    : The full array of  [l, m, k, n] modes.
            - "selected_modes": Nx4 boolean array representing selected modes from full list. 
                                More specifically, either "selected_modes_flat" or "selected_modes_LISA". 
            - "selected_mode_number": Selected number of modes, for either "flat" or "LISA", appended
                                to the end of the key name, to indicates number of retained modes per threshold. 
            - "effective_LISA_SNR_distance_Gpc": Distance from source in Gpc. 
            - "effective_LISA_SNR_value": Approximate measured SNR at target distance. 
    """

    # Define dictionary to contain results for this single parameter combination. 
    results_dictionary = dict() 

    if verbose:
        # Define labels and values
        labels = ["a", "e0", "p0", "theta", "m1", "m2"]
        values = [a, e0, p0, theta, m1, m2]
        
        # Format each column to be exactly 10 characters wide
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

    # Check for accepted PSD curve weightings. 
    psd_base_options = {"flat", "LISA"}
    accepted_PSD_curve_options = psd_base_options | {"all"}
    if PSD_curve not in accepted_PSD_curve_options: 
        raise ValueError(f"PSD_curve option not recognised. Please choose from {accepted_PSD_curve_options}.")

    if PSD_curve == "LISA" and sensitivity_function is None: 
        print(f"Non sensitivity function detected. Importing LISA curve data ...")
        # produce sensitivity function
        noise = np.genfromtxt(get_file_manager().get_file("LPA.txt"), names=True)  # LISA PSD
        f, PSD = (
            np.asarray(noise["f"], dtype=np.float64),
            np.asarray(noise["ASD"], dtype=np.float64) ** 2,
        )
        sens_fn = CubicSplineInterpolant(f, PSD) 
        sensitivity_function = sens_fn 


    # Add relevant information to dictionary, dependent on PSD curve. 
    if PSD_curve == "flat":
        powers_temp, modes_full_temp, inspiral_time_seconds_temp = parameters_to_powers(
            a, e0, p0, theta, m1, m2, 
            trajectory_module, amplitude_generator, harmonics_generator, 
            phi, xI0, PSD_curve, sensitivity_function, T_duration_pad, 
            amplitudes_gen_method, amplitudes_gen_mode_selector_module, 
            aggregate_bool, verbose, 
            ) 
        selected_modes_temp = mode_selector_th(powers_temp, modes_full_temp, thresholds=threshold_list) 

        results_dictionary["full_modes"] = modes_full_temp
        results_dictionary["powers_"+str(PSD_curve)] = powers_temp
        results_dictionary["selected_modes_"+str(PSD_curve)] = selected_modes_temp  
        results_dictionary["T_inspiral_sec"] = inspiral_time_seconds_temp 

        if verbose == True:
            print(f"[+] Powers calculated and mode selection completed.") 


    elif PSD_curve == "LISA":
        powers_temp, modes_full_temp, inspiral_time_seconds_temp = parameters_to_powers(
            a, e0, p0, theta, m1, m2, 
            trajectory_module, amplitude_generator, harmonics_generator, 
            phi, xI0, PSD_curve, sensitivity_function, T_duration_pad, 
            amplitudes_gen_method, amplitudes_gen_mode_selector_module, 
            aggregate_bool, verbose, 
            ) 
        selected_modes_temp = mode_selector_th(powers_temp, modes_full_temp, thresholds=threshold_list) 

        results_dictionary["full_modes"] = modes_full_temp
        results_dictionary["powers_"+str(PSD_curve)] = powers_temp
        results_dictionary["selected_modes_"+str(PSD_curve)] = selected_modes_temp  
        results_dictionary["T_inspiral_sec"] = inspiral_time_seconds_temp 
        
        if verbose == True:
            print(f"[+] Powers calculated and mode selection completed.")         


    elif PSD_curve == "all":
        powers_temp_flat, modes_full_temp_flat, inspiral_time_seconds_temp_flat = parameters_to_powers(
            a, e0, p0, theta, m1, m2, 
            trajectory_module, amplitude_generator, harmonics_generator, 
            phi, xI0, "flat", sensitivity_function, T_duration_pad, 
            amplitudes_gen_method, amplitudes_gen_mode_selector_module, 
            aggregate_bool, verbose, 
            ) 
        selected_modes_temp_flat = mode_selector_th(
            powers_temp_flat, modes_full_temp_flat, 
            thresholds=threshold_list
            ) 
        
        results_dictionary["full_modes"] = modes_full_temp_flat
        results_dictionary["powers_flat"] = powers_temp_flat
        results_dictionary["selected_modes_flat"] = selected_modes_temp_flat        

        powers_temp_LISA, modes_full_temp_LISA, inspiral_time_seconds_temp_LISA = parameters_to_powers(
            a, e0, p0, theta, m1, m2, 
            trajectory_module, amplitude_generator, harmonics_generator, 
            phi, xI0, "LISA", sensitivity_function, T_duration_pad, 
            amplitudes_gen_method, amplitudes_gen_mode_selector_module, 
            aggregate_bool, verbose, 
            ) 
        selected_modes_temp_LISA = mode_selector_th( 
            powers_temp_LISA, modes_full_temp_LISA, 
            thresholds=threshold_list
            ) 
        
        results_dictionary["powers_LISA"] = powers_temp_LISA
        results_dictionary["selected_modes_LISA"] = selected_modes_temp_LISA          
        
        if not np.isclose(inspiral_time_seconds_temp_flat, inspiral_time_seconds_temp_LISA, atol=1e-5): 
            print(f"Inspiral durations not equal - choosing flat PSD weighted time.")

        results_dictionary["T_inspiral_sec"] = inspiral_time_seconds_temp_flat   
        
        if verbose == True:
            print(f"[+] Powers calculated and mode selection completed.")         

    else: 
        raise ValueError(f"PSD curve not recognised.") 


    # Include more refined results if desired. 
    # -> Further results include: 
    #   => Number of modes retained per threshold. 
    #   => Effective LISA weighted SNR value.     
    if include_refined_results == True:  

        # PSD dependent quantities. 
        for psd_option in psd_base_options:

            # Mode selection cardinality. 
            if "selected_modes_"+str(psd_option) in results_dictionary.keys(): 
                retained_cardinality_list = [] 

                for i, th in enumerate(threshold_list):
                    mode_list_temp = results_dictionary["selected_modes_"+str(psd_option)][i]
                    retained_mode_number_temp = np.sum( mode_list_temp ) # Sum boolean True values. 
                    retained_cardinality_list.append(retained_mode_number_temp) 

                retained_cardinality_arr = np.array(retained_cardinality_list) 
                results_dictionary["selected_mode_number_"+str(psd_option)] = retained_cardinality_arr

                if verbose == True: 
                    print(f"\n=> Number of retained modes for {psd_option} PSD curve: ")
                    for i, th in enumerate(threshold_list):
                        print(f"   ->Threshold value {th}: {retained_cardinality_arr[i]} retained modes.") 



        # Effective SNR values from LISA weighted powers. 
        if "powers_LISA" in results_dictionary.keys():  
            SNR_CONVERSION_1GPC = GM_SUN / (1e9 * PARSEC * (SPEED_OF_LIGHT**2 ) )  
            output_powers = results_dictionary["powers_LISA"] 

            raw_snr = np.sqrt(np.sum(output_powers)) # Make sure sqrt().
            mu = m2 # Use the secondayr mass in solar masses. 
            snr_at_1gpc = raw_snr * mu * SNR_CONVERSION_1GPC
            d_target_gpc = target_Snr_dist  # Target SNR distance in Gpc.
            snr_at_target = snr_at_1gpc * (1.0 / d_target_gpc) 

            results_dictionary["effective_LISA_SNR_distance_Gpc"] = d_target_gpc
            results_dictionary["effective_LISA_SNR_value"] = snr_at_target  
            
            if verbose == True: 
                print(f"\nEffective SNR at {d_target_gpc} Gpc: {snr_at_target:.2f}") 


    return results_dictionary 


