# === Perform the sweep over parameter samples and save selected information to file === 

from pathlib import Path
import tomllib  
import os
import sys 
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')  # Prevents non-interactive display warnings
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Add PROJECT_ROOT to sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT)) 

# Import Few and print versions and locations. 
import few
#print(rf"Few version: {few.__version__}")
#print(rf"Few module location: {few.__file__}")  

sys.path.append(Path(str(PROJECT_ROOT), "src"))

from src.imports_file import * 

from src.SearchCode.file_utils import FileSaver  
from src.SearchCode.file_utils import inspect_hdf5_database 
from src.AnalysisCode.plotting_functions import * 
 
from src.SearchCode.sample_generation import * 
from src.SearchCode.p0_manipulation import * 
from src.SearchCode.trajectory_analysis import *  


# Function to read out the samples HDF5 file and return information. 
def read_hdf5_samples(file_path):
    """
    Reads metadata, section names, and sample arrays from a generated HDF5 file.
    
    Parameters:
        file_path (str): Path to the .h5 or .hdf5 file.
        
    Returns:
        dict: A dictionary containing all global metadata attributes.
        list: A list of string names for each section dataset.
        dict: A dictionary mapping section names to their respective numpy arrays.
    """
    metadata = {}
    section_names = []
    section_data = {}
    
    # Open file in read-only mode ('r')
    with h5py.File(file_path, "r") as h5f:
        # Read all metadata attributes
        for key, value in h5f.attrs.items():
            metadata[key] = value
            
        # Extract section names and dataset arrays
        for sec_name in h5f.keys():
            section_names.append(sec_name)
            # [:] loads the full dataset from disk into a standard numpy array
            section_data[sec_name] = h5f[sec_name][:]
            
    return metadata, section_names, section_data




# Function to perform analysis of parameter samples and save results in a file. 
def analysis_sweep(
    results_file_path, 
    samples_file_path = None, 
    author = None, 
    description = None,
    trajectory_module = None,
    amplitude_generator = None, #full_modes_array = None, 
    harmonics_generator = None, 
    sensitivity_function = None,
    amplitudes_gen_method = "custom", 
    amplitudes_gen_mode_selector_module = None,
    threshold_list = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], 
    phi = np.pi/2.0, xI0 = 1.0, 
    T_duration_pad = 10.0, 
    PSD_curve = "all",  
    aggregate_bool = True, 
    include_refined_results = True, 
    target_Snr_dist = 1, 
    save_item_objects = None, 
    verbose = False, 
):
    """
    Function to take in parameter samples, run analysis, and save select results to HDF5 using FileSaver class. 
    Inputted samples must be from a saved HDF5 created using `script_sample_generation.py`.

    Inputs:
    -------
    results_file_path: string
        The desired file path of the output results. 
        Note: Saved location should be: "~/ResultsData/SearchResults/{file_name}.h5".

    samples_file_path: string 
        Path of the HDF5 file with the saved samples and auxilliary information. 
    
    author: string 
        Author name for the metadata of the results file. 
    
    description: string 
        Description of the results file for the metadata. 

    save_item_objects: dictionary 
        A dictionary which specifies which contents from the output dictionary of an individual trajectory analysis to save. 
        The dictionary is of form string keys and boolean values, where we specify True or False to include each key.
        The absence of a key is interpreted as False. An example is here:
        example_save_items = {
            "powers": False, 
            "selected_modes": False, 
            "selected_mode_numbers": False, 
            "master_mode_masks": True, 
            "running_number_selected_modes": True,
        }
    
    verbose : bool
        Specify whether we print verbose descriptions during the analysis. 
        If true, we print information for samples every 10% of the total, and for errors and exceptions too. 

        
    Outputs:
    --------
    {results_file_name}.h5 : HDF5 file
        Writes the results into a HDF5 file of the desired name.

        Contents ... 
    

    """
    print(f"\n=== Beginning parameter sweep process from saved samples ===")  

    ### Check results file name validity.  
    if not isinstance(results_file_path, str) or not samples_file_path.endswith(('.h5', '.hdf5')): 
        raise ValueError("Results file path not recognised or is not a valid .h5 file. Please enter a correct path.")

    ### Check input variables validity. 
    if not isinstance(samples_file_path, str) or not samples_file_path.endswith(('.h5', '.hdf5')):
        raise ValueError("Samples file path not recognised or is not a valid .h5 file. Please enter a correct path.")

    if author == None:
        author = f"- unknown author -"

    if description == None:
        description = f"Parameter analysis run."


    accepted_amp_gen_methods = {"mode_selector_amps", "custom"}
    if amplitudes_gen_method not in accepted_amp_gen_methods:
        raise ValueError(
            f"Amplitude generation method {amplitudes_gen_method} not accepted. "
            +f"Please choose from {accepted_amp_gen_methods}"
            )
    if amplitudes_gen_method == "mode_selector_amps" and amplitudes_gen_mode_selector_module is None: 
        print(f"No mode selector module instantitated to generate amplitudes. Instantiating now ...") 
        amplitudes_gen_mode_selector_module = ModeSelector(
            amplitude_generator, 
            ylm_generator=harmonics_generator, 
            force_backend="cpu"
            )


    default_dict_values = {
            "powers": False,  
            "selected_modes": False, 
            "selected_mode_numbers": True,
            "master_mode_masks": True,
            "running_number_selected_modes": True, 
        }
    if save_item_objects is None:
        print(f"No save_item_objects found. Using saved default values.")
        save_item_objects = default_dict_values
    elif not isinstance(save_item_objects, dict): 
        print(f"Unrecognised 'save_item_objects' format. Using saved default values.") 
        save_item_objects = default_dict_values
    else: 
        for k, v in save_item_objects.items():
            if not isinstance(k, str):
                raise ValueError(f"Keys in 'save_item_objects' dictionary should be strings.")
            if not isinstance(v, bool):
                raise ValueError(f"Values in 'save_item_objects' dictionary should be boolean values.") 


    full_modes_array = None
    if amplitude_generator is not None:
        try:
            full_modes_array = np.array([
                amplitude_generator.l_arr_no_mask, 
                amplitude_generator.m_arr_no_mask, 
                amplitude_generator.k_arr_no_mask, 
                amplitude_generator.n_arr_no_mask
            ]).T 
            print(f"Shape of full modes array: {np.shape(full_modes_array)}") 
        except Exception as e:
            raise ValueError(f"Error extracting full modes array from amplitude_generator: {e}")
    

    ### Extract samples and file sections.  
    print(f"Attempting to extract saved samples ...") 
    try: 
        # Outputs: dict of metadata, list of section names, dict of samples (according to section names). 
        meta, sections, samples = read_hdf5_samples(samples_file_path)  
        print(f"Saved samples successfully extracted!")
        print(f"Metadata: ") 
        for mtd_key, mtd_val in meta.items():
            print(f"    -> {mtd_key}: {mtd_val}") 
        print("Sample arrays: ")
        for j, snm in enumerate(sections):
            print(f"    -> Section: {snm} consists of sample array shape: {np.shape(samples[snm])}") 

    except Exception as e:
        raise ValueError(f"Error reading out samples HDF5 file: {e}") 

    ### Initialise the FileSaver class.  
    print(f"Initialising save file ...")
    saver = FileSaver(file_path=results_file_path) 
    saver.initialise_file(
        author=author, 
        description=description, 
        full_modes_array = full_modes_array,
    )
    
    ### Loop through file sections and parameter samples, saving to results file. 
    print(f"\n=> Beginning parameter sweep analysis and saving to HDF5 workspace at: {results_file_path}\n") 

    for s, file_sec in enumerate(sections):
        print(f"Analysing section: {file_sec} ...") 

        total_samples_this_sec = len(samples[file_sec]) 
        print_step = max(1, total_samples_this_sec // 10) 

        if total_samples_this_sec == 0:
            print(f"    -> Warning: Section {file_sec} has no samples. Skipping...")
            continue  

        print_step = max(1, total_samples_this_sec // 10) 

        for idx, sample in enumerate(samples[file_sec]):
            a = sample["a"] 
            e0 = sample["e0"]
            p0 = sample["p0"]
            theta = sample["theta"]
            m1 = 10**sample["log10_m1"] if "log10_m1" in sample else sample["m1"]
            m2 = 10**sample["log10_m2"] if "log10_m2" in sample else sample["m2"] 
            
            results_dict_temp = selection_from_parameters( 
                a, e0, p0, theta, m1, m2,  
                trajectory_module,  
                amplitude_generator,  
                harmonics_generator, 
                threshold_list = threshold_list, 
                phi = phi, xI0 = xI0,  
                T_duration_pad = T_duration_pad, 
                PSD_curve = PSD_curve, 
                sensitivity_function = sensitivity_function, 
                amplitudes_gen_method = amplitudes_gen_method, 
                amplitudes_gen_mode_selector_module = amplitudes_gen_mode_selector_module,   
                aggregate_bool = aggregate_bool,  
                include_refined_results = include_refined_results, 
                target_Snr_dist = target_Snr_dist,  
                verbose = verbose, 
            )    
            
            # Commit execution step to disk 
            tag_to_pass = file_sec if file_sec in ["exploratory", "validation"] else "exploratory"
            saver.save_run(
                results_dict=results_dict_temp, 
                stage_tag=tag_to_pass, 
                save_items=save_item_objects
            )

            if (idx + 1) % print_step == 0 or (idx + 1) == total_samples_this_sec:
                if verbose == True:
                    print(f"[{idx+1}/{total_samples_this_sec}] Saved to group {file_sec}.")

        print(f"     -> Section {file_sec} analysed!") 

    print(f"\n  => Parameter analysis sweep completed. Results saved to file.") 

    