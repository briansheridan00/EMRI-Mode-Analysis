### Search Code Files

The files which are relevant to performing a search of parameter space and analysing the modal inclusion are defined here. This includes sample generation, parameter bounds checks, integrated power calculations, and mode selection functions from evaluated trajectories. 

Find a list here of the current files and a description of their operations: 


#### Parameter Sample Generation

- `sample_generation.py`: This file defines functions which allow us safely **construct samples** of a given scale, within certain bounds, and skewed in a certain way.
    - A multidimensional array of uniform samples can be obtained using the relevant function. 
    - This array of uniform samples can be transformed to lie between defined $(\min, \max)$ bounds, the bounds defined as arrays with a length of the number of samples dimensions (parameters under consideration). 
    - These sample distributions are skewed to push more samples to the minimum or maximum bound values. This is achieved by transforming the samples according to $\mathcal{V} = \mathcal{U}^{\beta}$, where $\mathcal{V}$, $\mathcal{U}$, and $\beta$ are the transformed distribution, uniform distribution, and skewing exponent, respectively. We can define the skewing exponent by asserting what fraction of the samples lie within the first fractional portion of the defined sample range, namely the $P$ and $F$ fractions. More specifically, for a given parameter of interest, we want a fraction $P$ of samples to fall within the first $F$ fraction of the defined parameter range. So if $P=0.5$ and $F=0.25$ for a given parameter, we want $50$% of samples to fall in the first $25$% of the parameter range, oriented from the minimum toward the maximum. Since, $\mathcal{P}(\mathcal{V} \leq F) = P  \Rightarrow \mathcal{P}(\mathcal{U}^{\beta} \leq F) = P \Rightarrow \beta = \log(F) / \log(P)$, we can obtain our skewing exponent as such. 
    - The samples for the correct ranges can then be produced either in the bulk or on the boundary. When in the bulk, we simultaneously generate samples over all parameters, to fill in the space between the boundary values. When we sample on the boundary we can then keep parameters fixed at extremal values, then loop over the parameters to create samples one at a time. This allows a dynamic way to generate samples. 


- `p0_manipulation.py`: This file allows us to safely use the saved interpolant to analyse the **minimum valid $p_0$** values available to us. 
    - We define a function called `build_4d_interpolant()` to safely read out the interpolant file and reconstruct the interpolant. 
    - We include a function called `get_p0_min_bounds()` which allows us compare the interpolant $p_0$ value with that which is defined as the minimum possible $p_0$ for the trajectory module, using the in-build function `trajectory_module.bounds_p0(e0, x_{{I0}}, a)`.
    - The function `update_sample_p0()` allows us to then take in a multidimensional array of samples with associated labels and update the column labeled `dp0` to be `p0`, by calculating a base minimum $p_0$ value for each sample point and adding the associated $\delta p_0$ value to it. We can choose to define the base $p_0$ value as a constant numerical value or by the interpolant, by simply passing a number or the string "interpolant", respectively. If we pass a constant number, we add the $\delta p_0$ value for each sample to this constant value and then relabel the parameter label as `"p0"`. If we instead pass the `"interpolant"` option, we must also pass the interpolant file location and the trajectory module. Then we take the maximum of the interpolant value and the minimum defined $p_0$ point on the trajectory grid, for a given $(e_0, x_{{I0}}, a)$, as defined in the previous `get_p0_min_bounds()` function. This then safely gives us a $p_0$ value which is consistently at or above the global $T$ value defined by the interpolant, e.g. $T=0.1 \text{ yr}$. These base $p_0$ values, one for each parameter sample, are then added to the $\delta p_0$ values for each sample and the results saved. 


- `script_sample_generation.py`: The steps of the generation of parameter samples is integrated within this file. It requires use of the configuration file found at `~/src/ConfigFiles/configuration_parameter_generation.toml`, where relevant default variables are included. 
    - The full generation process is logged as a text file, available with all other outputs at `~/ResultsData/SearchResults/`. 
    - After necessary functions are imported and variables form the configuration file extracted, the process begins by generating samples for each file section. These "file sections" are defined by their names from the list in the configuration files. The defaults are "exploratory" and "validation", where the exploratory search uses non-uniform distributions, either in the bulk of the parameter bounds or on the boundary (or both), while the validation search uses a uniform distrubtion within the bulk. It is necessary to define the total sample number along with a list of the fraction of the total samples allocated to each file section. It is recommended to at least include the "exploratory" section. 
    - Once all the samples are generated, they are saved in a HDF5 file at `~/ResultsData/SearchResults/` with the samples in their corresponding file sections. The metadata for the run is also saved in the HDF5 file. 
    - It is recommended to pass the full parameter label array of `['a', 'e0', 'dp0', 'theta', 'log10_m1', 'log10_m2']` with fill fractions `f_frac = [0.65, 0.75, 0.20, 0.50, 0.50, 0.50]`, or similar, with all percentage fractions of $0.5$. This allows generation of points over the full space of parameters necessary for the modal space investigation. Please make sure tha the defined parameter ranges concur with those defined within the $p_0$ interpolant defined at `~/ResultsData/InterpolantResults/saved_interpolant.h5`. 
    - At the end of this generation script, scatter plots are produced to show the distributions of sample points for each file section. 



#### Power Calculation and Mode Selections

- `trajectory_analysis.py`: Various functions used to define the inspiral trajectory given a set of parameters, calculate the amplitudes, calculate the integrated powers, perform a mode selection, and output a results dictionary with refined analysis. The acts as the core collection of code used in the main parameter analysis pipeline. When given a collection of parameter samples, we can use the functions contained in this file to analyse a trajectory generated by a parameter sample combination, then eventually extract the relevant quantities of interest. The steps are assembled in a cohesive way within the `selection_from_parameters()` function, rendering this the only necessary function to use to perform the parameter analysis. It outputs a dictionary with all relevant information. Within the extended main analysis, parts of this results dictionary can be extracted in order to be saved into a file of main results data, at the user's convenience. The relevant functions are outlined as:
    - `amplitudes_custom()`: Given an input of parameter vlaues along an inspiral trajectory, outputs the teukolsky amplitudes along the trajectory. Additionally returns the spherical harmonic values as well as the stacked array of modes from the amplitude module. 
    - `integrated_powers()`: Accepts as input a tuple of (teukolsky_amplitudes, spherical_harmonics, full_modes_array), obtained frm `amplitudes_custom()`, and returns the integrated powers along the trajectory. These powers can be weighted by either a flat PSD function of the LISA sensitivity function. Returns these squared signal-to-noise ratio integrated powers, as well as the stacked array of modes. 
    - `parameters_to_powers()`: Given a single input parameter combination of values `*[a, e0, p0, theta, m1, m2]`, calculates the inspiral from the trajectory module, then obtains the integrated powers along this trajectory, subject to appropriate noise weighting PSD. Returns the weighted powers, the stacked modes, and the time of the inspiral trajectory in seconds. 
    - `mode_selector_th()`: This function accepts as input an array of integrated powers, an array of the full modes, and either a single value or array of threshold values. For each of the threhsold values, the mode selection is performed and a boolean array is returned which acts as a mask over the array of full modes to indicate whether each individual mode is included or not within the array of integrated powers. If a single threhsold is inputted, a single one-dimensional array is returned. If an array of thresholds is inputted, a multidimensional array of the mode masks is returned. 
    - `selection_from_parameters()`: Combines all functions into a single cohesive function. Given an array of parameters, the trajectory is determined and the integrated powers found along the trajectory, for either a flat PSD, a LISA weighted PSD, or both. Then the mode selection is performed for the list of threshold values. In order to be as comprehensive as possible, all possibly relevant results are included in the output dictionary. This includes:
        - The parameters `[a, e0, p0, theta, m1, m2]`, each saved as individual keys.
        - The maximum time allowed in the trjaectory analysis in years, `T_maximum_yr`.
        - The list of thresholds: `thresholds`. 
        - The full array of modes available in the amplitude module, `full_modes`. 
        - The array of integrated powers, for each PSD curve, e.g. `powers_flat`, or `powers_LISA`.
        - The multidimensional array of selected mode booleans masks for each threhsold, one saved variable for each PSD curve , for example: `selected_modes_flat` or `selected_modes_LISA`.
        - The trajectory inspiral duration in seconds, `T_inspiral_sec`.
    If the refined analysis boolean value, `include_refined_results`, is set to true, then additional variables are processed and saved to the results dictionary. Additional results included in the results dictionary are then: 
        - The number of selected modes for each threhsold, for each of the respective PSD curves, e.g. `selected_mode_number_flat` or `selected_mode_number_LISA`.

        - Given an inputted target distance away from the source, the effective SNR value is saved from the LISA weighted powers. The default distance is $1\text{ Gpc}$. This distance is saved as `effective_LISA_SNR_distance_Gpc`. In order to calculate the effective SNR, the raw SNR is calculated as being the square root of the sum of the LISA weighted integrated powers, namely $\text{SNR}_{\text{raw}} = \sqrt{ \sum_i \text{Powers}_i }$, for $i$ in the list of modes. 

        - Then the effective SNR is calculated as:

        $$\text{SNR}\_{\text{est}} = \text{SNR}\_{\text{raw}} \times m_2 \times \left( \frac{G M_{\odot}}{d c^2} \right)$$

        - Here, $d$ is the distance, all values in SI units. This conversion therefore takes the geometrised unit square of sums SNR estimate and converts it into a roughly correct value. This value is then saved as `effective_LISA_SNR_value` in the results dictionary.




#### Auxilliary Utility Files

- `file_utils.py`: A collection of code to treat the saving of information during the main parameter sweep analysis. A `FileSaver` class is defined, with creates the HDF5 file at the specified location if it does not exist, methods to instantiate a file with metadata, and neatly save information from each parameter sample analysis subject to specifically defined objects to extract and save in the results file. 
    - The `FileSaver` class can be instantiated with a file path string to create the ready-to-go file at that location. 
    - The method `initialise_file()` saves metadata to the file, with inputs of the author name, the description of the file and the array of the full modes from the amplitude module. If no array of modes is available, this array will be created upon analysis of the first parameter sample. 
    The method `save_run()` then takes as input a dictionary of results from the analysis of a parameter sample, created with the function `selection_from_parameters()`. It also takes as input a `stage_tag()`, which defines whether it is in the exploratory or validation stage, or other. The last input variable is a dictionary called `save_items` which allows one to specify which results from the results dictionary are actually saved to the HDF5 file. 
    - Note that the scalar parameters: `["a", "e0", "p0", "theta", "m1", "m2", "T_maximum_yr", "T_inspiral_sec", "effective_LISA_SNR_distance_Gpc", "effective_LISA_SNR_value"]` are always saved to the results file, as these occupy very little storage space. The thrshold values, `thresholds`, are also, necessarily saved. The other, longer arrays of values, are stored up to boolean conditions. An example `save_items` dictionary is: 
        - `output_items = { 
            "powers": False, 
            "selected_modes": True, 
            "selected_mode_numbers": True,
            "master_mode_masks": True, 
            "running_number_selected_modes": True, 
        }` 
        - In the above: 
            - The array of the powers are not saved, for neither a "flat" nor "LISA" weighted PSD curve (not any other option). 
            - The selected mode arrays are saved, meaning that for each sample, the multidimensional array of boolean mode masks, one for each threshold, are saved. This is done for all considered PSD curve options. 
            - The selected mode numbers are saved, meaning that for each PSD option, an array of the number of modes selected for each threshold value is saved. 
            - The master mode masks array is saved. This is, for each PSD curve option, a single array of boolean mask values over the full modes which is constantly updated over parameter values analysed. Note this is only defined for the "exploratory" tag. 
            The running number of selected modes is saved. This is a multidimensional array over thresholds, for each PSD option, which itertively stores the number of modes in the master mode masks, as more samples are analysed. In this way we can see the convergence of the maximum mode numbers needed. 
    - The file reader function `inspect_hdf5_database()` takes as input a file path and opens the HDF5 file stored there. A summary of the contents is printed, with metrics of the mean of the parameters provided for intuition. 
    - For the **parallel** sweep, `file_utils.py` additionally provides `SweepAggregator` and `AggregateSaver.merge_shards()`. `SweepAggregator` is an in-memory reducer: a worker feeds it every sample's `selection_from_parameters()` output via `update()`, which OR-s the selected-mode masks into a running union (`union_mask_flat`/`union_mask_LISA`) and appends only the compact per-sample scalars — the heavy dense power/mode arrays are dropped. At the end of a chunk the worker calls `write_shard()` to flush a single shard HDF5 file (one file open, no per-run groups), so it scales to millions of samples. `AggregateSaver.merge_shards()` then reads all shard files, OR-s their union masks together (order-independent), concatenates the per-sample arrays, and writes the final aggregated file. Note this path uses the term `union_mask_*` where the serial `FileSaver` uses `master_mask_*`.
    - **Convergence curves.** Two mode-count-vs-samples curves are stored per PSD curve. `running_counts_per_worker_*` (toggle `save_running_curves`) is each worker's own cumulative curve, concatenated worker-by-worker; it **resets at each `worker_offsets` boundary**, so slice it by `worker_offsets` and do not read the whole array as one global curve. `running_counts_global_*` (toggle `save_sample_masks`) is a true global convergence curve, monotone non-decreasing, rebuilt at merge time by replaying the per-sample masks in sample order; its final column equals the union-mask mode count. The global curve is order-dependent, but because the samples are independent and randomly ordered any ordering gives a representative convergence — the merge order is used.
    - **Per-sample masks.** When `save_sample_masks` is on, each sample's selected modes are stored **sparsely** as `per_sample/selected_mode_indices_*`: a flat CSR-style buffer of mode indices (into `full_modes_reference`), split per (sample, threshold) using `per_sample/selected_mode_number_*` (the counts) flattened sample-major then threshold. This is what enables the global curve and is far cheaper than dense per-sample bool masks. Rebuilding the global curve requires a sequential replay in `merge_shards`, so that step's cost scales with the number of samples.



#### Parallel Parameter Sweep

- `parameter_sweep.py`: The parallel driver for the full sweep. It reads the samples produced by `script_sample_generation.py`, applies `selection_from_parameters()` to every sample across a multiprocessing pool, and stores worker-aggregated results (global union masks, compact per-sample scalars, and per-worker convergence curves) rather than the full per-sample data.
    - Each file section's samples are split into contiguous chunks, one per worker. Each worker drives its own `SweepAggregator` and flushes a shard file; the parent then merges the shards with `AggregateSaver.merge_shards()`. Master masks combine by union (OR), which is order-independent, so results are identical to a serial run.
    - Configuration is read from `~/src/ConfigFiles/configuration.toml`: input/output file names, the sections to sweep (empty list = all), the threshold list, `PSD_curve` (`"flat"`, `"LISA"`, or `"all"`), `amplitudes_gen_method`, physics settings, and output toggles (`save_running_curves` for per-worker curves, `save_sample_masks` for the sparse per-sample masks + global convergence curve, `keep_shards`).
    - Run it as `python parameter_sweep.py [NCPUS]`, where the worker count resolves as: explicit argument > `SLURM_CPUS_PER_TASK` > 1 (serial fallback). Progress and a run log are written to `~/ResultsData/SearchResults/parameter_sweep_output_log.txt`.



#### Running on the Cluster

The full chain is: build the $p_0$ interpolant, generate parameter samples, then run the sweep.

1. **Install `few`** on the cluster (pip install from a git clone into a conda environment). See the step-by-step recipe in `../Interpolant/README.md` under "Installing `few` on the cluster", including `few_files fetch` to pre-download data files on a login node.
2. **Interpolant** (`../Interpolant/`): `sbatch run_interpolant_pipeline.sbatch` produces `saved_interpolant*.h5`.
3. **Samples**: run `script_sample_generation.py` to produce `saved_parameter_samples.h5` in `ResultsData/SearchResults/` (this reads the interpolant named by its configuration).
4. **Sweep**: submit the sweep with `run_parameter_sweep.sbatch`:

```bash
cd src/SearchCode
mkdir -p logs && sbatch run_parameter_sweep.sbatch
```

The sbatch script runs on a single node and lets `parameter_sweep.py` pick up `SLURM_CPUS_PER_TASK` for the worker count. Key points, mirroring the interpolant job:

- Threading libraries are pinned to one thread per process (`OMP_NUM_THREADS=1`, etc.) so all parallelism comes from the pool, not from within workers.
- The conda environment is set via `CONDA_ENV` (default `few-kerr-amp-dev`); adapt the activation block to the cluster.
- It `cd`s to `SLURM_SUBMIT_DIR`, so submit from `src/SearchCode/` and the relative `logs/` path resolves.
- `--mem=0` requests all node memory because each worker builds its own FEW amplitude module (memory scales with `cpus-per-task`); lower it if sharing the node.
- Adjust the `#SBATCH` resource directives (`cpus-per-task`, `time`, `mem`) to the target cluster and problem size.

