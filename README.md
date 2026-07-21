### EMRI Mode Analysis with FEW and Parameter Search Modal Bounds 

This directory serves as a collection of code to perform a parameter search on the modal bounds of the FEW EMRI waveform generator. 

The root directory holds the main script to run the parameter search, `~/main_file.py`. This file can be run with a variety of different input conditions, found in the configuration file at `~/src/ConfigFiles/configuration.toml`. 

Results from the interpolant generation, the parameter sample generation, and the parameter search procedure are saved in `~/ResultsData/`. Specifically, the interpolant points are saved at `~/ResultsData/InterpolantResults/saved_interpolant.h5`, while the parameter search results are saved at `~/ResultsData/SearchResults/`.

The configuration files are found in `~/src/ConfigFiles/`, as previously mentioned. There are specifically three configuration files, namely `~/src/ConfigFiles/configuration.toml`, `~/src/ConfigFiles/configuration_parameter_generation.toml` and `~/src/ConfigFiles/configuration_interpolant.toml`. The first sets the toggling for the parameter search procedure for the main file in the root of the directory, the second sets the toggling for the generation of parameter samples, while the last one asserts the conditions for the interpolant generation. 

A file containing all of the necessary import packages is available at `~/src/imports_file.py` and is loaded into each of the necessary files which require packages, including the main file. 


  