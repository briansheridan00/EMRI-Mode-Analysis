### Results Folder 

This folder acts as a container to house all data and results generated during the generation of the interpolant, the parameter samples, and the power calculation and mode selection procedures for each of the parameter samples generated. 


- **Interpolant:** Once generated, the interpolant is found at `~/ResultsData/InterpolantResults/saved_interpolant.h5`. The file contains all of the generated points used to interpolate the global $T$ value over the listed parameters. This is associated with a log file of the generation procedure, which keeps track of the relevant information for documentation purposes. We additionally save contour plots of the interpolant across various parameters, to show its rough behaviour. 


- **Generated Parameter Samples:** Using the associated sample generation script, a HDF5 file of samples to use for later analysis is found within the `~/ResultsData/SearchResults/` folder. The file is split into the necessary metadata, and the multidimensional sample arrays for each of the defined file sections. These file sections are defined by default as "exploratory" and "validation" although can be changed in the associated configuration file. 


- **Mode Selection Results:** (TBD) 

