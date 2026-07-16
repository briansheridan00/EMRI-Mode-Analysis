### Search Results Data 

Find here the results of the parameter search procedure. A HDF5 file with the saved results is available, as well as a collection of plots generated upon analysis of the results. A log file of the procedure charts the data generation procedure with timestamps indicating how long each step took. 

The exact information saved is dependent on the settings toggle in the configuration file for the parameter sampling procedure, with the saving of mode masks the only currently supported method. 


- Masks method: A multidimensional array over the array of modes from the amplitude module for a defined list of thresholds contains True and False values, indicating which modes were activated at least once during the sampling. Additionally, convergence curves for each threshold, showing the number of included modes as a function of samples number, are saved. 



