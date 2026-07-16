### Interpolant Results 

Find here the saved interpolant grid values to find $p_0$ at the desired time value $T$, over $(\log_{10}(m_1), \log_{10}(m_2), a, e_0)$ space. The calculated grid points are saved in the file `~/ResultsData/InterpolantResults/saved_interpolant.h5`. Contained within the file are the four dimensional grid points as well as the parameter ranges used. 

A text file of the procedure log is available, as well as a plot showing the interpolated grid values as contour plots over the parameters. These are automatically generated during the interpolant generation and are saved in the same location, namely at `~/ResultsData/InterpolantResults/`. 

A function to read the saved interpolant file, rebuild the interpolant and provide the parameter ranges used is called `build_4d_interpolant()` and can be found in the file `~/src/SearchCode/parameter_search_functions.py`.

The interpolant is created using the file `~/src/Interpolant/create_new_interpolant.py`, and it is recommended to read the README file there to gain a better understanding of exactly how the inteprolant is created. 

