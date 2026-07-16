### Search Code Files

The files which are relevant to performing a search of parameter space and analysing the modal inclusion are defined here. This includes sample generation, parameter bounds checks, integrated power calculations, and mode selection functions from evaluated trajectories. 

Find a list here of the current files and a description of their operations: 

- **Sample Generation:** The file `sample_generation.py` defines functions which allow us safely construct samples of a given scale, within certain bounds, and skewed in a certain way.
    - A multidimensional array of uniform samples can be obtained using the relevant function. 
    - This array of uniform samples can be transformed to lie between defined $(\min, \max)$ bounds, the bounds defined as arrays with a length of the number of samples dimensions (parameters under consideration). 
    - These sample distributions are skewed to push more samples to the minimum or maximum bound values. This is achieved by transforming the samples according to $\mathcal{V} = \mathcal{U}^{\beta}$, where $\mathcal{V}$, $\mathcal{U}$, and $\beta$ are the transformed distribution, uniform distribution, and skewing exponent, respectively. We can define the skewing exponent by asserting what fraction of the samples lie within the first fractional portion of the defined sample range, namely the $P$ and $F$ fractions. More specifically, for a given parameter of interest, we want a fraction $P$ of samples to fall within the first $F$ fraction of the defined parameter range. So if $P=0.5$ and $F=0.25$ for a given parameter, we want $50$% of samples to fall in the first $25$% of the parameter range, oriented from the minimum toward the maximum. Since, $\mathcal{P}(\mathcal{V} \leq F) = P  \Rightarrow \mathcal{P}(\mathcal{U}^{\beta} \leq F) = P \Rightarrow \beta = \log(F) / \log(P)$, we can obtain our skewing exponent as such. 
    - The samples for the correct ranges can then be produced either in the bulk or on the boundary. When in the bulk, we simultaneously generate samples over all parameters, to fill in the space between the boundary values. When we sample on the boundary we can then keep parameters fixed at extremal values, then loop over the parameters to create samples one at a time. This allows a dynamic way to generate samples. 


- **Safely extracting valid $p_0$ values:** The file `p0_manipulation.py` allows us to safely use the saved interpolant to analyse the minimum valid $p_0$ values available to us. 
    - We define a function to safely read out the interpolant file and reconstruct the interpolant. 
    - We include a function which allows us compare the interpolant $p_0$ value with that which is defined as the minimum possible $p_0$ for the trajectory module, using the function `trajectory_module.bounds_p0(e0, xI0, a)`.
    - (NOTE: File not fully completed.)

