###--- General packages ---###
import numpy as np  
import pandas as pd 
import h5py 
from datetime import datetime 
import time
import os  
import gc
from pathlib import Path
import tomllib 

import matplotlib as mpl
import matplotlib.pyplot as plt 
import matplotlib.patches as patches
from matplotlib import colormaps
import matplotlib.colors as colors  
from matplotlib.colors import Normalize 
from matplotlib.colors import ListedColormap
import matplotlib.colors as mcolors 
import matplotlib.lines as mlines
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
import matplotlib.gridspec as gridspec
from matplotlib.cm import viridis 
import matplotlib.cm as cm 
from matplotlib.cm import ScalarMappable

import scipy
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit
from scipy.interpolate import RectBivariateSpline 
from scipy.interpolate import LinearNDInterpolator

from itertools import product 
from scipy.interpolate import RegularGridInterpolator 
from scipy.interpolate import griddata # To patch nan values in data. 

from collections import Counter
from collections import deque
from collections import defaultdict

from itertools import product
from itertools import combinations
import itertools


###--- Fast emri waveforms ---### 
import few 
from few import get_file_manager 

### utils
from few.utils.geodesic import get_fundamental_frequencies
from few.utils.geodesic import _KerrGeoMinoFrequencies_kernel 
from few.utils.geodesic import get_fundamental_frequencies_spin_corrections 
from few.utils.geodesic import  _KerrEqSpinFrequenciesCorrections_kernel_inner 
from few.utils.geodesic import get_kerr_geo_constants_of_motion
from few.utils.geodesic import get_separatrix 

from few.utils.constants import MTSUN_SI
from few.utils.constants import YRSID_SI 
from few.utils.utility import get_p_at_t
from few.utils.fdutils import GetFDWaveformFromFD, GetFDWaveformFromTD
from few.utils.ylm import GetYlms
from few.utils.modeselector import ModeSelector
from few.utils.utility import get_mismatch 

### trajectory 
from few.trajectory.ode.flux import SchwarzEccFlux  
from few.trajectory.ode.flux import KerrEccEqFlux 
from few.trajectory.ode.base import get_ode_properties 
from few.trajectory.inspiral import EMRIInspiral 

### amplitude
from few.amplitude.romannet import RomanAmplitude   
from few.amplitude.ampinterp2d import AmpInterpSchwarzEcc
from few.amplitude.ampinterp2d import AmpInterpKerrEccEq 
#from few.amplitude.ampinterp2d import AmpInterpKerrGeneric
from few.amplitude.romannet import RomanAmplitude
from few.amplitude.ampinterp2d import AmpInterpKerrEccEqv2
from few.amplitude.ampinterp2d import AmpInterpKerrEccEqExtended 

### summation 
from few.summation.interpolatedmodesum import CubicSplineInterpolant 
from few.summation.interpolatedmodesum import InterpolatedModeSum

### waveform 
from few.waveform import FastKerrEccentricEquatorialFlux
from few.waveform import GenerateEMRIWaveform  
from few.waveform import FastSchwarzschildEccentricFluxBicubic
from few.waveform import FastKerrEccentricEquatorialFluxExtended


# Import ASD LISA curve 
data = np.loadtxt(get_file_manager().get_file("LPA.txt"), skiprows=1)
data[:, 1] = data[:, 1] ** 2
get_sensitivity = CubicSpline(*data.T)

# produce sensitivity function
noise = np.genfromtxt(get_file_manager().get_file("LPA.txt"), names=True)  # LISA PSD
f, PSD = (
    np.asarray(noise["f"], dtype=np.float64),
    np.asarray(noise["ASD"], dtype=np.float64) ** 2,
)
sens_fn = CubicSplineInterpolant(f, PSD) 

def inner_product(x, y, psd):
    return 4 * np.real(np.sum(np.conj(x) * y / psd)) 


###--- Commands and Configurations ---### 
cfg_set = few.get_config_setter(reset=True) 
cfg_set.set_log_level("info") 