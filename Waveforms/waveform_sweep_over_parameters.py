### === Waveform sweep over parameters (GPU / long run) ===
# Generates FEW time-domain waveforms (FastKerrEccentricEquatorialFluxExtended) for a set of
# parameter points [a, e0, p0, theta, m1, m2] ("simple", "grid" or "random", parameters_option)
# and compares, for each point and each Planck-taper setting (TAPER_CYCLES_LIST):
#   * the waveform with all modes (reference) against the waveforms with the modes selected
#     at each power threshold kappa (thresholds)            -> mismatch_by_taper, num_modes_kept,
#   * the reference against the old mode set l <= 10, |n| <= 55 -> l10_n55_mismatch_by_taper,
#   * the SNRs of both                                       -> snr_full_by_taper, snr_10_55_by_taper.
# Matches are maximised over an overall phase (and a time shift if TIME_MAXIMIZE).
# With [waveform_sweep] calculate_eff_snr = true in Waveforms/config.toml, the effective SNR
# from the LISA-weighted integrated mode powers is also saved (snr_eff_full, snr_eff_10_55).
#
# Output: one HDF5 file, Data/waveform_data/<output_file_name> ([waveform_sweep] in
# Waveforms/config.toml), separate from the paper data files. To analyse it, point
# [waveform_snr_runs] data_file_name (and/or kappa0_data_file_name) at it.
# An existing file is never overwritten unless overwrite = true.
#
# Usage (from any directory; a GPU is recommended):
#   python Waveforms/waveform_sweep_over_parameters.py

from pathlib import Path
import sys
import time
import gc
import traceback
import h5py
import numpy as np 
import matplotlib.pyplot as plt 
from scipy.interpolate import CubicSpline

# Project root on sys.path (for src.SearchCode.trajectory_analysis, used for the effective SNR)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Import Few and print versions and locations. 
import few
print(rf"Few version: {few.__version__}")
print(rf"Few module location: {few.__file__}") 

from few.waveform import GenerateEMRIWaveform
from few.utils.constants import MTSUN_SI, YRSID_SI
from few.utils.geodesic import get_separatrix
from few import get_file_manager
from few.summation.interpolatedmodesum import CubicSplineInterpolant
from few.utils.constants import GM_SUN, PARSEC, SPEED_OF_LIGHT
from few.amplitude.ampinterp2d import AmpInterpKerrEccEqExtended
from few.trajectory.inspiral import EMRIInspiral
from few.trajectory.ode.flux import KerrEccEqFlux
from few.utils.ylm import GetYlms

from src.AnalysisCode.global_utility_functions import require_new_files
from Waveforms.config import (
    CALCULATE_EFF_SNR,
    EFF_SNR_AMPLITUDE_FILE,
    EFF_SNR_DISTANCE_GPC,
    EFFECTIVE_SNR_DATASETS,
    OVERWRITE,
    SWEEP_OUTPUT_FILE,
)

# Import ASD LISA curve 
lpa_file_path = get_file_manager().get_file("LPA.txt")
data = np.loadtxt(lpa_file_path, skiprows=1)
data[:, 1] = data[:, 1] ** 2
get_sensitivity = CubicSpline(*data.T)

# Produce sensitivity function
noise = np.genfromtxt(lpa_file_path, names=True)  # LISA PSD
f, PSD = (
    np.asarray(noise["f"], dtype=np.float64),
    np.asarray(noise["ASD"], dtype=np.float64) ** 2,
)
sens_fn = CubicSplineInterpolant(f, PSD) 


SECONDS_PER_YEAR = YRSID_SI


def inner_product(x, y, psd=None, xp=np):
    if psd is None:
        psd = 1.0

    return 4 * xp.real(xp.sum(xp.conj(x) * y / psd))


# Function to calculate effective SNR at a given luminosity distance for two polarizations
def compute_snr(total_power, m1, m2, distance_gpc=None):
    if distance_gpc is None:
        distance_gpc = 1.0
    mu = (m1 * m2) / (m1 + m2)
    SNR_CONVERSION_1GPC = GM_SUN / (1e9 * PARSEC * SPEED_OF_LIGHT**2)
    snr2 = ( 2.0 * (SNR_CONVERSION_1GPC ** 2) * (mu ** 2) * (1.0 / distance_gpc ** 2) * total_power)
    snr = np.sqrt(snr2)
    return snr


def complex_overlap(x, y, psd=None, xp=np):
    """Noise-weighted inner product WITHOUT the real part.

    <x|y> = 4 sum conj(x) y / psd. Its magnitude, maximised over an overall
    phase, is |<x|y>|; the real part alone (inner_product) is the zero-phase
    value and penalises any constant phase offset between two waveforms.

    The integrand is accumulated in complex128 -- the waveforms are stored in
    float32, and a naive single-precision sum over ~1e7 bins loses ~1%, which
    would make even a waveform's self-match differ from 1.
    """
    if psd is None:
        psd = 1.0
    integrand = (xp.conj(x) * y / psd).astype(xp.complex128)
    return 4 * xp.sum(integrand)


def _overlap_pair(res_a, res_b, xp=np):
    """Combined plus+cross complex overlap using res_b's PSD."""
    psd = res_b["psd"]
    return (
        complex_overlap(res_a["fft_plus"], res_b["fft_plus"], psd, xp)
        + complex_overlap(res_a["fft_cross"], res_b["fft_cross"], psd, xp)
    )


def phase_maximized_match(res_a, res_b, xp=np, optimize=True):
    """Match maximised over a single common overall phase (analytic, cheap).

    Plus and cross share one physical phase phi0, so we form the combined
    complex overlap of both polarisations and take its magnitude:
        match = |<a+|b+> + <ax|bx>| / sqrt(<a|a> <b|b>)
    Norms are recomputed from the same arrays (not the stored float32
    snr_squared) so the numerator and denominator are consistent and the
    self-match is exactly 1. Bounded by 1 (Cauchy-Schwarz).

    With optimize=False the real part is used instead of the magnitude, i.e.
    the zero-phase (unmaximised) match.
    """
    if optimize:
        num = xp.abs(_overlap_pair(res_a, res_b, xp))
    else:
        num = xp.real(_overlap_pair(res_a, res_b, xp))
    norm_a = xp.real(_overlap_pair(res_a, res_a, xp))
    norm_b = xp.real(_overlap_pair(res_b, res_b, xp))
    return num / xp.sqrt(norm_a * norm_b)


def time_phase_maximized_match(res_a, res_b, xp=np):
    """Match maximised over a common overall phase AND a common time shift.

    The matched-filter series z(t) = 4 sum_f conj(a) b / S e^{2pi i f t} is
    built by inverse-FFTing the one-sided integrand; its peak magnitude is the
    phase- and time-maximised overlap. Both polarisations share (phi0, t0), so
    their integrands are summed before the transform. Norms recomputed in
    complex128 from the arrays, as in phase_maximized_match.
    """
    psd = res_b["psd"]
    q = (xp.conj(res_a["fft_plus"]) * res_b["fft_plus"] / psd).astype(xp.complex128)
    q += (xp.conj(res_a["fft_cross"]) * res_b["fft_cross"] / psd).astype(xp.complex128)

    m = q.size
    nfft = 1 << int(np.ceil(np.log2(2 * m)))
    Q = xp.zeros(nfft, dtype=xp.complex128)
    Q[:m] = q
    z = xp.fft.ifft(Q) * nfft  # = sum_f q_f e^{2pi i f t}; z[0] is the zero-lag value
    num = 4 * xp.abs(z).max()

    norm_a = xp.real(_overlap_pair(res_a, res_a, xp))
    norm_b = xp.real(_overlap_pair(res_b, res_b, xp))
    return num / xp.sqrt(norm_a * norm_b)


def _array_module(arr):
    """Return cupy if arr lives on the GPU, else numpy."""
    try:
        import cupy as cp
    except ImportError:
        return np
    return cp.get_array_module(arr)


def compute_match(res_a, res_b, time_maximize=False, xp=None):
    """Return the (phase- or phase+time-) maximised match between two results.

    xp defaults to the array module of res_a's FFT arrays, so device-resident
    results are matched on the GPU. Returned as a host float.
    """
    if xp is None:
        xp = _array_module(res_a["fft_plus"])
    if time_maximize:
        return float(time_phase_maximized_match(res_a, res_b, xp=xp))
    return float(phase_maximized_match(res_a, res_b, xp=xp))


def required_dt(m1, m2, a, xI0):
    risco = get_separatrix(a, 0, xI0)
    Omega_ISCO = 1.0 / (risco ** 1.5 + a) / MTSUN_SI / (m1 + m2)
    f_ISCO = Omega_ISCO / (2.0 * np.pi)
    f_max = 24 * f_ISCO
    f_nyquist = 2.0 * f_max
    dt = 1.0 / f_nyquist
    dt *= 0.25  # Safety factor to ensure we sample above Nyquist
    return dt


def planck_taper_rise(n, xp=np):
    """Planck-taper rising edge of n samples, going smoothly from 0 to 1.

    C-infinity at both ends, so the leakage it introduces falls off faster than
    any power of frequency (a cosine/Tukey edge only falls off as a power law).
    """
    if n < 2:
        return xp.ones(max(n, 0))
    x = xp.arange(n, dtype=xp.float64) / (n - 1)
    w = xp.zeros(n)
    inner = (x > 0) & (x < 1)
    xi = x[inner]
    # exponent can overflow to +inf near x=0, which correctly gives w=0
    with np.errstate(over="ignore"):
        w[inner] = 1.0 / (1.0 + xp.exp(1.0 / xi - 1.0 / (1.0 - xi)))
    w[x >= 1] = 1.0
    return w


def get_taper_info(td_wave_generator):
    """Signal end time and (2,2) frequency at each end, from the last trajectory.

    Must be read right after a waveform call, since the generator only keeps
    the most recent trajectory.
    """
    wg = td_wave_generator.waveform_generator
    t_end = float(wg.end_time)
    f_phi = wg.inspiral_generator.inspiral_generator.eval_integrator_derivative_spline(
        np.array([0.0, t_end]), order=1
    )[:, 3] / (2.0 * np.pi)
    f22 = 2.0 * np.abs(np.asarray(f_phi))
    return {"t_end": t_end, "f22_start": float(f22[0]), "f22_end": float(f22[1])}


def taper_waveform(h_list, taper_info, dt, taper_cycles=10, xp=np):
    """Taper the start and end of the signal in place with Planck edges.

    The waveform is cut sharply at t=0, at T (if the inspiral outlasts it) and
    at plunge. Those steps leak a ~1/f^2 tail into the LISA bucket, which for
    sources below the bucket can dominate the noise-weighted inner product and
    is invisible to the mode selector. Each edge is tapered over `taper_cycles`
    cycles of the (2,2) frequency at that end, so the taper depends only on the
    trajectory and is identical for every mode selection compared.
    """
    n_sig = min(int(taper_info["t_end"] / dt) + 1, len(h_list[0]))
    n_start = min(int(taper_cycles / taper_info["f22_start"] / dt), n_sig // 2)
    n_end = min(int(taper_cycles / taper_info["f22_end"] / dt), n_sig // 2)

    rise = planck_taper_rise(n_start, xp=xp)
    fall = planck_taper_rise(n_end, xp=xp)[::-1]
    for h in h_list:
        h[:n_start] *= rise
        h[n_sig - n_end:n_sig] *= fall
    return n_start * dt, n_end * dt


def generate_td_waveform(
    a, p0, e0,
    td_wave_generator,
    xI0=1.0, m1=1e6, m2=10.0, theta=0.98*np.pi/2.0,
    threshold_select=1e-5, T_pad=5.0,
    dt_time=5.0, verbose=True,
    mode_selection=None, max_samples=int(1e8),
):
    """Generate the time-domain waveform once; post-process with td_to_fd.

    h_plus/h_cross stay on the generator's device. taper_info is captured here
    because the generator only remembers its latest trajectory.
    """
    dt = required_dt(m1, m2, a, xI0)
    if dt_time is not None:
        if dt < dt_time:
            print(rf"Warning: dt ({dt:.4e}) is less than dt_time ({dt_time:.4e}). Using dt_time instead.")
            dt = dt_time

    print(rf"Using dt = {dt:.4e} seconds for waveform generation.")

    # T_pad is an upper limit on duration (signal may plunge sooner), but guard
    # against the worst case still blowing up memory when dt is small.
    max_samples_at_full_duration = T_pad * SECONDS_PER_YEAR / dt
    if max_samples_at_full_duration > max_samples:
        raise ValueError(
            rf"Estimated array length at full T_pad ({max_samples_at_full_duration:.3e}) "
            rf"exceeds max_samples ({max_samples:.3e}) for dt={dt:.4e}; "
            rf"skipping to avoid a potential memory blowup."
        )
    dist = 1.0

    qS = theta 
    phiS = np.pi / 2.0  
    qK = 0.0 
    phiK = 1.30574 

    Phi_phi0 = np.pi / 3.0
    Phi_theta0 = 0.0
    Phi_r0 = 0.0 

    params = [m1, m2, a, p0, e0, xI0, dist, qS, phiS, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0]  

    # Conditionally set mode selection vs power threshold
    waveform_kwargs = {
        "T": T_pad,
        "dt": dt,
    }

    if mode_selection is not None:
        waveform_kwargs["mode_selection"] = mode_selection
    else:
        waveform_kwargs["mode_selection_threshold"] = threshold_select

    # Use cupy instead of numpy for the array math below when the generator
    # isn't running on the CPU backend.
    xp = td_wave_generator.waveform_generator.backend.xp

    start_wv = time.time()
    data_channels_td = td_wave_generator(*params, **waveform_kwargs)
    num_modes_kept = td_wave_generator.waveform_generator.num_modes_kept
    print(f"Number of modes kept in waveform: {num_modes_kept}")
    if verbose:
        print(f"Time taken to generate the TD signal: {time.time() - start_wv:.4f} seconds")

    # Keep native precision (float64) so mismatches below ~1e-6 are resolvable
    h_plus = data_channels_td[0]
    h_cross = data_channels_td[1]

    if verbose:
        non_zero_indices = xp.where(h_plus != 0)[0]
        if len(non_zero_indices) > 0:
            start_flatline_idx = int(xp.max(non_zero_indices)) + 1
            signal_duration_approx_yr = dt * start_flatline_idx / SECONDS_PER_YEAR
            print(rf"Signal is approximately {signal_duration_approx_yr:.5f} years in duration.")

    return {
        "h_plus": h_plus,
        "h_cross": h_cross,
        "dt": dt,
        "num_modes_kept": num_modes_kept,
        "taper_info": get_taper_info(td_wave_generator),
        "xp": xp,
    }


_PSD_CACHE = {}


def _psd_on_grid(sensitivity_function, pos_freq, n, dt):
    """PSD / df on the rfft grid, reused while (n, dt) is unchanged.

    Every waveform at a parameter point shares the grid, and the spline
    evaluation is the largest temporary in td_to_fd, so evaluate it once and
    share the array. Only the latest grid is kept. Callers must not modify it.
    """
    key = (id(sensitivity_function), n, dt)
    if key not in _PSD_CACHE:
        _PSD_CACHE.clear()
        _PSD_CACHE[key] = sensitivity_function(pos_freq) * (n * dt)  # / df
    return _PSD_CACHE[key]


def td_to_fd(
    td, taper_cycles=10, sensitivity_function=None,
    verbose=True, plot_figure=False, return_fft_waveform=True,
):
    """Taper (on a copy) and FFT a generate_td_waveform result.

    Cheap relative to generation, so one TD waveform can be post-processed
    with several taper settings. taper_cycles=None disables the taper.
    """
    xp, dt = td["xp"], td["dt"]
    num_modes_kept = td["num_modes_kept"]
    h_plus, h_cross = td["h_plus"], td["h_cross"]

    # Smoothly taper the artificial start and the end (T cut or plunge) so their
    # spectral leakage doesn't dominate the inner product.
    if taper_cycles is not None:
        h_plus, h_cross = h_plus.copy(), h_cross.copy()
        tau_start, tau_end = taper_waveform(
            [h_plus, h_cross], td["taper_info"], dt, taper_cycles=taper_cycles, xp=xp
        )
        if verbose:
            print(rf"Tapered start over {tau_start / 86400:.3f} d and end over {tau_end / 86400:.3f} d.")

    # Strictly positive frequencies only. rfft of a real series gives exactly the
    # f > 0 bins of the full fft without building the negative half; for even
    # length the last rfft bin is Nyquist, which fftfreq labels negative, so drop it.
    n = len(h_plus)
    n_pos = (n - 1) // 2
    pos_fft_plus = xp.fft.rfft(h_plus)[1 : n_pos + 1]
    pos_fft_cross = xp.fft.rfft(h_cross)[1 : n_pos + 1]
    pos_fft_plus *= dt
    pos_fft_cross *= dt
    pos_freq = xp.fft.rfftfreq(n, dt)[1 : n_pos + 1]

    df = 1.0 / (n * dt)

    if sensitivity_function is None:
        td_td_thresh = inner_product(pos_fft_plus, pos_fft_plus, xp=xp)
        td_td_thresh += inner_product(pos_fft_cross, pos_fft_cross, xp=xp)
        psd_LISA = None
    else:
        psd_LISA = _psd_on_grid(sensitivity_function, pos_freq, n, dt)
        td_td_thresh = inner_product(pos_fft_plus, pos_fft_plus, psd_LISA, xp=xp)
        td_td_thresh += inner_product(pos_fft_cross, pos_fft_cross, psd_LISA, xp=xp)

    SNR_estimate = xp.sqrt(xp.maximum(0.0, td_td_thresh))

    # FFT/PSD arrays stay on the backend device so compute_match runs on the GPU
    # when available; only plotting and the time-domain output go to the host.
    to_host = xp.asnumpy if xp is not np else (lambda arr: arr)
    td_td_thresh = float(td_td_thresh)
    SNR_estimate = float(SNR_estimate)
    df = float(df)

    if plot_figure:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        min_idx, max_idx = (0, 500)
        y_arr0 = to_host(h_plus[min_idx : max_idx])
        y_arr1 = to_host(h_cross[min_idx : max_idx])
        x_arr = np.arange(0, len(y_arr0), 1) 
        
        ax1.plot(x_arr, y_arr0, label="Real") 
        ax1.plot(x_arr, y_arr1, label="Imag.") 
        ax1.legend(loc="best")
        ax1.set_title("Time Domain Signal")
        ax1.grid(True)

        max_plot_points = 50000
        stride = max(1, len(pos_freq) // max_plot_points)
        plot_freq = to_host(pos_freq[::stride])
        plot_fft_sq = to_host(xp.abs(pos_fft_plus[::stride]) ** 2)

        ax2.loglog(plot_freq, plot_fft_sq) 
        if sensitivity_function is not None:
            ax2.loglog(plot_freq, sensitivity_function(plot_freq)) 
            
        ax2.set_ylabel(r"$| {\rm DFT} [h_{+}]|^2$")
        ax2.set_xlabel(r"$f$ [Hz]")
        ax2.set_xlim(1e-4, 1e-1) 
        ax2.set_title("Frequency Domain Spectrum")
        ax2.grid(True)
        
        fig.suptitle(f"EMRI Waveform Analysis (SNR: {SNR_estimate:.2f})", fontsize=14, y=0.98)
        plt.show() 
        plt.close(fig) 
        del fig, ax1, ax2
    
    if return_fft_waveform:
        return {
            "fft_plus": pos_fft_plus,
            "fft_cross": pos_fft_cross,
            "psd": psd_LISA,
            "snr_squared": SNR_estimate**2,
            "snr": SNR_estimate,
            "dt": dt,
            "df": df,
            "num_modes_kept": num_modes_kept,
        }
    else:
        return {
            "h_plus": to_host(h_plus),
            "h_cross": to_host(h_cross),
            "snr": SNR_estimate,
            "dt": dt,
            "num_modes_kept": num_modes_kept,
        }


def generate_waveform(
    a, p0, e0,
    td_wave_generator,
    xI0=1.0, m1=1e6, m2=10.0, theta=0.98*np.pi/2.0,
    threshold_select=1e-5, T_pad=5.0,
    dt_time=5.0, verbose=True, plot_figure=False,
    sensitivity_function=None, return_fft_waveform=True,
    mode_selection=None, max_samples=int(1e8),
    taper_cycles=10,
):
    """Generate one waveform and post-process it with a single taper setting."""
    td = generate_td_waveform(
        a, p0, e0, td_wave_generator,
        xI0=xI0, m1=m1, m2=m2, theta=theta,
        threshold_select=threshold_select, T_pad=T_pad,
        dt_time=dt_time, verbose=verbose,
        mode_selection=mode_selection, max_samples=max_samples,
    )
    return td_to_fd(
        td, taper_cycles=taper_cycles, sensitivity_function=sensitivity_function,
        verbose=verbose, plot_figure=plot_figure, return_fft_waveform=return_fft_waveform,
    )


# ===========================
# Waveform Generator Initialization

load_generator_bool = True     
gen_name = "FastKerrEccentricEquatorialFluxExtended" 
full_modes = None

if load_generator_bool: 
    print("Loading in waveform generator...") 
    st_ttt = time.time() 
    try:
        if 'td_gen' in locals():
            del td_gen
            print("Waveform generator deleted ...") 
    except Exception as e:
        print(f"Notice during generator release: {e}")

    td_gen = GenerateEMRIWaveform(
        gen_name,
        sum_kwargs=dict(pad_output=True, odd_len=True), 
        return_list=True,
        mode_selector_kwargs=dict(sensitivity_fn=sens_fn),
    ) 

    try:
        full_modes = np.array([
            td_gen.waveform_generator.mode_selector.amplitude_generator.l_arr_no_mask, 
            td_gen.waveform_generator.mode_selector.amplitude_generator.m_arr_no_mask, 
            td_gen.waveform_generator.mode_selector.amplitude_generator.k_arr_no_mask, 
            td_gen.waveform_generator.mode_selector.amplitude_generator.n_arr_no_mask,
        ]).T  
    except:
         full_modes = np.array([
            td_gen.waveform_generator.mode_selector.amplitude_generator.l_arr_no_mask.get(), 
            td_gen.waveform_generator.mode_selector.amplitude_generator.m_arr_no_mask.get(), 
            td_gen.waveform_generator.mode_selector.amplitude_generator.k_arr_no_mask.get(), 
            td_gen.waveform_generator.mode_selector.amplitude_generator.n_arr_no_mask.get(),
        ]).T         
    
    print(f"Waveform generator loaded in {time.time() - st_ttt:.4f} seconds") 
    print(f"Shape of full_modes: {np.shape(full_modes)}")
    gc.collect() 
    print(rf"The current generator is: {gen_name}")
else: 
    print("No generator is being loaded currently.")    


def build_mode_list(full_modes_arr, box=None):
    if full_modes_arr is None:
        return []
    modes = []
    for l, m, k, n in full_modes_arr.astype(int):
        if k != 0 or m < 0 or m > l:
            continue
        if box is not None: 
            if not (box["l_min"] <= l <= box["l_max"]):
                continue
            if abs(n) > box["n_max"]:
                continue
        modes.append((int(l), int(m), int(k), int(n)))
    return sorted(set(modes))


full_modes_list = build_mode_list(full_modes, box=None)

box_small = {
    "name": "small_box",
    "l_min": 2,
    "l_max": 10,
    "n_max": 55,
}

small_modes_list = build_mode_list(full_modes, box=box_small) 

print(f"Full modes count: {len(full_modes_list)}")
print(f"Small box modes count: {len(small_modes_list)}") 


# ===========================
# Parameter Grid Setup

import itertools 

theta = 0.98 * np.pi / 2.0
xI0 = 1.0

m1_range = np.linspace(1e5, 4e7, 3)
m2_range = np.linspace(10.0, 100.0, 3) 
a_range = np.linspace(-0.998, 0.998, 3)
e0_range = np.linspace(0.0, 0.8, 3)
dp0_range = np.linspace(0.1, 7.0, 3)

parameter_list = []
for a_temp, e_temp, dp0_val, m1_val, m2_val in itertools.product(
    a_range, e0_range, dp0_range, m1_range, m2_range
):
    pmin = td_gen.waveform_generator.inspiral_generator.func.bounds_p(a=a_temp, e=e_temp, x=xI0)[0]
    p0_val = pmin + dp0_val
    parameter_list.append([a_temp, e_temp, p0_val, theta, m1_val, m2_val])

parameter_array_grid = np.array(parameter_list)
print("Shape of final parameter grid array:", parameter_array_grid.shape)

parameters_option = "random"  # Options: "simple" or "grid" or "random"

parameters_simple = [
    [0.350, 0.200, 7.0, 0.98*np.pi/2.0, 1e6, 10.0], # [a, e0, p0, theta, m1, m2]
    [0.990, 0.350, 2.2, 0.98*np.pi/2.0, 5e6, 15.0],
    # [0.995, 0.250, 4.0, 0.98*np.pi/2.0, 1e7, 10.0],
    # [0.350, 0.775, 4.0, 0.98*np.pi/2.0, 1e6, 10.0],
    # [0.980, 0.795, 7.0, 0.98*np.pi/2.0, 1e7, 10.0],
]

if parameters_option == "simple":
    parameters_test = parameters_simple
elif parameters_option == "grid":
    parameters_test = parameter_array_grid
elif parameters_option == "random":
    num_random_samples = 5000
    np.random.seed(42)  # For reproducibility
    a_vals = np.random.uniform(-0.998, 0.998, num_random_samples)
    e0_vals = np.random.uniform(0.0, 0.8, num_random_samples)
    dp0_vals = np.random.uniform(0.1, 7.0, num_random_samples)
    m1_vals = np.random.uniform(1e5, 4e7, num_random_samples)
    m2_vals = np.random.uniform(10.0, 100.0, num_random_samples)
    theta_vals = np.random.uniform(0.9 * np.pi / 2.0, 1.1 * np.pi / 2.0, num_random_samples)
    parameters_test = []
    for a_temp, e_temp, dp0_val, m1_val, m2_val, theta_val in zip(
        a_vals, e0_vals, dp0_vals, m1_vals, m2_vals, theta_vals
    ):
        pmin = td_gen.waveform_generator.inspiral_generator.func.bounds_p(a=a_temp, e=e_temp, x=xI0)[0]
        p0_val = pmin + dp0_val
        parameters_test.append([a_temp, e_temp, p0_val, theta_val, m1_val, m2_val])
else:
    raise ValueError(f"Parameters option '{parameters_option}' not recognized")     

thresholds = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
eps_array = thresholds

# Maximise the match over an overall phase (always) and, if True, also over a
# time shift. Phase maximisation removes the spurious penalty from a constant
# phase-convention offset between two mode sets; time maximisation additionally
# removes a sub-sample merger-time offset (costs a large IFFT per comparison).
TIME_MAXIMIZE = False

# Planck-taper each end of the signal over this many (2,2) cycles before the FFT;
# None means no taper. Every setting is applied to the same time-domain waveforms
# (each mode selection is generated once), so extra entries only cost FFTs.
TAPER_CYCLES_LIST = [None, 2, 5, 10, 20]

# Keep the reference ("all" modes) FFT for every taper setting instead of
# re-FFTing it for each comparison. Faster, but holds ~20*N bytes per taper
# setting on the device (N = time samples, up to max_samples); set False if the
# GPU runs out of memory.
CACHE_REFERENCE_FD = True

# Effective SNR (mode-power proxy for the waveform SNR), toggled by [waveform_sweep]
# calculate_eff_snr in Waveforms/config.toml (CALCULATE_EFF_SNR, default False): the amplitude
# file is loaded and, for every parameter point, the LISA noise-weighted integrated mode powers
# are computed with parameters_to_powers() (src/SearchCode/trajectory_analysis.py) and turned
# into the two-polarisation effective SNR with compute_snr(), for
#   * all modes                       -> dataset snr_eff_full  (vs snr_full_by_taper)
#   * the box l <= 10, |n| <= 55      -> dataset snr_eff_10_55 (vs snr_10_55_by_taper)
# each of shape (num_params,), compared with the waveform SNR in waveform_data_analysis.py
# and plot_effective_vs_full_snr.py. Dataset names from config.toml (EFFECTIVE_SNR_DATASETS).
EFF_SNR_BOX = {"l_max": 10, "n_max": 55}  # same box as small_modes_list (box_small)

# Output: Data/waveform_data/<output_file_name> ([waveform_sweep] in config.toml), kept separate
# from the paper data files; set [waveform_snr_runs] data_file_name to it to analyse it.
OUTPUT_HDF5_PATH = SWEEP_OUTPUT_FILE

# ===========================
# Initialize Output Arrays with NaNs

if __name__ == "__main__":
    # Never overwrite saved waveform data (checked before the sweep; also creates the folder)
    require_new_files(OUTPUT_HDF5_PATH, OVERWRITE, "The waveform data file")

    num_params = len(parameters_test)
    num_eps = len(eps_array)
    num_tapers = len(TAPER_CYCLES_LIST)
    taper_labels = ["none" if tc is None else f"{tc} cycles" for tc in TAPER_CYCLES_LIST]

    mismatch_by_taper = np.full((num_params, num_tapers, num_eps), np.nan, dtype=np.float64)
    l10_n55_mismatch_by_taper = np.full((num_params, num_tapers), np.nan, dtype=np.float64)
    snr_full_by_taper = np.full((num_params, num_tapers), np.nan, dtype=np.float64)
    snr_10_55_by_taper = np.full((num_params, num_tapers), np.nan, dtype=np.float64)
    num_modes_kept_array = np.full((num_params, num_eps), -1, dtype=np.int64)
    snr_eff_full_array = np.full(num_params, np.nan, dtype=np.float64)   # all modes
    snr_eff_10_55_array = np.full(num_params, np.nan, dtype=np.float64)  # l <= 10, |n| <= 55

    # Modules for the effective SNR (only loaded if needed: the amplitude file takes a lot of RAM)
    if CALCULATE_EFF_SNR:
        from src.SearchCode.trajectory_analysis import parameters_to_powers

        print("Loading trajectory, amplitude and Ylm modules for the effective SNR...")
        st_eff = time.time()
        eff_traj = EMRIInspiral(func=KerrEccEqFlux)
        eff_amp = AmpInterpKerrEccEqExtended(
            **({"filename": EFF_SNR_AMPLITUDE_FILE} if EFF_SNR_AMPLITUDE_FILE else {})
        )
        eff_ylm = GetYlms(lmax=np.max(eff_amp.lmax))
        print(f"Effective SNR modules loaded in {time.time() - st_eff:.4f} seconds")

    xp_backend = td_gen.waveform_generator.backend.xp  # cupy on GPU backends

    td_kwargs = dict(xI0=1.0, T_pad=5.0, dt_time=None, verbose=False)  # dt from f_max
    fd_kwargs = dict(sensitivity_function=sens_fn, return_fft_waveform=True, verbose=False)

    start_time = time.time()
    print("\nBeginning parameter sweep...")

    for i, param_temp in enumerate(parameters_test):
        print(f"\n[{i+1}/{num_params}] Assessing parameters: {param_temp}")
        a_temp, e0_temp, p0_temp, theta_temp, m1_temp, m2_temp = param_temp
        src = dict(m1=m1_temp, m2=m2_temp, theta=theta_temp)

        # Effective SNR from the LISA noise-weighted integrated mode powers (same parameters,
        # trajectory duration T_pad, phi = phiS = pi/2 and distance as the waveforms)
        if CALCULATE_EFF_SNR:
            try:
                powers_eff, modes_eff, _ = parameters_to_powers(
                    a_temp, e0_temp, p0_temp, theta_temp, m1_temp, m2_temp,
                    eff_traj, eff_amp, eff_ylm,
                    phi=np.pi / 2.0, xI0=td_kwargs["xI0"],
                    PSD_curve="LISA", sensitivity_function=sens_fn,
                    T_duration_pad=td_kwargs["T_pad"],
                    aggregate_bool=True, verbose=False,
                )
                finite_eff = np.isfinite(powers_eff)
                # Mask of the box l <= 10, |n| <= 55 (modes_eff rows are [l, m, k, n])
                box_eff = ((modes_eff[:, 0] <= EFF_SNR_BOX["l_max"])
                           & (np.abs(modes_eff[:, 3]) <= EFF_SNR_BOX["n_max"]))
                total_power_eff = np.sum(powers_eff[finite_eff])
                total_power_eff_10_55 = np.sum(powers_eff[finite_eff & box_eff])
                snr_eff_full_array[i] = compute_snr(
                    total_power_eff, m1_temp, m2_temp, distance_gpc=EFF_SNR_DISTANCE_GPC
                )
                snr_eff_10_55_array[i] = compute_snr(
                    total_power_eff_10_55, m1_temp, m2_temp, distance_gpc=EFF_SNR_DISTANCE_GPC
                )
                print(f"    Effective SNR: full {snr_eff_full_array[i]:.4e}, "
                      f"l<=10 |n|<=55 {snr_eff_10_55_array[i]:.4e}")
            except Exception as e_eff:
                print(f"    Failed effective SNR evaluation: {e_eff}")

        try:
            print("    Attempting to generate full waveform...")
            ref_td = generate_td_waveform(
                a_temp, p0_temp, e0_temp, td_gen, **src, **td_kwargs,
                threshold_select=None, mode_selection='all',
            )
            ref_fd = [None] * num_tapers

            def reference_fd(k):
                if ref_fd[k] is not None:
                    return ref_fd[k]
                res = td_to_fd(ref_td, taper_cycles=TAPER_CYCLES_LIST[k], **fd_kwargs)
                if CACHE_REFERENCE_FD:
                    ref_fd[k] = res
                return res

            for k in range(num_tapers):
                res = reference_fd(k)
                snr_full_by_taper[i, k] = res["snr"]
                # sanity check: the reference matched against itself must be ~machine zero
                self_mismatch = 1.0 - compute_match(res, res, TIME_MAXIMIZE, xp=xp_backend)
                print(f"    taper {taper_labels[k]:>10s}: SNR {res['snr']:.4e}, self-mismatch {self_mismatch:.1e}")
                del res
            if CACHE_REFERENCE_FD:
                del ref_td  # every FFT we need is cached; free the time series

            def compare_all_tapers(cur_td):
                """Mismatch and SNR of cur_td against the reference, per taper."""
                out = []
                for k, tc in enumerate(TAPER_CYCLES_LIST):
                    cur_fd = td_to_fd(cur_td, taper_cycles=tc, **fd_kwargs)
                    mm = 1.0 - compute_match(cur_fd, reference_fd(k), TIME_MAXIMIZE, xp=xp_backend)
                    out.append((mm, cur_fd["snr"]))
                    del cur_fd
                return out

            # Iterate through thresholds; each waveform generated once, compared per taper
            for j, eps_temp in enumerate(eps_array):
                try:
                    print(f"    Generating waveform with threshold {eps_temp}...")
                    cur_td = generate_td_waveform(
                        a_temp, p0_temp, e0_temp, td_gen, **src, **td_kwargs,
                        threshold_select=eps_temp, mode_selection=None,
                    )
                    num_modes_kept_array[i, j] = cur_td["num_modes_kept"]
                    for k, (mm, _) in enumerate(compare_all_tapers(cur_td)):
                        mismatch_by_taper[i, k, j] = mm
                    print("        Mismatch by taper: " + ", ".join(
                        f"{lab} {mismatch_by_taper[i, k, j]:.3e}" for k, lab in enumerate(taper_labels)))
                    del cur_td
                except Exception as e_thresh:
                    print(f"        Failed for threshold {eps_temp}: {e_thresh}")

            # Comparison for l<=10; abs(n)<=55 box
            try:
                print("    Generating small-box waveform (l<=10, |n|<=55)...")
                cur_td = generate_td_waveform(
                    a_temp, p0_temp, e0_temp, td_gen, **src, **td_kwargs,
                    threshold_select=None, mode_selection=small_modes_list,
                )
                for k, (mm, snr) in enumerate(compare_all_tapers(cur_td)):
                    l10_n55_mismatch_by_taper[i, k] = mm
                    snr_10_55_by_taper[i, k] = snr
                print("        Mismatch by taper: " + ", ".join(
                    f"{lab} {l10_n55_mismatch_by_taper[i, k]:.3e}" for k, lab in enumerate(taper_labels)))
                del cur_td
            except Exception as e_box:
                print(f"    Failed small-box evaluation: {e_box}")

            ref_fd.clear()
            if not CACHE_REFERENCE_FD:
                del ref_td

        except Exception as e:
            print(f"    [ERROR] Parameter combination {param_temp} failed during evaluation.")
            print(f"    Details: {e}")
            traceback.print_exc()

        gc.collect()
        if xp_backend is not np:
            xp_backend.get_default_memory_pool().free_all_blocks()

    print(f"\nParameter sweep finished in {time.time() - start_time:.2f} seconds.")

    # ===========================
    # Save Results to HDF5 File

    output_hdf5_path = OUTPUT_HDF5_PATH  # Data/waveform_data/<output_file_name> (config.toml)
    print(f"\nSaving results to HDF5 file: '{output_hdf5_path}'...")

    # legacy 2D/1D datasets hold the untapered results (or the first setting)
    legacy_k = TAPER_CYCLES_LIST.index(None) if None in TAPER_CYCLES_LIST else 0

    with h5py.File(output_hdf5_path, "w") as hf:
        # Core Data Arrays
        hf.create_dataset("parameters", data=np.asarray(parameters_test, dtype=np.float64))
        hf.create_dataset("thresholds", data=eps_array)
        hf.create_dataset(
            "taper_cycles",
            data=np.array([-1 if tc is None else tc for tc in TAPER_CYCLES_LIST], dtype=np.float64),
        )  # -1 = no taper; axis 1 of the *_by_taper datasets
        hf.create_dataset("mismatch_by_taper", data=mismatch_by_taper)  # (param, taper, threshold)
        hf.create_dataset("l10_n55_mismatch_by_taper", data=l10_n55_mismatch_by_taper)  # (param, taper)
        hf.create_dataset("snr_full_by_taper", data=snr_full_by_taper)
        hf.create_dataset("snr_10_55_by_taper", data=snr_10_55_by_taper)
        hf.create_dataset("num_modes_kept", data=num_modes_kept_array)  # (param, threshold)
        if CALCULATE_EFF_SNR:
            # Effective SNR per parameter point (NaN where it failed)
            hf.create_dataset(EFFECTIVE_SNR_DATASETS["full"], data=snr_eff_full_array)    # (param,)
            hf.create_dataset(EFFECTIVE_SNR_DATASETS["10_55"], data=snr_eff_10_55_array)  # (param,)
            hf.attrs["effective_snr_distance_gpc"] = EFF_SNR_DISTANCE_GPC

        hf.create_dataset("mismatch_array", data=mismatch_by_taper[:, legacy_k])
        hf.create_dataset("l10_n55_mismatch_array", data=l10_n55_mismatch_by_taper[:, legacy_k])
        hf.create_dataset("snr_full", data=snr_full_by_taper[:, legacy_k])
        hf.create_dataset("snr_10_55", data=snr_10_55_by_taper[:, legacy_k])

        # Mode Arrays
        if full_modes is not None:
            hf.create_dataset("full_modes", data=np.asarray(full_modes, dtype=np.int32))
        if full_modes_list:
            hf.create_dataset("full_modes_list", data=np.asarray(full_modes_list, dtype=np.int32))
        if small_modes_list:
            hf.create_dataset("small_modes_list", data=np.asarray(small_modes_list, dtype=np.int32))

        # Metadata Attributes
        hf.attrs["generator_name"] = gen_name
        hf.attrs["few_version"] = few.__version__
        hf.attrs["parameters_option"] = parameters_option
        hf.attrs["legacy_datasets_taper_cycles"] = -1 if TAPER_CYCLES_LIST[legacy_k] is None else TAPER_CYCLES_LIST[legacy_k]
        hf.attrs["date_created"] = time.strftime("%Y-%m-%d %H:%M:%S")

    print(f"Successfully saved all datasets to '{output_hdf5_path}'.")
