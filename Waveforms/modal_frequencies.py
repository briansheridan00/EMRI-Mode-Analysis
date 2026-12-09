### === Modal frequency waveforms ===
# Characteristic strain of the strongest individual modes against the LISA noise curve, for
# several primary masses m1 (one stacked panel per m1):
#
#   1. For each m1, the mode powers along the trajectory are computed (parameters_to_powers,
#      LISA PSD) and the top_N most powerful modes are selected.
#   2. Each selected mode is generated on its own in the time domain (FEW), Planck-tapered at
#      both ends, Fourier transformed and turned into the characteristic strain
#      h_c(f) = 2 f |h(f)|. The SNRs of the selected modes are summed in quadrature.
#   3. Plot: h_c(f) of every selected mode coloured by its degree l (one colour band per
#      integer l), with sqrt(f S_n(f)) of LISA, the m1 value and the combined SNR per panel.
#
# The waveform generator, amplitude file and LISA noise file are set under [few] in
# Waveforms/config.toml.
#
# Usage (from any directory):
#   python Waveforms/modal_frequencies.py

from pathlib import Path
import gc
import sys
import time

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import few
from few import get_file_manager
from few.amplitude.ampinterp2d import AmpInterpKerrEccEqExtended
from few.summation.interpolatedmodesum import CubicSplineInterpolant
from few.trajectory.inspiral import EMRIInspiral
from few.trajectory.ode.flux import KerrEccEqFlux
from few.utils.constants import MTSUN_SI
from few.utils.geodesic import get_separatrix
from few.utils.ylm import GetYlms
from few.waveform import GenerateEMRIWaveform

from src.AnalysisCode.global_utility_functions import config_path, load_config, save_figure
from src.AnalysisCode.plotting_functions import PRD_COL_W, apply_plot_style
from src.SearchCode.trajectory_analysis import parameters_to_powers


### === Settings ===
CONFIG = load_config(Path(__file__).with_name("config.toml"))

OVERWRITE = bool(CONFIG["output"].get("overwrite", False))  # replace existing figures
FIG_DIR = config_path(CONFIG["output"].get("figures_dir"), default="Data/Figures/Waveforms") / "ModalFrequencies"
SHOW_PLOTS = True  # plt.show() at the end (figures are saved regardless)

# Waveform generator, amplitude data and LISA noise curve (from config.toml)
gen_name = CONFIG["few"]["waveform_generator"]
AMP_FILENAME = CONFIG["few"]["amplitude_file"]
NOISE_FILENAME = CONFIG["few"].get("noise_file", "LPA.txt")

# Fixed system parameters
m2, a, p0, e0, xI0 = 30.0, 0.95, 4.0, 0.2, 1.0
dist, qS, phiS = 1.0, 0.98 * np.pi / 2.0, np.pi / 2.0
qK, phiK, Phi_phi0, Phi_theta0, Phi_r0 = 0.0, 1.30574, np.pi / 3.0, 0.0, 0.0
theta = np.pi / 2.0  # Inclination angle parameter

T_pad = 0.1  # Observation time in years
dt = 2.0
T_duration_pad_powers = 5.0  # Trajectory duration (years) padded to reach merger for the mode powers
top_N = 10  # Number of most powerful modes per primary mass panel
m1_values = [1e5, 1e6, 1e7]
taper_cycles = 10  # Planck taper length (in cycles of the 22 mode) at each end

# Plot
constant_alpha = 0.85
f_min, f_max = 1e-4, 1.0  # Frequency range (Hz) of the LISA noise curve and the mode spectra


### === LISA sensitivity ===
def load_lisa_sensitivity(noise_filename=NOISE_FILENAME):
    """LISA PSD S_n(f) as a CubicSplineInterpolant (from FEW's LPA.txt ASD by default)."""
    # produce sensitivity function
    noise = np.genfromtxt(get_file_manager().get_file(noise_filename), names=True)  # LISA PSD
    f, PSD = (
        np.asarray(noise["f"], dtype=np.float64),
        np.asarray(noise["ASD"], dtype=np.float64) ** 2,
    )
    return CubicSplineInterpolant(f, PSD)


### === Waveform generator and mode-power modules ===
def load_waveform_generator(sens_fn, gen_name=gen_name, amp_filename=AMP_FILENAME):
    """Time-domain waveform generator (returns [h_plus, h_cross]). Returns (td_gen, full_modes)."""
    print("Loading in waveform generator...")
    st_ttt = time.time()

    td_gen = GenerateEMRIWaveform(
        gen_name,
        sum_kwargs=dict(pad_output=True, odd_len=True),
        return_list=True,
        mode_selector_kwargs=dict(sensitivity_fn=sens_fn),
        amplitude_kwargs={"filename": amp_filename},
    )

    amp_gen = td_gen.waveform_generator.mode_selector.amplitude_generator
    to_host = lambda arr: arr.get() if hasattr(arr, "get") else np.asarray(arr)
    full_modes = np.array([
        to_host(amp_gen.l_arr_no_mask),
        to_host(amp_gen.m_arr_no_mask),
        to_host(amp_gen.k_arr_no_mask),
        to_host(amp_gen.n_arr_no_mask),
    ]).T

    print(f"Waveform generator loaded in {time.time() - st_ttt:.4f} seconds")
    print(f"Shape of full_modes: {np.shape(full_modes)}")
    gc.collect()
    print(rf"The current generator is: {gen_name}")
    return td_gen, full_modes


def load_power_modules(amp_filename=AMP_FILENAME):
    """Trajectory, amplitude and Ylm modules used to compute the mode powers."""
    traj = EMRIInspiral(func=KerrEccEqFlux)
    amp_module = AmpInterpKerrEccEqExtended(filename=amp_filename)
    ylm_gen = GetYlms(lmax=np.max(amp_module.lmax))
    full_modes = np.array([
        amp_module.l_arr_no_mask,
        amp_module.m_arr_no_mask,
        amp_module.k_arr_no_mask,
        amp_module.n_arr_no_mask,
    ]).T
    print(rf"Shape of all modes: {np.shape(full_modes)}")
    return traj, amp_module, ylm_gen


### === Helper functions ===
def required_dt(m1, m2, a, xI0):
    risco = get_separatrix(a, 0, xI0)
    Omega_ISCO = 1.0 / (risco ** 1.5 + a) / MTSUN_SI / (m1 + m2)
    f_ISCO = Omega_ISCO / (2.0 * np.pi)
    return (1.0 / (2.0 * (24 * f_ISCO))) * 0.25


def planck_taper_rise(n, xp=np):
    if n < 2:
        return xp.ones(max(n, 0))
    x = xp.arange(n, dtype=xp.float64) / (n - 1)
    w = xp.zeros(n)
    inner = (x > 0) & (x < 1)
    xi = x[inner]
    with np.errstate(over="ignore"):
        w[inner] = 1.0 / (1.0 + xp.exp(1.0 / xi - 1.0 / (1.0 - xi)))
    w[x >= 1] = 1.0
    return w


def taper_waveform(h_plus, h_cross, td_wave_generator, dt, taper_cycles=10):
    wg = td_wave_generator.waveform_generator
    t_end = float(wg.end_time)
    f_phi = wg.inspiral_generator.inspiral_generator.eval_integrator_derivative_spline(
        np.array([0.0, t_end]), order=1
    )[:, 3] / (2.0 * np.pi)
    f22 = 2.0 * np.abs(np.asarray(f_phi))

    xp = wg.backend.xp
    n_sig = min(int(t_end / dt) + 1, len(h_plus))
    n_start = min(int(taper_cycles / f22[0] / dt), n_sig // 2)
    n_end = min(int(taper_cycles / f22[1] / dt), n_sig // 2)

    rise = planck_taper_rise(n_start, xp=xp)
    fall = planck_taper_rise(n_end, xp=xp)[::-1]

    h_plus_tapered, h_cross_tapered = h_plus.copy(), h_cross.copy()
    h_plus_tapered[:n_start] *= rise
    h_plus_tapered[n_sig - n_end:n_sig] *= fall
    h_cross_tapered[:n_start] *= rise
    h_cross_tapered[n_sig - n_end:n_sig] *= fall

    return h_plus_tapered, h_cross_tapered


def inner_product(x, y, psd=None, xp=np):
    if psd is None:
        psd = 1.0
    return 4 * xp.real(xp.sum(xp.conj(x) * y / psd))


# Host Transfer Helper
to_host = lambda arr: arr.get() if hasattr(arr, "get") else np.asarray(arr)


### === 1. Extract Top N Modes per Primary Mass Panel ===
def extract_top_modes(m1_values, traj, amp_module, ylm_gen, sens_fn, top_N=10):
    """Top N most powerful modes (l, m, k, n) for each primary mass.
    Returns (panel_top_modes, all_selected_l_values)."""
    panel_top_modes = []
    all_selected_l_values = []

    print(f"Extracting top {top_N} modes for each primary mass panel...")

    for m1_val in m1_values:
        # Compute mode powers for current m1
        out_pwrs, out_mds, out_time = parameters_to_powers(
            a, e0, p0, theta, m1_val, m2,
            traj, amp_module, ylm_gen, phi=phiS, xI0=xI0,
            PSD_curve="LISA", sensitivity_function=sens_fn, T_duration_pad=T_duration_pad_powers,
            aggregate_bool=True, verbose=False,
        )

        # Sort and select top N modes
        sorted_indices = np.argsort(out_pwrs)
        top_N_indices = sorted_indices[-1 : -(top_N + 1) : -1]

        # Convert modes to standard tuple format (l, m, k, n)
        selected_modes = [tuple(out_mds[idx]) for idx in top_N_indices]
        panel_top_modes.append(selected_modes)

        # Track l-values for dynamic color normalization
        all_selected_l_values.extend([mode[0] for mode in selected_modes])

    return panel_top_modes, all_selected_l_values


### === 2. Characteristic strain of each top mode ===
def compute_modal_char_strain(td_gen, sens_fn, m1_values, panel_top_modes):
    """Characteristic strain of each top mode (stored for re-plotting).
    Returns a list (one per m1) of dict(m1, curves=[(l, freqs, h_char), ...], combined_snr)."""
    xp = td_gen.waveform_generator.backend.xp
    panel_results = []

    for m1_val, top_modes in zip(m1_values, panel_top_modes):
        params = [
            m1_val, m2, a, p0, e0, xI0, dist,
            qS, phiS, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0,
            ]

        total_snr_sq = 0.0
        mode_curves = []  # (l, freqs, h_char) per mode

        # Generate waveforms for top N modes
        for mode in top_modes:
            l, m, k, n_mode = mode
            mode_selection = [mode]
            try:
                # Generate time-domain waveform
                data_channels_td = td_gen(
                    *params, T=T_pad, dt=dt, mode_selection=mode_selection
                )
                h_plus_td, h_cross_td = data_channels_td[0], data_channels_td[1]

                # Taper and FFT
                h_plus_tap, h_cross_tap = taper_waveform(
                    h_plus_td, h_cross_td, td_gen, dt, taper_cycles=taper_cycles
                )
                n_samples = len(h_plus_tap)
                n_pos = (n_samples - 1) // 2
                pos_fft_plus = xp.fft.rfft(h_plus_tap)[1 : n_pos + 1] * dt
                pos_fft_cross = xp.fft.rfft(h_cross_tap)[1 : n_pos + 1] * dt
                pos_freq = xp.fft.rfftfreq(n_samples, dt)[1 : n_pos + 1]

                # Calculate SNR for this mode and accumulate into total_snr_sq
                psd_grid = sens_fn(pos_freq) * (n_samples * dt)
                snr_sq = float(
                    inner_product(pos_fft_plus, pos_fft_plus, psd_grid, xp=xp)
                    + inner_product(pos_fft_cross, pos_fft_cross, psd_grid, xp=xp)
                )
                total_snr_sq += max(0.0, snr_sq)

                # Transfer to CPU
                freqs = to_host(pos_freq)
                fft_plus = to_host(pos_fft_plus)
                fft_cross = to_host(pos_fft_cross)

                # Characteristic strain h_c(f) = 2 * f * |h(f)|
                h_f_mag = np.sqrt(np.abs(fft_plus) ** 2 + np.abs(fft_cross) ** 2)
                h_char_signal = 2.0 * freqs * h_f_mag

                # Frequency mask spanning f_min to f_max (1e-4 to 1.0 Hz)
                mask = (freqs >= f_min) & (freqs <= f_max)
                mode_curves.append((l, freqs[mask], h_char_signal[mask]))
            except Exception as e:
                print(f"Skipped mode {mode} for m1={m1_val:.1e} due to error: {e}")

        # Total combined SNR across all selected top N modes for this panel
        panel_results.append(
            dict(m1=m1_val, curves=mode_curves, combined_snr=np.sqrt(total_snr_sq))
        )
        print(f"m1 = {m1_val:.1e}: combined SNR of top {len(top_modes)} modes = {np.sqrt(total_snr_sq):.1f}")

    return panel_results


### === 3. Plot ===
def _latex_sci(x):
    """1e6 -> 10^{6}, 2.5e6 -> 2.5\\times10^{6} (mathtext, no $)."""
    exp = int(np.floor(np.log10(x)))
    mant = x / 10.0**exp
    return rf"10^{{{exp}}}" if np.isclose(mant, 1.0) else rf"{mant:g}\times10^{{{exp}}}"


def plot_modal_char_strain(
    panel_results,
    norm,
    noise_freqs,
    noise_h_char,
    cmap=plt.cm.viridis,
    figsize=(PRD_COL_W, 4.6),
    xlim=(1e-4, 1.0),
    ylim=(1e-24, 1e-16),
    alpha=0.85,
):
    """Stacked (one panel per m1) characteristic strain of the top modes against the
    LISA noise curve. Sized for a single revtex4-2 column; fonts come from rcParams.
    The m1 value and combined SNR are written inside each panel instead of a title.
    """
    fig, axes = plt.subplots(len(panel_results), 1, figsize=figsize,
                             sharex=True, sharey=True, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.0)
    axes = np.atleast_1d(axes)

    for i, (ax, res) in enumerate(zip(axes, panel_results)):
        ax.loglog(noise_freqs, noise_h_char, color="k", linestyle="--", lw=0.9,
                  label=r"LISA $\sqrt{f S_n(f)}$", zorder=100)

        # Many-point spectra are rasterized to keep the PDF small (axes/text stay vector)
        for l, freqs, h_char in res["curves"]:
            ax.loglog(freqs, h_char, color=cmap(norm(l)), alpha=alpha,
                      lw=0.6, rasterized=True)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.tick_params(which="both", top=True, right=True)
        # Label every other decade, avoiding the panel edges so stacked labels don't collide
        lo_dec, hi_dec = int(np.log10(ylim[0])), int(np.log10(ylim[1]))
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(10.0 ** np.arange(lo_dec + 1, hi_dec, 2)))
        ax.yaxis.set_minor_locator(mpl.ticker.FixedLocator(10.0 ** np.arange(lo_dec, hi_dec + 1)))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.text(
            0.97, 0.94,
            rf"$m_1 = {_latex_sci(res['m1'])}\,M_\odot$" "\n"
            rf"$\mathrm{{SNR}} = {res['combined_snr']:.1f}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=plt.rcParams["legend.fontsize"],
        )
        if i == 0:
            ax.legend(loc="lower left", frameon=False, handlelength=1.8, borderaxespad=0.3)

    axes[len(axes) // 2].set_ylabel(r"$h_c(f)$")
    axes[-1].set_xlabel(r"$f$ [Hz]")

    # Discrete colorbar: one colour band per integer l
    l_lo, l_hi = int(np.ceil(norm.vmin)), int(np.floor(norm.vmax))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, pad=0.02, fraction=0.05, aspect=40)
    cbar.set_label(r"$l$")
    cbar.set_ticks(np.arange(l_lo, l_hi + 1))
    cbar.ax.minorticks_off()
    cbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    cbar.ax.tick_params(direction="in", width=plt.rcParams["ytick.major.width"])

    return fig, axes


### === Run ===
def main():
    print(rf"Few version: {few.__version__}")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_plot_style("prd")

    # LISA sensitivity, waveform generator and mode-power modules
    sens_fn = load_lisa_sensitivity()
    td_gen, _ = load_waveform_generator(sens_fn)
    traj, amp_module, ylm_gen = load_power_modules()

    # 1. Extract Top N Modes per Primary Mass Panel
    panel_top_modes, all_selected_l_values = extract_top_modes(
        m1_values, traj, amp_module, ylm_gen, sens_fn, top_N=top_N
    )

    # Dynamic Viridis Colormap Bounds (Restricted to Selected l Range)
    min_l = min(all_selected_l_values)
    max_l = max(all_selected_l_values)
    print(
        f"Selected mode degree range: l_min = {min_l}, l_max = {max_l}. Normalizing colormap."
    )

    # Frequency grid for LISA Noise Curve (1e-4 to 1.0 Hz)
    lisa_freqs = np.logspace(np.log10(f_min), np.log10(f_max), 1000)
    psd_lisa_plot = to_host(sens_fn(lisa_freqs))
    h_char_noise_plot = np.sqrt(lisa_freqs * psd_lisa_plot)

    # 2. Compute the characteristic strain of each top mode
    panel_results = compute_modal_char_strain(td_gen, sens_fn, m1_values, panel_top_modes)

    # 3. Plot (discrete colours per l over the selected l range)
    cmap = plt.cm.viridis
    l_bounds = np.arange(min_l - 0.5, max_l + 1.5, 1.0)
    norm = mcolors.BoundaryNorm(l_bounds, cmap.N)

    fig, axes = plot_modal_char_strain(
        panel_results,
        norm=norm,
        noise_freqs=lisa_freqs,
        noise_h_char=h_char_noise_plot,
        cmap=cmap,
        xlim=(f_min, f_max),
        alpha=constant_alpha,
    )
    save_figure(fig, FIG_DIR / "modal_characteristic_strain.pdf", overwrite=OVERWRITE)  # dpi/bbox/pad from rcParams

    if SHOW_PLOTS:
        plt.show()

    # Memory Cleanup
    plt.close(fig)
    gc.collect()

    xp = td_gen.waveform_generator.backend.xp
    if xp is not np:
        xp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    main()
