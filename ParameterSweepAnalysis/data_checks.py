### === ParameterSweepAnalysis: input data checks ===
# Safeguard run at the start of every script in this folder: check that the input data are in
# place (Data/ by default, see config.toml) and use them if so; otherwise generate what can be
# generated here.
#   * New mode set sweep results  -> cannot be generated here (HPC run of
#     src/SearchCode/parameter_sweep.py); a clear error explains how to produce them.
#   * New mode set (mask + modes)  -> generated with creating_containment_mask.py from the
#     extended mode set sweep results.
#   * p0 solver failure mask       -> generated with p0_solver.py (FEW grid search).
#
# Usage (inside a script's main()):
#   ensure_inputs(sweep_files=True, new_mode_set=True, failed_mask=True)

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ParameterSweepAnalysis.config import (
    EXTENDED_SWEEP_FILES,
    FAILED_MASK_FILE,
    NEW_MODE_SET_MASK_FILE,
    NEW_MODE_SET_MODES_FILE,
    SWEEP_FILES,
)


def _missing(paths):
    return [Path(p) for p in paths if not Path(p).exists()]


def ensure_sweep_files(sweep_files=SWEEP_FILES):
    """The new mode set sweep results must exist: they come from an HPC run, not from here."""
    if not sweep_files:
        raise ValueError("No new mode set sweep files specified ([new_mode_set_results] sweep_files).")
    missing = _missing(sweep_files)
    if missing:
        raise FileNotFoundError(
            "New mode set sweep results not found: " + ", ".join(str(p) for p in missing)
            + ".\nCopy them into Data/new-mode-set-sweep/ (or set [new_mode_set_results] "
            "sweep_files in ParameterSweepAnalysis/config.toml). To generate them, run "
            "src/SearchCode/script_sample_generation.py and then src/SearchCode/parameter_sweep.py "
            "(see src/SearchCode/run_parameter_sweep.sbatch)."
        )
    print(f"[data] Using {len(sweep_files)} new mode set sweep file(s): "
          + ", ".join(Path(p).name for p in sweep_files))


def ensure_new_mode_set(mask_file=NEW_MODE_SET_MASK_FILE, modes_file=NEW_MODE_SET_MODES_FILE):
    """Use the saved new mode set if present, otherwise create it from the extended mode set
    sweep results (creating_containment_mask.py)."""
    missing = _missing([mask_file, modes_file])
    if not missing:
        print(f"[data] Using saved new mode set: {mask_file}, {modes_file}")
        return
    if len(missing) == 1:
        # Only one of the pair is present: do not guess, the two files must match
        raise FileNotFoundError(
            f"Only one of the new mode set files exists (missing: {missing[0]}). The mask and the "
            "mode list must come from the same run: copy the missing file or remove the other."
        )
    if _missing(EXTENDED_SWEEP_FILES) or not EXTENDED_SWEEP_FILES:
        raise FileNotFoundError(
            f"New mode set not found ({mask_file}) and it cannot be generated: the extended mode "
            "set sweep results ([extended_mode_set] sweep_files, default Data/extended-mode-set-sweep/) "
            "are missing too."
        )
    print(f"[data] New mode set not found at {mask_file}: generating it with "
          "creating_containment_mask.py from the extended mode set sweep results ...")
    print("[data] NOTE: it should match the mode set used for the new mode set sweep results.")
    from ParameterSweepAnalysis.creating_containment_mask import main as create_new_mode_set
    create_new_mode_set()


def ensure_failed_mask(failed_mask_file=FAILED_MASK_FILE):
    """Use the saved p0 solver failure mask if present, otherwise compute it (p0_solver.py)."""
    if failed_mask_file is None:
        print("[data] No p0 solver failure mask configured; hatching disabled.")
        return
    if Path(failed_mask_file).exists():
        print(f"[data] Using saved p0 solver failure mask: {failed_mask_file}")
        return
    print(f"[data] p0 solver failure mask not found at {failed_mask_file}: generating it with "
          "p0_solver.py (FEW grid search) ...")
    from ParameterSweepAnalysis.p0_solver import main as run_p0_solver
    run_p0_solver(output_file=failed_mask_file)


def ensure_inputs(sweep_files=True, new_mode_set=False, failed_mask=False):
    """Check (and where possible generate) the inputs a script needs before it starts."""
    if sweep_files:
        ensure_sweep_files()
    if new_mode_set:
        ensure_new_mode_set()
    if failed_mask:
        ensure_failed_mask()
