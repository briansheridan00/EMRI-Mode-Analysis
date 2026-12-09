### === p0 solver failure region over (a, e0) ===
# Grid search over spin a and eccentricity e0: for each grid point, solve for the initial
# semi-latus rectum p0 that gives an inspiral of duration T_target (FEW get_p_at_t) and record
# where the solver fails. The boolean failure mask is saved and used to hatch the p0 solver
# failure region on the (a, e0) panels in plotting_occurrences_coverage.py.
#
# The grid, trajectory parameters and output file are set under [p0_solver] in
# ParameterSweepAnalysis/config.toml.
#
# Usage (from any directory):
#   python ParameterSweepAnalysis/p0_solver.py

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.AnalysisCode.global_utility_functions import require_new_files
from ParameterSweepAnalysis.config import (
    FAILED_GRID_A,
    FAILED_GRID_E0,
    FAILED_MASK_FILE,
    P0_SOLVER_M1,
    P0_SOLVER_M2,
    P0_SOLVER_T_TARGET,
    P0_SOLVER_XI0,
    OVERWRITE,
)


### === Settings ===
# Fixed trajectory parameters (from config.toml)
m1 = P0_SOLVER_M1
m2 = P0_SOLVER_M2
xI0 = P0_SOLVER_XI0
T_target = P0_SOLVER_T_TARGET

# Grid bounds and resolution: FAILED_GRID_A, FAILED_GRID_E0 (from config.toml)
# Output: boolean array of shape (len(FAILED_GRID_A), len(FAILED_GRID_E0)), True = failure,
# saved to FAILED_MASK_FILE (from config.toml)


### === Functions ===
def p0_solver_grid_search(traj, a_vals, e0_vals, m1, m2, xI0, T_target):
    """Solve for p0 at each (a, e0) grid point with get_p_at_t.
    Returns (p0_grid, failed_mask, failure_log): p0 values (NaN where failed), the boolean
    failure mask, and a list of {"a", "e0", "indices", "error"} for each failure."""
    from few.utils.utility import get_p_at_t

    # Allocate arrays for p0 values and boolean failure tracking
    p0_grid = np.full((len(a_vals), len(e0_vals)), np.nan)
    failed_mask = np.zeros((len(a_vals), len(e0_vals)), dtype=bool)
    failure_log = []

    # Loop over grid with try-except block
    for i, a_val in enumerate(a_vals):
        for j, e0_val in enumerate(e0_vals):
            traj_args = [m1, m2, a_val, e0_val, xI0]
            try:
                p0_val = get_p_at_t(
                    traj,
                    T_target,
                    traj_args,
                    traj_kwargs={},
                    xtol=1e-15,
                    rtol=1e-15,
                    bounds=None,
                )
                p0_grid[i, j] = p0_val
            except Exception as err:
                failed_mask[i, j] = True
                failure_log.append(
                    {"a": a_val, "e0": e0_val, "indices": (i, j), "error": str(err)}
                )

    print(
        f"Grid search completed. Failures: {np.sum(failed_mask)} / {failed_mask.size}"
    )
    return p0_grid, failed_mask, failure_log


### === Run: compute and save the failure mask ===
def main(output_file=FAILED_MASK_FILE):
    import few
    from few.trajectory.inspiral import EMRIInspiral
    from few.trajectory.ode.flux import KerrEccEqFlux

    print(f"Few version: {few.__version__}")
    print(f"Few module location: {few.__file__}")

    # Do not replace a saved mask (checked before the grid search; also creates the folder)
    require_new_files(output_file, OVERWRITE, "The p0 solver failure mask")

    traj = EMRIInspiral(func=KerrEccEqFlux)
    p0_grid, failed_mask, failure_log = p0_solver_grid_search(
        traj, FAILED_GRID_A, FAILED_GRID_E0, m1, m2, xI0, T_target
    )

    np.save(output_file, failed_mask)
    print(f"Successfully saved: {output_file}")


if __name__ == "__main__":
    main()
