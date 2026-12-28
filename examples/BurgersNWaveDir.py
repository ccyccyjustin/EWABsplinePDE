"""1D Viscous Burgers' Equation — Case (c): Exact Viscous N-Wave Solution.

Governing Equation (Strong Form):
    u_t + theta_1 * u * u_x + theta_2 * u_xx = 0   on Omega = [x_min, x_max] x [t_0, t_0 + T]
where theta_1 = 1.0 and theta_2 = -nu (default nu = 0.05).

Exact Analytical Solution (Whitham 1974, Viscous N-Wave via Cole-Hopf Heat Kernel):
    phi(x, t) = 1 + sqrt(t_a / t) * exp( -(x - x_0)^2 / (4 * nu * t) ),   t > 0
    u(x, t)   = -(2 * nu / theta_1) * phi_x / phi
              = ((x - x_0) / (theta_1 * t)) / (1 + sqrt(t / t_a) * exp((x - x_0)^2 / (4 * nu * t)))

Exhibits the canonical antisymmetric N-wave profile: a linear expansion ramp of slope
1 / (theta_1 * t) around x_0 flanked by opposing negative and positive viscous shock fronts.
Overflow-free for arbitrarily large t_a or small nu via logistic sigmoid evaluation.
"""

from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from examples.BurgersDir import cole_hopf_derivatives, force, setup_burgers_config  # noqa: F401
from run_example import run_pde_experiment

PDE_NAME = Path(__file__).stem
X_MAX_SIZE = 1_000_000
DIM = 2
OVERSAMPLE = 100
VARIABLES = ['x', 't']
boundary_conditions = 'dirichlet'

PDE_PARAMS = {
    'p_nu': {'flag': 'viscosity', 'type': float, 'default': 0.05},
    'p_theta1': {'flag': 'advection', 'type': float, 'default': 1.0},
    'p_ta': {'flag': 'scale_ta', 'type': float, 'default': 20.0},
    'p_x0': {'flag': 'center_x0', 'type': float, 'default': 0.0},
    'p_xmin': {'flag': 'bound_xmin', 'type': float, 'default': -1.0},
    'p_xmax': {'flag': 'bound_xmax', 'type': float, 'default': 1.0},
    'p_t0': {'flag': 'start_t0', 'type': float, 'default': 0.15},
    'p_T': {'flag': 'duration_T', 'type': float, 'default': 1.0},
}


def true_sol_with_derivatives(
    x: np.ndarray,
    p_nu: float,
    p_theta1: float,
    p_ta: float,
    p_x0: float,
    p_xmin: float = -1.0,
    p_xmax: float = 1.0,
    p_t0: float = 0.15,
    p_T: float = 1.0,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Exact partial derivatives up to order 2 for Whitham's viscous Burgers N-wave."""
    assert np.ndim(x) == 2 and x.shape[1] == 2
    X, T = x[:, 0], x[:, 1]
    assert np.all(T > 0.0), "N-wave solution must be evaluated on t > 0 (set p_t0 > 0)."

    s = 1.0 / np.sqrt(4.0 * p_nu * T)
    z = (X - p_x0) * s
    log_E = 0.5 * np.log(p_ta / T) - z ** 2

    # Stable logistic weight p = E / (1 + E) in (0, 1)
    p = np.where(
        log_E >= 0.0,
        1.0 / (1.0 + np.exp(-log_E)),
        np.exp(log_E) / (1.0 + np.exp(log_E)),
    )

    # r_m = (d^m phi / dx^m) / phi = s^m * (-1)^m * H_m(z) * p
    r1 = s * (-2.0 * z) * p
    r2 = (s ** 2) * (4.0 * z ** 2 - 2.0) * p
    r3 = (s ** 3) * (-8.0 * z ** 3 + 12.0 * z) * p
    r4 = (s ** 4) * (16.0 * z ** 4 - 48.0 * z ** 2 + 12.0) * p
    r5 = (s ** 5) * (-32.0 * z ** 5 + 160.0 * z ** 3 - 120.0 * z) * p
    return cole_hopf_derivatives(r1, r2, r3, r4, r5, nu=p_nu, theta1=p_theta1)


def setup_config_func(params: dict):
    domain = [
        (params['p_xmin'], params['p_xmax']),
        (params['p_t0'], params['p_t0'] + params['p_T']),
    ]
    return setup_burgers_config(domain, params)


if __name__ == '__main__':
    run_pde_experiment(
        pde_name=PDE_NAME,
        dim=DIM,
        variables=VARIABLES,
        pde_params=PDE_PARAMS,
        true_sol_with_derivatives=true_sol_with_derivatives,
        boundary_conditions=boundary_conditions,
        setup_config_func=setup_config_func,
        x_max_size=X_MAX_SIZE,
        oversample=OVERSAMPLE,
    )
