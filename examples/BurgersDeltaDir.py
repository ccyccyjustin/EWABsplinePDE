"""1D Viscous Burgers' Equation — Case (b): Delta Function Initial Condition.

Governing Equation (Strong Form):
    u_t + theta_1 * u * u_x + theta_2 * u_xx = 0   on Omega = [x_min, x_max] x [t_0, t_0 + T]
with singular initial mass u(x, 0) = M * delta(x - x_0), observed for t >= t_0 > 0.

Exact Analytical Solution (Cole-Hopf Single-Hump Fundamental Solution, Whitham 1974):
    R         = (theta_1 * M) / (2 * nu)        (effective Reynolds number)
    z         = (x - x_0) / sqrt(4 * nu * t)
    phi(x, t) = exp(-R) + 0.5 * (1 - exp(-R)) * erfc(z)
    u(x, t)   = -(2 * nu / theta_1) * phi_x / phi

Strictly conserves total mass int_{-inf}^{inf} u(x, t) dx = M for all t > 0 while
evolving into an asymmetric viscous triangular/sawtooth hump with steep leading front.
"""

from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np
from scipy.special import erfc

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
    'p_M': {'flag': 'delta_mass', 'type': float, 'default': 0.45},
    'p_x0': {'flag': 'pulse_x0', 'type': float, 'default': 0.1},
    'p_xmin': {'flag': 'bound_xmin', 'type': float, 'default': -0.3},
    'p_xmax': {'flag': 'bound_xmax', 'type': float, 'default': 1.3},
    'p_t0': {'flag': 'start_t0', 'type': float, 'default': 0.15},
    'p_T': {'flag': 'duration_T', 'type': float, 'default': 1.0},
}


def true_sol_with_derivatives(
    x: np.ndarray,
    p_nu: float,
    p_theta1: float,
    p_M: float,
    p_x0: float,
    p_xmin: float = -0.3,
    p_xmax: float = 1.3,
    p_t0: float = 0.15,
    p_T: float = 1.0,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Exact partial derivatives up to order 2 for the delta-IC Burgers fundamental solution."""
    assert np.ndim(x) == 2 and x.shape[1] == 2
    X, T = x[:, 0], x[:, 1]
    assert np.all(T > 0.0), "Delta-IC solution must be evaluated on t > 0 (set p_t0 > 0)."

    R = (p_theta1 * p_M) / (2.0 * p_nu)
    s = 1.0 / np.sqrt(4.0 * p_nu * T)
    z = (X - p_x0) * s

    emR = np.exp(-R)
    one_m_emR = -np.expm1(-R)
    phi = emR + 0.5 * one_m_emR * erfc(z)

    # phi_x is a pure Gaussian; higher x-derivatives follow physicists' Hermite polynomials
    A = -(one_m_emR / np.sqrt(np.pi)) * s * np.exp(-(z ** 2))
    q = A / phi

    r1 = q
    r2 = q * s * (-2.0 * z)
    r3 = q * (s ** 2) * (4.0 * z ** 2 - 2.0)
    r4 = q * (s ** 3) * (-8.0 * z ** 3 + 12.0 * z)
    r5 = q * (s ** 4) * (16.0 * z ** 4 - 48.0 * z ** 2 + 12.0)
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
