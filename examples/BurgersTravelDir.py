"""1D Viscous Burgers' Equation — Case (a): Steadily Propagating Traveling Wave.

Governing Equation (Strong Form):
    u_t + theta_1 * u * u_x + theta_2 * u_xx = 0   on Omega = [0, L] x [0, T]
where theta_1 = 1.0 and theta_2 = -nu (default nu = 0.05).

Exact Analytical Solution (Steadily Propagating Viscous Shock / Tanh Profile):
    u(x, t) = c - a * tanh( k * (x - x_0 - theta_1 * c * t) ),   k = (theta_1 * a) / (2 * nu)

The front transitions smoothly from left state u_L = c + a to right state u_R = c - a
while translating rigidly at the Rankine-Hugoniot wave speed s = theta_1 * c.
Nonzero drift c != 0 ensures persistent excitation and linear independence of
u * u_x (which has both sech^2 and sech^2 * tanh components) and u_xx (pure sech^2 * tanh).
"""

from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from examples.BurgersDir import force, setup_burgers_config  # noqa: F401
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
    'p_c': {'flag': 'wave_speed', 'type': float, 'default': 0.6},
    'p_a': {'flag': 'amplitude', 'type': float, 'default': 0.4},
    'p_x0': {'flag': 'shock_x0', 'type': float, 'default': 0.2},
    'p_L': {'flag': 'bound_x', 'type': float, 'default': 1.0},
    'p_T': {'flag': 'bound_t', 'type': float, 'default': 1.0},
}


def true_sol_with_derivatives(
    x: np.ndarray,
    p_nu: float,
    p_theta1: float,
    p_c: float,
    p_a: float,
    p_x0: float,
    p_L: float = 1.0,
    p_T: float = 1.0,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Exact partial derivatives up to order 2 for the steadily propagating Burgers wave."""
    assert np.ndim(x) == 2 and x.shape[1] == 2
    X, T = x[:, 0], x[:, 1]

    speed = p_theta1 * p_c
    k = (p_theta1 * p_a) / (2.0 * p_nu)
    xi = k * (X - p_x0 - speed * T)

    h = np.tanh(xi)
    sech2 = 1.0 - h ** 2

    u = p_c - p_a * h
    u_x = -p_a * k * sech2
    u_t = -speed * u_x
    u_xx = 2.0 * p_a * (k ** 2) * sech2 * h
    u_xt = -speed * u_xx
    u_tt = (speed ** 2) * u_xx

    return {
        (0, 0): u,
        (1, 0): u_x,
        (0, 1): u_t,
        (2, 0): u_xx,
        (0, 2): u_tt,
        (1, 1): u_xt,
    }


def setup_config_func(params: dict):
    domain = [(0.0, params['p_L']), (0.0, params['p_T'])]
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
