"""1D Viscous Burgers' Equation — Coalescing Two-Shock Cole-Hopf Benchmark & Shared Burgers Helpers.

Governing Equation (Strong Form):
    u_t + theta_1 * u * u_x + theta_2 * u_xx = 0   on Omega = [0, L] x [0, T]
where theta_1 = 1.0 (nonlinear advection) and theta_2 = -nu (viscosity, default nu = 0.05).

Conservative Weak Form (spatially interior test space V_{h,x,0}, auto-detected by NonlinearEWABSplinePDE):
    <v, u_t> - (theta_1 / 2) <v_x, u^2> - theta_2 <v_x, u_x> = 0

Exact Analytical Solution (Whitham's Coalescing Two-Shock Cole-Hopf Solution):
    phi(x, t) = sum_j exp( -(theta_1 * u_j / (2 * nu)) * (x - x_j - 0.5 * theta_1 * u_j * t) )
    u(x, t)   = -(2 * nu / theta_1) * phi_x / phi = sum_j u_j * softmax(eta)_j

This module also exports reusable Burgers helpers (`force`, `cole_hopf_derivatives`,
`make_burgers_operators`, `setup_burgers_config`) shared by:
  - BurgersTravelDir.py  (steadily propagating traveling wave)
  - BurgersDeltaDir.py   (Dirac delta initial condition)
  - BurgersNWaveDir.py   (Whitham N-wave solution)
"""

from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Ensure repository root is importable when running `python examples/BurgersDir.py`
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from ewa_nl import NonlinearOperator, NonlinearSubOperator
from ewa_op import Operator, SubOperator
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
    'p_u1': {'flag': 'state_left', 'type': float, 'default': 1.2},
    'p_u2': {'flag': 'state_mid', 'type': float, 'default': 0.5},
    'p_u3': {'flag': 'state_right', 'type': float, 'default': 0.0},
    'p_x1': {'flag': 'center_1', 'type': float, 'default': 0.15},
    'p_x2': {'flag': 'center_2', 'type': float, 'default': 0.40},
    'p_x3': {'flag': 'center_3', 'type': float, 'default': 0.65},
    'p_L': {'flag': 'bound_x', 'type': float, 'default': 1.0},
    'p_T': {'flag': 'bound_t', 'type': float, 'default': 1.0},
}


# -----------------------------------------------------------------------------
# Shared Reusable Helpers for All 1D Viscous Burgers Benchmarks
# -----------------------------------------------------------------------------
def _u_sq(u: np.ndarray) -> np.ndarray:
    return u ** 2


def _d_u_sq(u: np.ndarray) -> np.ndarray:
    return 2.0 * u


def _d2_u_sq(u: np.ndarray) -> np.ndarray:
    return np.full_like(u, 2.0)


def _strong_uux(deriv_cache: Dict[Tuple[int, ...], np.ndarray]) -> np.ndarray:
    return deriv_cache[(0, 0)] * deriv_cache[(1, 0)]


def force(x: np.ndarray, **kwargs) -> np.ndarray:
    """External forcing function g(x, t) = 0 for homogeneous 1D Burgers' equation."""
    assert np.ndim(x) == 2 and x.shape[1] == 2
    return np.zeros(x.shape[0], dtype=float)


def cole_hopf_derivatives(
    r1: np.ndarray,
    r2: np.ndarray,
    r3: np.ndarray,
    r4: np.ndarray,
    r5: np.ndarray,
    nu: float,
    theta1: float,
) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Exact partial derivatives up to order 2 for any Cole-Hopf Burgers solution
    u = -(2 * nu / theta_1) * (phi_x / phi), where phi_t = nu * phi_xx and
    r_m = (d^m phi / dx^m) / phi for m = 1, ..., 5.
    """
    c1 = -2.0 * nu / theta1
    c2 = -2.0 * (nu ** 2) / theta1
    c3 = -2.0 * (nu ** 3) / theta1

    u = c1 * r1
    u_x = c1 * (r2 - r1 ** 2)
    u_xx = c1 * (r3 - 3.0 * r1 * r2 + 2.0 * r1 ** 3)
    u_t = c2 * (r3 - r1 * r2)
    u_xt = c2 * (r4 - 2.0 * r1 * r3 - r2 ** 2 + 2.0 * (r1 ** 2) * r2)
    u_tt = c3 * (r5 - r1 * r4 - 2.0 * r2 * r3 + 2.0 * r1 * (r2 ** 2))
    return {
        (0, 0): u,
        (1, 0): u_x,
        (0, 1): u_t,
        (2, 0): u_xx,
        (0, 2): u_tt,
        (1, 1): u_xt,
    }


def make_burgers_operators(
    init_theta1: float = 0.5,
    init_theta2: float = -0.1,
) -> List:
    """
    Declarative weak-form Burgers operator list using ewa_op.Operator and
    ewa_nl.NonlinearOperator:
        <v, u_t> - (theta_1 / 2) <v_x, u^2> - theta_2 <v_x, u_x> = <v, g>
    """
    op_ut = Operator(
        name='u_t',
        sub_operators=[SubOperator(deriv_u=(0, 0), deriv_v=(0, 1), coeff=1.0)],
        initial_val=1.0,
        trainable=False,
    )
    op_uux = NonlinearOperator(
        name='u*u_x',
        sub_operators=[
            NonlinearSubOperator(
                deriv_u=(1, 0),
                arg_derivs=((0, 0),),
                eval_fn=_u_sq,
                jac_fns=(_d_u_sq,),
                hess_fns={(0, 0): _d2_u_sq},
                picard_scale=0.5,
                poly_degree=2,
                coeff=-0.5,
                strong_fn=_strong_uux,
            )
        ],
        initial_val=init_theta1,
        trainable=True,
    )
    op_uxx = Operator(
        name='u_xx',
        sub_operators=[SubOperator(deriv_u=(1, 0), deriv_v=(1, 0), coeff=-1.0)],
        initial_val=init_theta2,
        trainable=True,
    )
    return [op_ut, op_uux, op_uxx]


def setup_burgers_config(
    domain: List[Tuple[float, float]],
    params: dict,
    linearization: str = 'gauss_newton',
    free_boundaries: Sequence[str] = ('t_max',),
    init_theta1: float = 0.5,
    init_theta2: float = -0.1,
):
    """Shared config builder for all 1D viscous Burgers benchmarks."""
    pde_kwargs = {
        'operators': make_burgers_operators(init_theta1=init_theta1, init_theta2=init_theta2),
        'linearization': linearization,
        'free_boundaries': list(free_boundaries),
        'force': force,
    }
    true_params = {
        'u_t': 1.0,
        'u*u_x': float(params['p_theta1']),
        'u_xx': -float(params['p_nu']),
    }
    return domain, pde_kwargs, true_params


# -----------------------------------------------------------------------------
# Benchmark-Specific Solution: Coalescing Two-Shock Cole-Hopf Wave
# -----------------------------------------------------------------------------
def true_sol_with_derivatives(
    x: np.ndarray,
    p_nu: float,
    p_theta1: float,
    p_u1: float,
    p_u2: float,
    p_u3: float,
    p_x1: float,
    p_x2: float,
    p_x3: float,
    p_L: float = 1.0,
    p_T: float = 1.0,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Exact derivatives up to order 2 for the 3-state coalescing viscous shock."""
    assert np.ndim(x) == 2 and x.shape[1] == 2
    X, T = x[:, 0], x[:, 1]

    u_states = np.array([p_u1, p_u2, p_u3], dtype=float)
    x_centers = np.array([p_x1, p_x2, p_x3], dtype=float)

    alpha_j = -(p_theta1 * u_states) / (2.0 * p_nu)
    eta = alpha_j[None, :] * (
        X[:, None] - x_centers[None, :] - 0.5 * p_theta1 * u_states[None, :] * T[:, None]
    )
    eta -= np.max(eta, axis=1, keepdims=True)
    w = np.exp(eta)
    p = w / np.sum(w, axis=1, keepdims=True)

    # r_m = (d^m phi / dx^m) / phi = sum_j p_j * alpha_j^m
    r = [p @ (alpha_j ** m) for m in range(1, 6)]
    return cole_hopf_derivatives(*r, nu=p_nu, theta1=p_theta1)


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
