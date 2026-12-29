"""1D Korteweg-de Vries (KdV) Equation — Exact Hirota Two-Soliton Collision Benchmark.

Governing Equation (Strong Form):
    u_t + theta_1 * u * u_x + theta_2 * u_xxx = 0   on Omega = [x_min, x_max] x [0, T]
with canonical mathematical-physics parameters theta_1 = 6.0 and theta_2 = 1.0
(Zabusky & Kruskal 1965; Hirota 1971; Rudy et al. 2017; Messenger & Bortz 2021).

Conservative Weak Form (twice-integrated dispersive term, auto-detected test space
V_{h,x,00} with v = v_x = 0 on x = x_min, x_max and free outflow t = T):
    <v, u_t> - (theta_1 / 2) <v_x, u^2> + theta_2 <v_xx, u_x> = 0

Exact Analytical Solution (Hirota 1971 Bilinear Two-Soliton Interaction):
    phi(x, t) = 1 + exp(eta_1) + exp(eta_2) + A_12 * exp(eta_1 + eta_2)
    eta_i     = k_i * (x - x_{i0}) - theta_2 * k_i^3 * t
    A_12      = ((k_1 - k_2) / (k_1 + k_2))^2
    u(x, t)   = (12 * theta_2 / theta_1) * d^2/dx^2 [log phi(x, t)]

The taller, faster soliton overtakes and nonlinearly collides with the shorter soliton
near the interior of the space-time domain, inducing the classical nonlinear phase shift
and guaranteeing strong identifiability of both advection (theta_1) and dispersion (theta_2).
"""

from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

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
    'p_theta1': {'flag': 'advection', 'type': float, 'default': 6.0},
    'p_theta2': {'flag': 'dispersion', 'type': float, 'default': 1.0},
    'p_k1': {'flag': 'wavenumber_1', 'type': float, 'default': 1.3},
    'p_k2': {'flag': 'wavenumber_2', 'type': float, 'default': 0.8},
    'p_x1': {'flag': 'center_1', 'type': float, 'default': -2.5},
    'p_x2': {'flag': 'center_2', 'type': float, 'default': -0.3},
    'p_xmin': {'flag': 'bound_xmin', 'type': float, 'default': -6.5},
    'p_xmax': {'flag': 'bound_xmax', 'type': float, 'default': 7.5},
    'p_T': {'flag': 'bound_t', 'type': float, 'default': 3.5},
}


def _u_sq(u: np.ndarray) -> np.ndarray:
    return u ** 2


def _d_u_sq(u: np.ndarray) -> np.ndarray:
    return 2.0 * u


def _d2_u_sq(u: np.ndarray) -> np.ndarray:
    return np.full_like(u, 2.0)


def _strong_uux(deriv_cache: Dict[Tuple[int, ...], np.ndarray]) -> np.ndarray:
    return deriv_cache[(0, 0)] * deriv_cache[(1, 0)]


def force(x: np.ndarray, **kwargs) -> np.ndarray:
    """Zero external forcing g(x, t) = 0 for homogeneous 1D KdV."""
    assert np.ndim(x) == 2 and x.shape[1] == 2
    return np.zeros(x.shape[0], dtype=float)


def make_kdv_operators(
    init_theta1: float = 3.0,
    init_theta2: float = 0.5,
) -> List:
    """
    Weak-form KdV operators:
        <v, u_t> - (theta_1 / 2) <v_x, u^2> + theta_2 <v_xx, u_x> = 0
    Integrating u_xxx twice by parts onto v_xx reduces trial regularity to u_x
    (L^2-valid for cubic B-splines) and automatically triggers V_{h,x,00} (v = v_x = 0 on dOmega_x).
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
    op_uxxx = Operator(
        name='u_xxx',
        sub_operators=[SubOperator(deriv_u=(2, 0), deriv_v=(1, 0), coeff=1.0)],
        initial_val=init_theta2,
        trainable=True,
    )
    return [op_ut, op_uux, op_uxxx]


def true_sol_with_derivatives(
    x: np.ndarray,
    p_theta1: float,
    p_theta2: float,
    p_k1: float,
    p_k2: float,
    p_x1: float,
    p_x2: float,
    p_xmin: float = -6.5,
    p_xmax: float = 7.5,
    p_T: float = 3.5,
) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Overflow-free exact derivatives up to order 2 (plus u_xxx) for Hirota's
    two-soliton collision solution via exact bivariate cumulants of log phi(x, t).
    """
    assert np.ndim(x) == 2 and x.shape[1] == 2
    X, T = x[:, 0], x[:, 1]

    A12 = ((p_k1 - p_k2) / (p_k1 + p_k2)) ** 2
    eta1 = p_k1 * (X - p_x1) - p_theta2 * (p_k1 ** 3) * T
    eta2 = p_k2 * (X - p_x2) - p_theta2 * (p_k2 ** 3) * T

    # Log-sum-exp stabilized discrete probability weights p_m over the 4 Hirota modes
    log_terms = np.column_stack([
        np.zeros_like(X),
        eta1,
        eta2,
        eta1 + eta2 + np.log(A12),
    ])
    log_terms -= np.max(log_terms, axis=1, keepdims=True)
    w = np.exp(log_terms)
    p = w / np.sum(w, axis=1, keepdims=True)

    # Mode frequencies (alpha_m = d eta_m / dx, beta_m = d eta_m / dt)
    alpha = np.array([0.0, p_k1, p_k2, p_k1 + p_k2], dtype=float)
    beta = np.array(
        [0.0, -p_theta2 * (p_k1 ** 3), -p_theta2 * (p_k2 ** 3), -p_theta2 * (p_k1 ** 3 + p_k2 ** 3)],
        dtype=float,
    )

    # Centered bivariate moments mu_{r,s} = E[(A - mu_A)^r (B - mu_B)^s]
    mean_a = p @ alpha
    mean_b = p @ beta
    da = alpha[None, :] - mean_a[:, None]
    db = beta[None, :] - mean_b[:, None]

    mu20 = np.sum(p * (da ** 2), axis=1)
    mu30 = np.sum(p * (da ** 3), axis=1)
    mu40 = np.sum(p * (da ** 4), axis=1)
    mu50 = np.sum(p * (da ** 5), axis=1)
    mu21 = np.sum(p * (da ** 2) * db, axis=1)
    mu31 = np.sum(p * (da ** 3) * db, axis=1)
    mu22 = np.sum(p * (da ** 2) * (db ** 2), axis=1)
    mu11 = np.sum(p * da * db, axis=1)
    mu02 = np.sum(p * (db ** 2), axis=1)

    # Exact bivariate cumulants kappa_{r,s} = d^{r+s}/(dx^r dt^s) log phi(x, t)
    k20 = mu20
    k30 = mu30
    k40 = mu40 - 3.0 * (mu20 ** 2)
    k50 = mu50 - 10.0 * mu30 * mu20
    k21 = mu21
    k31 = mu31 - 3.0 * mu20 * mu11
    k22 = mu22 - mu20 * mu02 - 2.0 * (mu11 ** 2)

    scale = 12.0 * p_theta2 / p_theta1
    return {
        (0, 0): scale * k20,
        (1, 0): scale * k30,
        (0, 1): scale * k21,
        (2, 0): scale * k40,
        (0, 2): scale * k22,
        (1, 1): scale * k31,
        (3, 0): scale * k50,
    }


def setup_config_func(
    params: dict,
    linearization: str = 'gauss_newton',
    free_boundaries: Sequence[str] = ('t_max',),
):
    domain = [(params['p_xmin'], params['p_xmax']), (0.0, params['p_T'])]
    pde_kwargs = {
        'operators': make_kdv_operators(),
        'linearization': linearization,
        'free_boundaries': list(free_boundaries),
        'force': force,
    }
    true_params = {
        'u_t': 1.0,
        'u*u_x': float(params['p_theta1']),
        'u_xxx': float(params['p_theta2']),
    }
    return domain, pde_kwargs, true_params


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
