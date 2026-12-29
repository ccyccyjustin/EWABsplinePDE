"""1D Allen-Cahn Bistable Reaction-Diffusion Equation — Phase Separation & Coarsening Benchmark.

Governing Equation (Strong Form):
    u_t + theta_1 * u_xx + theta_2 * u + theta_3 * u^3 = 0   on Omega = [-1, 1] x [0, T]
equivalently u_t = D * u_xx + r * (u - u^3) with canonical parameters:
    theta_1 = -D = -0.01  (diffusion),
    theta_2 = -r = -5.0   (linear instability / growth),
    theta_3 = +r = +5.0   (cubic bistable saturation).

Weak Form (spatially interior test space V_{h,x,0}, free outflow at t = T):
    <v, u_t> - theta_1 <v_x, u_x> + theta_2 <v, u> + theta_3 <v, u^3> = 0

Ground-Truth Reference Solution (High-Accuracy Fourier Pseudo-Spectral + Radau MOL):
Solved on periodic x in [-1, 1] with N_x = 128 Fourier modes and implicit Radau ODE
integration (rtol=1e-10, atol=1e-12) from a smooth asymmetric multi-mode initial field
    u(x, 0) = a1 * cos(pi * x) + a2 * sin(2 * pi * x) + a3 * cos(3 * pi * x).
The cubic reaction drives rapid bistable phase separation into u ~ +/-1 plateaus separated
by steep transition layers of thickness O(sqrt(D / r)), followed by curvature-driven
domain coarsening — a canonical nonlinear reaction-diffusion benchmark in SciML and PDE
discovery (Allen & Cahn 1979; Raissi et al. 2019; Messenger & Bortz 2021).
"""

from functools import lru_cache
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator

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
    'p_D': {'flag': 'diffusion', 'type': float, 'default': 0.01},
    'p_r1': {'flag': 'linear_growth', 'type': float, 'default': 5.0},
    'p_r3': {'flag': 'cubic_sat', 'type': float, 'default': 5.0},
    'p_a1': {'flag': 'amp_1', 'type': float, 'default': 0.60},
    'p_a2': {'flag': 'amp_2', 'type': float, 'default': 0.35},
    'p_a3': {'flag': 'amp_3', 'type': float, 'default': -0.15},
    'p_T': {'flag': 'bound_t', 'type': float, 'default': 1.0},
}


def _u_cube(u: np.ndarray) -> np.ndarray:
    return u ** 3


def _d_u_cube(u: np.ndarray) -> np.ndarray:
    return 3.0 * (u ** 2)


def _d2_u_cube(u: np.ndarray) -> np.ndarray:
    return 6.0 * u


def _strong_u3(deriv_cache: Dict[Tuple[int, ...], np.ndarray]) -> np.ndarray:
    return deriv_cache[(0, 0)] ** 3


def force(x: np.ndarray, **kwargs) -> np.ndarray:
    """Zero external forcing g(x, t) = 0 for homogeneous Allen-Cahn reaction-diffusion."""
    assert np.ndim(x) == 2 and x.shape[1] == 2
    return np.zeros(x.shape[0], dtype=float)


def make_reaction_diffusion_operators(
    init_D: float = 0.02,
    init_r1: float = 2.5,
    init_r3: float = 2.5,
) -> List:
    """
    Weak-form Allen-Cahn reaction-diffusion operators:
        <v, u_t> - theta_1 <v_x, u_x> + theta_2 <v, u> + theta_3 <v, u^3> = 0
    where theta_1 = -D, theta_2 = -r1, theta_3 = +r3.
    """
    op_ut = Operator(
        name='u_t',
        sub_operators=[SubOperator(deriv_u=(0, 0), deriv_v=(0, 1), coeff=1.0)],
        initial_val=1.0,
        trainable=False,
    )
    op_uxx = Operator(
        name='u_xx',
        sub_operators=[SubOperator(deriv_u=(1, 0), deriv_v=(1, 0), coeff=-1.0)],
        initial_val=-init_D,
        trainable=True,
    )
    op_u = Operator(
        name='u',
        sub_operators=[SubOperator(deriv_u=(0, 0), deriv_v=(0, 0), coeff=1.0)],
        initial_val=-init_r1,
        trainable=True,
    )
    op_u3 = NonlinearOperator(
        name='u^3',
        sub_operators=[
            NonlinearSubOperator(
                deriv_u=(0, 0),
                arg_derivs=((0, 0),),
                eval_fn=_u_cube,
                jac_fns=(_d_u_cube,),
                hess_fns={(0, 0): _d2_u_cube},
                picard_scale=1.0 / 3.0,
                poly_degree=3,
                coeff=1.0,
                strong_fn=_strong_u3,
            )
        ],
        initial_val=init_r3,
        trainable=True,
    )
    return [op_ut, op_uxx, op_u, op_u3]


@lru_cache(maxsize=16)
def _solve_allen_cahn_spectral(
    p_D: float,
    p_r1: float,
    p_r3: float,
    p_a1: float,
    p_a2: float,
    p_a3: float,
    p_T: float,
    nx: int = 192,
    nt: int = 241,
):
    """
    Solves u_t = D * u_xx + r1 * u - r3 * u^3 on periodic x in [-1, 1], t in [0, T]
    to ~1e-10 precision using Fourier spectral differentiation and Radau time integration,
    and returns cached cubic RegularGridInterpolators for u and its derivatives up to order 2.
    """
    L = 2.0
    x_per = np.linspace(-1.0, 1.0, nx, endpoint=False)
    t_grid = np.linspace(0.0, p_T, nt)

    k_freq = 2.0 * np.pi * np.fft.rfftfreq(nx, d=L / nx)
    ik = 1j * k_freq
    k2 = -(k_freq ** 2)

    u0 = (
        p_a1 * np.cos(np.pi * x_per)
        + p_a2 * np.sin(2.0 * np.pi * x_per)
        + p_a3 * np.cos(3.0 * np.pi * x_per)
    )

    def rhs(_t, u_vec):
        u_hat = np.fft.rfft(u_vec)
        uxx = np.fft.irfft(k2 * u_hat, n=nx)
        return p_D * uxx + p_r1 * u_vec - p_r3 * (u_vec ** 3)

    sol = solve_ivp(rhs, (0.0, p_T), u0, method='Radau', t_eval=t_grid, rtol=1e-10, atol=1e-12)
    assert sol.success, f"Allen-Cahn spectral integration failed: {sol.message}"
    U_per = sol.y  # shape (nx, nt)

    # Exact Fourier spatial derivatives and exact PDE time derivatives
    U_hat = np.fft.rfft(U_per, axis=0)
    Ux_per = np.fft.irfft(ik[:, None] * U_hat, n=nx, axis=0)
    Uxx_per = np.fft.irfft(k2[:, None] * U_hat, n=nx, axis=0)
    Ut_per = p_D * Uxx_per + p_r1 * U_per - p_r3 * (U_per ** 3)

    Ut_hat = np.fft.rfft(Ut_per, axis=0)
    Uxt_per = np.fft.irfft(ik[:, None] * Ut_hat, n=nx, axis=0)
    Uxxt_per = np.fft.irfft(k2[:, None] * Ut_hat, n=nx, axis=0)
    Utt_per = p_D * Uxxt_per + (p_r1 - 3.0 * p_r3 * (U_per ** 2)) * Ut_per

    # Close periodic interval [-1, 1] by appending x = +1 == x = -1
    x_closed = np.append(x_per, 1.0)
    def _close(arr):
        return np.vstack([arr, arr[0:1, :]])

    kw = dict(method='cubic', bounds_error=False, fill_value=None)
    return {
        (0, 0): RegularGridInterpolator((x_closed, t_grid), _close(U_per), **kw),
        (1, 0): RegularGridInterpolator((x_closed, t_grid), _close(Ux_per), **kw),
        (0, 1): RegularGridInterpolator((x_closed, t_grid), _close(Ut_per), **kw),
        (2, 0): RegularGridInterpolator((x_closed, t_grid), _close(Uxx_per), **kw),
        (1, 1): RegularGridInterpolator((x_closed, t_grid), _close(Uxt_per), **kw),
        (0, 2): RegularGridInterpolator((x_closed, t_grid), _close(Utt_per), **kw),
    }


def true_sol_with_derivatives(
    x: np.ndarray,
    p_D: float,
    p_r1: float,
    p_r3: float,
    p_a1: float,
    p_a2: float,
    p_a3: float,
    p_T: float = 1.0,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Evaluates the spectral Allen-Cahn ground truth and its derivatives up to order 2."""
    assert np.ndim(x) == 2 and x.shape[1] == 2
    interps = _solve_allen_cahn_spectral(p_D, p_r1, p_r3, p_a1, p_a2, p_a3, p_T)
    return {k: fn(x) for k, fn in interps.items()}


def setup_config_func(
    params: dict,
    linearization: str = 'gauss_newton',
    free_boundaries: Sequence[str] = ('t_max',),
):
    domain = [(-1.0, 1.0), (0.0, params['p_T'])]
    pde_kwargs = {
        'operators': make_reaction_diffusion_operators(),
        'linearization': linearization,
        'free_boundaries': list(free_boundaries),
        'force': force,
    }
    true_params = {
        'u_t': 1.0,
        'u_xx': -float(params['p_D']),
        'u': -float(params['p_r1']),
        'u^3': float(params['p_r3']),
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
