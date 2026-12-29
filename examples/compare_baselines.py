"""
Apples-to-apples baseline comparison + LinearPDEExp.ipynb 4-panel visualization.

CLI usage:
  python compare_baselines.py --benches AnisoHelmholtzDir PoissonDir HighPecletNeu -n 3000 -i 50

Notebook usage (mirrors LinearPDEExp.ipynb):
  from compare_baselines import compare_baselines
  hypothesis = compare_baselines
  for n in N_list:
      hypothesis('AnisoHelmholtzDir', n=n, n_iter=50)
"""
import argparse
import importlib
import inspect
import logging
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import eigh
from scipy.spatial import Delaunay

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import util
from Bsplines import tensor_prod
from ewa import EWABSplinePDE
from ewa_op import FunctionalEWABSplinePDE
from ewa_nl import NonlinearEWABSplinePDE, NonlinearOperator, NonlinearSubOperator
import run_example

logging.disable(logging.CRITICAL)


# =============================================================================
# 1. Generalized Profiling & Two-Stage Spline Baselines (Identical Basis & BCs)
# =============================================================================
class FixedLambdaGenProf(FunctionalEWABSplinePDE):
    """Ramsay et al. (2007) Generalized Profiling with fixed smoothing weight lambda."""

    def __init__(self, *args, fixed_lambda: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_lambda = float(fixed_lambda)

    def _setup_priors_and_lambda(self, X, y, tail_clip=0.01):
        super()._setup_priors_and_lambda(X, y, tail_clip=tail_clip)
        self.lam_grid_ = np.array([self.fixed_lambda], dtype=float)
        self.prior_ = np.array([1.0], dtype=float)


class _SpectralSelectMixin:
    """Mixin replacing EWA Gibbs weights with a single-lambda spectral selector (GCV or REML)."""

    def _select_lambda_idx(self, y_in, d, s, f_p, lam_vec, omega_mat, sm_mat, H_r) -> int:
        raise NotImplementedError

    def fit(self, X, y):
        orig_fit_ewa = util.fit_ewa
        sig = inspect.signature(orig_fit_ewa)
        selector = self._select_lambda_idx

        def _selected_fit_ewa(*args, **kwargs):
            res = orig_fit_ewa(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()

            y_in = bound.arguments['y']
            U = bound.arguments['U']
            V = bound.arguments['V']
            s = bound.arguments['s']
            lam_vec = bound.arguments['lam_vec']
            force_proj = bound.arguments.get('force_proj', None)

            n = len(y_in)
            d = U.T @ y_in / n
            f_p = np.zeros_like(d) if force_proj is None else force_proj

            omega_mat = res['omega_matrix']
            sm_mat = res['shrinkage_matrix']
            H_r = (lam_vec[None, :] * sm_mat) * ((s * d - f_p)[:, None])

            m_best = int(selector(y_in, d, s, f_p, lam_vec, omega_mat, sm_mat, H_r))

            w_sel = np.zeros_like(res['weights'])
            w_sel[m_best] = 1.0
            alpha_sel = d - H_r[:, m_best]
            beta_sel = V @ alpha_sel
            fhat_sel = U @ alpha_sel
            df_sel = float(np.sum(omega_mat[:, m_best]))
            rss_sel = float(np.sum((fhat_sel - y_in) ** 2))
            sigma_sel = float(np.sqrt(rss_sel / max(n - df_sel, 1.0)))

            # Overwrite exact util.fit_ewa keys consumed by ewa.py & ewa_inference.py
            res['weights'] = w_sel
            res['shrink_weight'] = omega_mat[:, m_best].copy()
            res['alpha_hat'] = alpha_sel
            res['beta'] = beta_sel
            res['fhat_ewa'] = fhat_sel
            res['trace_hat'] = df_sel
            res['lam_best'] = float(lam_vec[m_best])
            res['sigma_est'] = sigma_sel
            return res

        util.fit_ewa = _selected_fit_ewa
        try:
            return super().fit(X, y)
        finally:
            util.fit_ewa = orig_fit_ewa


class _GCVSelectMixin(_SpectralSelectMixin):
    """Exact spectral Generalized Cross-Validation (GCV) selector."""

    def _select_lambda_idx(self, y_in, d, s, f_p, lam_vec, omega_mat, sm_mat, H_r) -> int:
        n = len(y_in)
        y_perp_sq = max(float(np.dot(y_in, y_in) - n * np.dot(d, d)), 0.0)
        rss_all = y_perp_sq + n * np.sum(H_r ** 2, axis=0)
        df_all = np.sum(omega_mat, axis=0)
        denom = np.maximum(1.0 - df_all / n, 1e-8)
        gcv = (rss_all / n) / (denom ** 2)
        return int(np.argmin(gcv))


class _REMLSelectMixin(_SpectralSelectMixin):
    """Exact spectral Restricted Maximum Likelihood (REML) selector (Wood 2011; Reiss & Ogden 2009)."""

    def _select_lambda_idx(self, y_in, d, s, f_p, lam_vec, omega_mat, sm_mat, H_r) -> int:
        n = len(y_in)
        s_eps = 1e-10 * max(1.0, float(np.max(s)))
        pos = s > s_eps
        if not np.any(pos):
            return 0
        q0 = int(np.sum(~pos))
        y_perp_sq = max(float(np.dot(y_in, y_in) - n * np.dot(d, d)), 0.0)
        s_pos = s[pos]
        delta_pos = (s * d - f_p)[pos]
        # Exact penalized RSS in restricted likelihood:
        # Q(lam) = y_perp^2 + sum_{s_j>0} n*lam*(s_j d_j - f_{p,j})^2 / (s_j*((1-lam)n + lam*s_j))
        Q_all = y_perp_sq + n * np.sum(
            (lam_vec[None, :] * sm_mat[pos, :]) * ((delta_pos ** 2) / s_pos)[:, None],
            axis=0,
        )
        Q_all = np.maximum(Q_all, 1e-300)
        one_m_om = np.maximum(1.0 - omega_mat[pos, :], 1e-300)
        reml = 0.5 * max(n - q0, 1) * np.log(Q_all) - 0.5 * np.sum(np.log(one_m_om), axis=0)
        return int(np.argmin(reml))


class GCVGenProf(_GCVSelectMixin, FunctionalEWABSplinePDE):
    """Ramsay et al. (2007) Generalized Profiling with GCV-selected single lambda."""
    pass


class REMLGenProf(_REMLSelectMixin, FunctionalEWABSplinePDE):
    """Ramsay et al. (2007) / Wood (2011) Generalized Profiling with exact spectral REML."""
    pass


class NonlinearGCVGenProf(_GCVSelectMixin, NonlinearEWABSplinePDE):
    """Nonlinear Generalized Profiling (Gauss-Newton) with GCV-selected single lambda."""
    pass


class NonlinearREMLGenProf(_REMLSelectMixin, NonlinearEWABSplinePDE):
    """Nonlinear Generalized Profiling (Gauss-Newton) with exact spectral REML."""
    pass


class _TwoStageMixin:
    """Liang & Wu (2008) / Brunel (2008) Two-Stage Penalized Spline Estimator.

    Stage 1: Single-pass thin-plate smoothness EWA B-spline denoiser (1 GEVP, ~0.5-1.5s).
    Stage 2: One-shot weak-form EIV-debiased PDE parameter regression with exact Stage-2
             sandwich parameter covariance (J_alpha_EWA = 0, no PDE feedback loop).
    """

    def __init__(self, *args, **kwargs):
        kwargs['max_iter'] = 1
        kwargs['accelerate'] = False
        super().__init__(*args, **kwargs)
        self._stage1_done = False

    def _build_thin_plate_penalty(self) -> np.ndarray:
        import scipy.sparse as sp
        P_sm = np.zeros((self.total_n_splines, self.total_n_splines), dtype=float)
        if self.deg >= 2:
            for p in range(self.dim):
                d2 = tuple(2 if i == p else 0 for i in range(self.dim))
                K_p = self.compute_K_uv(d2, d2)
                P_sm += K_p.toarray() if sp.issparse(K_p) else np.asarray(K_p, dtype=float)
                for q in range(p + 1, self.dim):
                    d11 = tuple(1 if i in (p, q) else 0 for i in range(self.dim))
                    K_pq = self.compute_K_uv(d11, d11)
                    P_sm += 2.0 * (K_pq.toarray() if sp.issparse(K_pq) else np.asarray(K_pq, dtype=float))
        else:
            for p in range(self.dim):
                d1 = tuple(1 if i == p else 0 for i in range(self.dim))
                K_p = self.compute_K_uv(d1, d1)
                P_sm += K_p.toarray() if sp.issparse(K_p) else np.asarray(K_p, dtype=float)
        return 0.5 * (P_sm + P_sm.T)

    def _build_penalty_and_force(self, coef_vals: np.ndarray):
        import scipy.sparse as sp
        if not hasattr(self, '_P_smooth_ts_') or self._P_smooth_ts_ is None:
            self._P_smooth_ts_ = self._build_thin_plate_penalty()
        P_sm = self._P_smooth_ts_
        if len(self.boundary_conditions) > 0:
            T_mat = self.T_matrix_.toarray() if sp.issparse(self.T_matrix_) else self.T_matrix_
            return T_mat.T @ P_sm @ T_mat, -T_mat.T @ (P_sm @ self.d_vec_)
        return P_sm, np.zeros(self.total_n_splines, dtype=float)

    def _solve_field_ewa_step(self, coef_vals: np.ndarray):
        if self._stage1_done:
            return
        super()._solve_field_ewa_step(coef_vals)
        self._stage1_done = True

    def fit(self, X, y):
        self._stage1_done = False
        self._P_smooth_ts_ = None
        return super().fit(X, y)

    def compute_asymptotic_variance(self, theta, fit_res, y_fit, force_proj, lam_vec, U, V, s):
        nl_indices = getattr(self, '_nl_indices', None) or []
        orig_Fg = {}
        if nl_indices:
            self._refresh_nonlinear_operators(self.beta_full_, theta, scheme='gauss_newton')
            orig_Fg = {idx: self.F_g_dict[idx].copy() for idx in nl_indices}
            self._in_final_variance = True

        try:
            if nl_indices:
                K_tot_I = sum(theta[i] * self._K_I_list[i] for i in range(self._n_ops))
                for idx in nl_indices:
                    f_nl = self._f_nl_I_curr[idx]
                    if np.any(f_nl != 0.0):
                        invM_fnl = self._M_I_solver(f_nl)
                        self.F_g_dict[idx] = orig_Fg[idx] + np.asarray(
                            K_tot_I.T @ invM_fnl, dtype=float
                        ).ravel()

            n = len(y_fit)
            T = self._trainable_idx
            K = len(T)
            sig2 = fit_res['sigma_est'] ** 2
            gamma = fit_res['gamma']
            weights = fit_res['weights']
            shrinkage_matrix = fit_res['shrinkage_matrix']
            alpha_ewa = fit_res['alpha_hat']
            p = len(alpha_ewa)

            d = U.T @ y_fit / n
            f_p = np.zeros(p) if force_proj is None else force_proj
            omega_matrix = fit_res['omega_matrix']
            H_lam = 1.0 - omega_matrix
            H_s = lam_vec[np.newaxis, :] * shrinkage_matrix
            H_r = H_s * ((s * d - f_p)[:, np.newaxis])

            Xi, cov_beta_sqrt = self.compute_cov_beta(
                omega_matrix, weights, H_lam, H_r, V, sig2, n, gamma
            )
            _, H_matrices, force_proj_grad = self.compute_pde_projected_operators(
                theta, V, d, self._omega_dict, self.F_g_dict
            )

            gram_new = self.compute_theta_system_pde(
                self._omega_dict,
                self.beta_full_,
                theta=theta,
                sigma=self.sigma_est_,
                bias_corrected=self.bias_corrected,
            )[0]
            J_TT = gram_new[np.ix_(T, T)]

            K_tilde = np.zeros((K, p))
            for k in range(K):
                K_tilde[k, :] = H_matrices[k] @ alpha_ewa - force_proj_grad[:, k]

            # Exact Stage-2 sensitivity: Stage 1 field does not depend on theta -> J_alpha_EWA = 0
            J_alpha_EWA = np.zeros((p, K))
            A = J_TT
            K_Xi = K_tilde @ Xi
            B = (sig2 / n) * (K_Xi @ K_Xi.T)
            return A, B, cov_beta_sqrt, K_tilde, J_alpha_EWA
        finally:
            for idx, vec in orig_Fg.items():
                self.F_g_dict[idx] = vec
            if nl_indices:
                self._in_final_variance = False


class TwoStageSpline(_TwoStageMixin, FunctionalEWABSplinePDE):
    """Two-Stage Penalized Spline (Stage-1 thin-plate EWA + Stage-2 weak-form EIV)."""
    pass


class NonlinearTwoStageSpline(_TwoStageMixin, NonlinearEWABSplinePDE):
    """Nonlinear Two-Stage Penalized Spline (Stage-1 thin-plate EWA + Stage-2 dual-EIV)."""

    def __init__(self, *args, **kwargs):
        kwargs['merit_backtracking'] = False
        super().__init__(*args, **kwargs)


# =============================================================================
# 2. Weak-SINDy Baseline (Messenger & Bortz 2021) for Scattered 2D Data
# =============================================================================
def _bump_1d_deriv(x: np.ndarray, center: float, radius: float, order: int, p: int = 4) -> np.ndarray:
    xi = (x - center) / radius
    inside = np.abs(xi) < 1.0
    out = np.zeros_like(x, dtype=float)
    z = xi[inside]
    one_m_z2 = 1.0 - z * z

    if order == 0:
        val = one_m_z2 ** p
    elif order == 1:
        val = -2.0 * p * z * (one_m_z2 ** (p - 1)) / radius
    elif order == 2:
        val = (2.0 * p * (one_m_z2 ** (p - 2)) * ((2.0 * p - 1.0) * z * z - 1.0)) / (radius ** 2)
    elif order == 3:
        val = (
            -4.0 * p * (p - 1.0) * z * (one_m_z2 ** (p - 3)) * ((2.0 * p - 1.0) * z * z - 3.0)
        ) / (radius ** 3)
    else:
        raise ValueError(f"Unsupported derivative order {order}.")

    out[inside] = val
    return out


def _hermite_obs_moments(sub, y: np.ndarray, sig2: float, eiv_debias: bool):
    """Returns (phi_obs, d1, d2, d3, poly_deg) for a linear or polynomial NonlinearSubOperator."""
    if not isinstance(sub, NonlinearSubOperator):
        return y, np.ones_like(y), np.zeros_like(y), np.zeros_like(y), 1

    assert sub.arg_derivs == ((0, 0),), (
        f"Weak-SINDy nonlinear sub-operator currently supports u-only arguments; got {sub.arg_derivs}"
    )
    phi = np.asarray(sub.eval_fn(y), dtype=float).ravel()
    d1 = np.asarray(sub.jac_fns[0](y), dtype=float).ravel()
    d2 = (
        np.asarray(sub.hess_fns[(0, 0)](y), dtype=float).ravel()
        if (sub.hess_fns is not None and (0, 0) in sub.hess_fns)
        else np.zeros_like(y)
    )
    deg = int(sub.poly_degree)
    d3 = np.full_like(y, 6.0) if deg == 3 else np.zeros_like(y)
    if eiv_debias and sig2 > 0.0:
        # Exact first-moment Hermite debiasing: y^2 - sig2, y^3 - 3*sig2*y
        phi = phi - 0.5 * sig2 * d2
    return phi, d1, d2, d3, deg


def _hermite_pair_cov(m1, m2, y: np.ndarray, sig2: float) -> np.ndarray:
    """Pointwise Hermite error covariance Cov(e_{s1}(y_i), e_{s2}(y_i)) under Gaussian noise sig2."""
    _, d1a, d2a, d3a, dega = m1
    _, d1b, d2b, d3b, degb = m2
    # Exact unbiased moment estimation for common polynomial degrees 1, 2, 3
    if dega == 1 and degb == 1:
        return np.full_like(y, sig2)
    u2_hat = np.maximum(y * y - sig2, 0.0)
    if dega == 2 and degb == 2:
        return 4.0 * u2_hat * sig2 + 2.0 * (sig2 ** 2)
    if dega == 3 and degb == 3:
        u4_hat = np.maximum((y ** 4) - 6.0 * sig2 * (y ** 2) + 3.0 * (sig2 ** 2), 0.0)
        return 9.0 * u4_hat * sig2 + 18.0 * u2_hat * (sig2 ** 2) + 6.0 * (sig2 ** 3)
    if {dega, degb} == {1, 2}:
        return 2.0 * y * sig2
    if {dega, degb} == {1, 3}:
        return 3.0 * u2_hat * sig2
    if {dega, degb} == {2, 3}:
        u3_hat = (y ** 3) - 3.0 * sig2 * y
        return 6.0 * u3_hat * sig2 + 6.0 * y * (sig2 ** 2)
    # Generic 2nd-order Hermite approximation
    return sig2 * (d1a * d1b) + 0.5 * (sig2 ** 2) * (d2a * d2b) + (sig2 ** 3 / 6.0) * (d3a * d3b)


def _delaunay_quadrature_weights(X: np.ndarray) -> np.ndarray:
    tri = Delaunay(X, qhull_options="QJ")
    s = tri.simplices
    p0, p1, p2 = X[s[:, 0]], X[s[:, 1]], X[s[:, 2]]
    areas = 0.5 * np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    )
    w = np.zeros(len(X), dtype=float)
    np.add.at(w, s[:, 0], areas / 3.0)
    np.add.at(w, s[:, 1], areas / 3.0)
    np.add.at(w, s[:, 2], areas / 3.0)
    return w


def fit_weak_sindy_2d(
    X: np.ndarray,
    y: np.ndarray,
    domain,
    coef_keys,
    trainable_idx,
    init_vals: np.ndarray,
    force_fn=None,
    operators=None,
    n_test_1d: int = 12,
    radius_frac: float = 0.15,
    bump_power: int = 4,
    eiv_debias: bool = False,
):
    """2D Weak-SINDy on scattered points with Delaunay weights & overlap-aware SEs.
    Supports constant-coefficient derivative-tuple keys, FunctionalEWABSplinePDE
    Operator/SubOperator lists (including piecewise-constant spatial weights), and
    NonlinearOperator/NonlinearSubOperator PDEs with exact Hermite dual EIV debiasing.
    """
    t0 = time.perf_counter()
    w_quad = _delaunay_quadrature_weights(X)
    (x0, x1), (y0, y1) = domain

    has_nonlinear = False
    max_order = 0
    sub_weights = {}
    pw_const_deriv_weights = []
    if operators is not None:
        for op_idx, op in enumerate(operators):
            for s_idx, sub in enumerate(op.sub_operators):
                if isinstance(sub, NonlinearSubOperator):
                    has_nonlinear = True
                    max_order = max(max_order, sub.deriv_u[0], sub.deriv_u[1])
                else:
                    max_order = max(
                        max_order,
                        sub.deriv_u[0] + sub.deriv_v[0],
                        sub.deriv_u[1] + sub.deriv_v[1],
                    )
                if sub.weight_fn is not None:
                    wv = np.asarray(sub.weight_fn(X), dtype=float).ravel()
                    sub_weights[(op_idx, s_idx)] = wv
                    if (
                        not isinstance(sub, NonlinearSubOperator)
                        and sum(sub.deriv_v) > 0
                        and len(np.unique(np.round(wv, 10))) <= 10
                    ):
                        pw_const_deriv_weights.append(wv)
        if pw_const_deriv_weights:
            radius_frac = min(radius_frac, 0.10)
            n_test_1d = max(n_test_1d, 16)
    else:
        for dx_o, dy_o in coef_keys:
            max_order = max(max_order, dx_o, dy_o)

    if max_order >= 3:
        bump_power = max(bump_power, 5)
    if has_nonlinear:
        # Wider test support prevents Delaunay quadrature bias on steep nonlinear fronts/solitons
        # (following Messenger & Bortz 2021 test-function support sizing).
        radius_frac = max(radius_frac, 0.22)

    rx, ry = radius_frac * (x1 - x0), radius_frac * (y1 - y0)
    centers = [
        (cx, cy)
        for cx in np.linspace(x0 + rx, x1 - rx, n_test_1d)
        for cy in np.linspace(y0 + ry, y1 - ry, n_test_1d)
    ]

    m_ops = len(coef_keys)
    Phi_00 = []

    if not has_nonlinear:
        # Exact original linear/functional path (preserves bit-for-bit parity on linear suites)
        Phi_ops = [[] for _ in range(m_ops)]
        for cx, cy in centers:
            bx0 = _bump_1d_deriv(X[:, 0], cx, rx, 0, bump_power)
            by0 = _bump_1d_deriv(X[:, 1], cy, ry, 0, bump_power)
            psi00 = bx0 * by0
            inside = psi00 > 0.0
            if np.count_nonzero(inside) < 10:
                continue
            if pw_const_deriv_weights and any(np.ptp(wv[inside]) > 1e-10 for wv in pw_const_deriv_weights):
                continue

            Phi_00.append(w_quad * psi00)
            bx_c, by_c = {0: bx0}, {0: by0}

            if operators is not None:
                for op_idx, op in enumerate(operators):
                    row_op = np.zeros(len(X), dtype=float)
                    for s_idx, sub in enumerate(op.sub_operators):
                        dx_o = sub.deriv_u[0] + sub.deriv_v[0]
                        dy_o = sub.deriv_u[1] + sub.deriv_v[1]
                        if dx_o not in bx_c:
                            bx_c[dx_o] = _bump_1d_deriv(X[:, 0], cx, rx, dx_o, bump_power)
                        if dy_o not in by_c:
                            by_c[dy_o] = _bump_1d_deriv(X[:, 1], cy, ry, dy_o, bump_power)
                        sign = -1.0 if (sum(sub.deriv_v) % 2 == 1) else 1.0
                        term = sign * sub.coeff * w_quad * bx_c[dx_o] * by_c[dy_o]
                        if (op_idx, s_idx) in sub_weights:
                            term = term * sub_weights[(op_idx, s_idx)]
                        row_op += term
                    Phi_ops[op_idx].append(row_op)
            else:
                for op_idx, key in enumerate(coef_keys):
                    dx_o, dy_o = key
                    if dx_o not in bx_c:
                        bx_c[dx_o] = _bump_1d_deriv(X[:, 0], cx, rx, dx_o, bump_power)
                    if dy_o not in by_c:
                        by_c[dy_o] = _bump_1d_deriv(X[:, 1], cy, ry, dy_o, bump_power)
                    sign = -1.0 if ((dx_o + dy_o) % 2 == 1) else 1.0
                    Phi_ops[op_idx].append(sign * w_quad * bx_c[dx_o] * by_c[dy_o])

        Phi_mats = [np.vstack(Phi_ops[i]) for i in range(m_ops)]
        Phi_00_mat = np.vstack(Phi_00)
        M_test = Phi_00_mat.shape[0]

        Z = np.column_stack([P @ y for P in Phi_mats])
        g_ws = (Phi_00_mat @ force_fn(X)) if (force_fn is not None) else np.zeros(M_test)

        T = list(trainable_idx)
        Tc = [i for i in range(m_ops) if i not in T]
        theta_fixed = init_vals[Tc]

        G_raw = Z.T @ Z
        v_vec = Z.T @ g_ws
        theta_T_ols = np.linalg.solve(G_raw[np.ix_(T, T)], v_vec[T] - G_raw[np.ix_(T, Tc)] @ theta_fixed)
        theta_full = init_vals.copy()
        theta_full[T] = theta_T_ols

        L_mat = sum(theta_full[a] * Phi_mats[a] for a in range(m_ops))
        resid = L_mat @ y - g_ws
        sig2_hat = float(np.dot(resid, resid)) / max(float(np.sum(L_mat ** 2)), 1e-12)
        sig2_hat *= M_test / max(M_test - len(T), 1)

        if eiv_debias:
            G_bias = sig2_hat * np.array(
                [[float(np.sum(Phi_mats[a] * Phi_mats[b])) for b in range(m_ops)] for a in range(m_ops)]
            )
            try:
                mu_max = float(np.max(eigh(G_bias[np.ix_(T, T)], G_raw[np.ix_(T, T)], eigvals_only=True)))
            except np.linalg.LinAlgError:
                mu_max = np.inf
            eta = 1.0 if mu_max <= 0.95 else (0.95 / mu_max if (np.isfinite(mu_max) and mu_max > 0.0) else 0.0)
            G_use = G_raw - eta * G_bias
            theta_T = np.linalg.solve(G_use[np.ix_(T, T)], v_vec[T] - G_use[np.ix_(T, Tc)] @ theta_fixed)
            theta_full[T] = theta_T
            L_mat = sum(theta_full[a] * Phi_mats[a] for a in range(m_ops))
            resid = L_mat @ y - g_ws
            sig2_hat = float(np.dot(resid, resid)) / max(float(np.sum(L_mat ** 2)), 1e-12)
            sig2_hat *= M_test / max(M_test - len(T), 1)
        else:
            G_use = G_raw

        A_inv = np.linalg.inv(G_use[np.ix_(T, T)])
        ZTL = Z[:, T].T @ L_mat
        cov_theta = A_inv @ (sig2_hat * (ZTL @ ZTL.T)) @ A_inv.T
        return theta_full, cov_theta, time.perf_counter() - t0

    # --- Nonlinear Weak-SINDy path (supports Burgers, KdV, Allen-Cahn, general polynomial PDEs) ---
    Phi_subs = [[[] for _ in op.sub_operators] for op in operators]
    for cx, cy in centers:
        bx0 = _bump_1d_deriv(X[:, 0], cx, rx, 0, bump_power)
        by0 = _bump_1d_deriv(X[:, 1], cy, ry, 0, bump_power)
        psi00 = bx0 * by0
        inside = psi00 > 0.0
        if np.count_nonzero(inside) < 10:
            continue
        if pw_const_deriv_weights and any(np.ptp(wv[inside]) > 1e-10 for wv in pw_const_deriv_weights):
            continue

        Phi_00.append(w_quad * psi00)
        bx_c, by_c = {0: bx0}, {0: by0}
        for op_idx, op in enumerate(operators):
            for s_idx, sub in enumerate(op.sub_operators):
                if isinstance(sub, NonlinearSubOperator):
                    dx_o, dy_o = sub.deriv_u[0], sub.deriv_u[1]
                    sign = 1.0
                else:
                    dx_o = sub.deriv_u[0] + sub.deriv_v[0]
                    dy_o = sub.deriv_u[1] + sub.deriv_v[1]
                    sign = -1.0 if (sum(sub.deriv_v) % 2 == 1) else 1.0
                if dx_o not in bx_c:
                    bx_c[dx_o] = _bump_1d_deriv(X[:, 0], cx, rx, dx_o, bump_power)
                if dy_o not in by_c:
                    by_c[dy_o] = _bump_1d_deriv(X[:, 1], cy, ry, dy_o, bump_power)
                term = sign * sub.coeff * w_quad * bx_c[dx_o] * by_c[dy_o]
                if (op_idx, s_idx) in sub_weights:
                    term = term * sub_weights[(op_idx, s_idx)]
                Phi_subs[op_idx][s_idx].append(term)

    Phi_sub_mats = [[np.vstack(rows) for rows in op_rows] for op_rows in Phi_subs]
    Phi_00_mat = np.vstack(Phi_00)
    M_test = Phi_00_mat.shape[0]
    g_ws = (Phi_00_mat @ force_fn(X)) if (force_fn is not None) else np.zeros(M_test)

    # Model-free local noise variance estimate for nonlinear Hermite debiasing & SEs
    sig2_hat = float(util.gsj_est(X, y) ** 2)
    sub_moments = [
        [_hermite_obs_moments(sub, y, sig2_hat, eiv_debias=eiv_debias) for sub in op.sub_operators]
        for op in operators
    ]
    Z = np.column_stack([
        sum(P_s @ m_s[0] for P_s, m_s in zip(Phi_sub_mats[a], sub_moments[a]))
        for a in range(m_ops)
    ])

    T = list(trainable_idx)
    Tc = [i for i in range(m_ops) if i not in T]
    theta_fixed = init_vals[Tc]
    G_raw = Z.T @ Z
    v_vec = Z.T @ g_ws
    theta_full = init_vals.copy()

    if eiv_debias:
        G_bias = np.zeros((m_ops, m_ops), dtype=float)
        for a in range(m_ops):
            for b in range(a, m_ops):
                val = 0.0
                for P_a, m_a in zip(Phi_sub_mats[a], sub_moments[a]):
                    for P_b, m_b in zip(Phi_sub_mats[b], sub_moments[b]):
                        c_ab = _hermite_pair_cov(m_a, m_b, y, sig2_hat)
                        val += float(np.sum((P_a * P_b) * c_ab[None, :]))
                G_bias[a, b] = G_bias[b, a] = val
        try:
            mu_max = float(np.max(eigh(G_bias[np.ix_(T, T)], G_raw[np.ix_(T, T)], eigvals_only=True)))
        except np.linalg.LinAlgError:
            mu_max = np.inf
        eta = 1.0 if mu_max <= 0.95 else (0.95 / mu_max if (np.isfinite(mu_max) and mu_max > 0.0) else 0.0)
        G_use = G_raw - eta * G_bias
    else:
        G_use = G_raw

    theta_T = np.linalg.solve(G_use[np.ix_(T, T)], v_vec[T] - G_use[np.ix_(T, Tc)] @ theta_fixed)
    theta_full[T] = theta_T

    # Exact overlap-aware heteroskedastic Hermite sandwich covariance for theta_T
    A_inv = np.linalg.inv(G_use[np.ix_(T, T)])
    Q_subs = [[Z[:, T].T @ P_s for P_s in Phi_sub_mats[a]] for a in range(m_ops)]
    meat = np.zeros((len(T), len(T)), dtype=float)
    for a in range(m_ops):
        for b in range(m_ops):
            w_ab = float(theta_full[a] * theta_full[b])
            if w_ab == 0.0:
                continue
            for Q_a, m_a in zip(Q_subs[a], sub_moments[a]):
                for Q_b, m_b in zip(Q_subs[b], sub_moments[b]):
                    c_ab = _hermite_pair_cov(m_a, m_b, y, sig2_hat)
                    meat += w_ab * ((Q_a * c_ab[None, :]) @ Q_b.T)
    meat = 0.5 * (meat + meat.T)
    cov_theta = A_inv @ meat @ A_inv.T
    return theta_full, cov_theta, time.perf_counter() - t0


# =============================================================================
# 3. LinearPDEExp.ipynb-Style 4-Panel Comparative Dashboard
# =============================================================================
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from pathlib import Path


def _compute_param_stats(res: pd.DataFrame, param_df):
    """Computes per-method, per-parameter MSE/RMSE, Bias² share, Coverage, CI Width, SE/SD, and Winkler Score."""
    df = res.astype(float)
    all_groups = list(dict.fromkeys(df.index.get_level_values(0).tolist()))
    ref_pdf = param_df[all_groups[0]] if isinstance(param_df, dict) else param_df
    trainable_rows = ref_pdf[ref_pdf["Role"].astype(str).str.lower() == "trainable"]

    descriptors = []
    for t_pos, (_, row) in enumerate(trainable_rows.iterrows()):
        param_idx = int(str(row["Index"]).split("_")[-1])
        op_label = str(row["Operator"])
        true_v = float(row["True_Value"]) if pd.notna(row["True_Value"]) else np.nan
        descriptors.append((param_idx, t_pos, op_label, true_v))

    rows = []
    for g in all_groups:
        df_g = df.xs(g, level=0)
        for param_idx, t_pos, op_label, true_v in descriptors:
            ests = df_g[f"coef_mean_{param_idx}"].dropna().values
            v_col = (
                f"coef_var_{t_pos}_{t_pos}"
                if f"coef_var_{t_pos}_{t_pos}" in df_g.columns
                else f"coef_var_{param_idx}_{param_idx}"
            )
            vars_ = df_g[v_col].dropna().values
            m_len = min(len(ests), len(vars_))
            ests, ses = ests[:m_len], np.sqrt(np.maximum(vars_[:m_len], 1e-16))

            err = ests - true_v if not np.isnan(true_v) else ests
            is_rel = (not np.isnan(true_v)) and (abs(true_v) > 1e-6)
            scale = abs(true_v) if is_rel else 1.0

            mse = float(np.mean(err ** 2))
            rmse = float(np.sqrt(mse))
            bias2 = float(np.mean(err) ** 2)
            sd_emp = float(np.std(ests, ddof=1)) if m_len > 1 else 0.0
            rep_se = float(np.mean(ses))

            cov95 = float(np.mean(np.abs(err) <= 1.95996 * ses)) * 100.0
            width95 = float(np.mean(2.0 * 1.95996 * ses))
            se_sd = rep_se / max(sd_emp, 1e-12) # theo vs emp SE

            lo, hi = ests - 1.95996 * ses, ests + 1.95996 * ses
            winkler95 = float(np.mean(
                (hi - lo)
                + 40.0 * np.maximum(lo - true_v, 0.0)
                + 40.0 * np.maximum(true_v - hi, 0.0)
            )) if not np.isnan(true_v) else np.nan

            rows.append({
                "method": g,
                "param_idx": param_idx,
                "op_label": op_label,
                "true_v": true_v,
                "is_rel": is_rel,
                "n_iter": m_len,
                "rmse_val": (rmse / scale) * 100.0 if is_rel else rmse,
                "mse_val": (mse / (scale ** 2)) * 1e4 if is_rel else mse,
                "bias_pct_mse": 100.0 * bias2 / max(mse, 1e-30),
                "cov95": cov95,
                "width95_val": (width95 / scale) * 100.0 if is_rel else width95,
                "se_sd": se_sd,
                "winkler95_val": (winkler95 / scale) * 100.0 if (is_rel and np.isfinite(winkler95)) else winkler95,
                "abs_err_arr": (np.abs(err) / scale) * 100.0 if is_rel else np.abs(err),
            })

    return pd.DataFrame(rows), all_groups, descriptors

from scipy.stats import norm


def _draw_param_panels(ax_err, ax_uq, res, param_df, color_map, marker_map, annot=True, uq_mode="se_ratio"):
    """
    Draws the 2-part parameter comparison onto (ax_err, ax_uq):
      - ax_err: Log-scale Relative RMSE bars + replicate |Error| median/IQR + Bias² share of MSE.
      - ax_uq :
          'se_ratio' -> Empirical 95% Coverage vs. SE/SD ratio with exact zero-bias curve 2*Phi(1.96*r)-1
          'pareto'   -> Empirical 95% Coverage vs. Mean 95% CI Width (log scale)
          'bar'      -> Grouped 95% Coverage bars annotated with CI Width & SE/SD
    """
    stats_df, all_groups, descriptors = _compute_param_stats(res, param_df)
    n_groups, n_params = len(all_groups), len(descriptors)
    all_rel = bool(stats_df["is_rel"].all())
    unit_lbl = "Relative (%)" if all_rel else "Magnitude"
    unit_sym = "%" if all_rel else ""

    y_p = np.arange(n_params)
    bar_h = 0.78 / max(n_groups, 1)
    offsets = np.linspace(-bar_h * (n_groups - 1) / 2, bar_h * (n_groups - 1) / 2, n_groups)

    def _fmt_op(op_str: str) -> str:
        s = str(op_str).strip()
        return s if (s.startswith("$") and s.endswith("$")) else f"${s}$"

    param_tick_lbls = [
        f"{_fmt_op(op)}\n($\\theta^*={tv:.3g}$)" if not np.isnan(tv) else _fmt_op(op)
        for _, _, op, tv in descriptors
    ]

    # --- Panel D1: Distance to Truth (Log-Scale RMSE & Bias² Share) ---
    for g_idx, g in enumerate(all_groups):
        sub_g = stats_df[stats_df["method"] == g].set_index("param_idx")
        for i, (param_idx, _, _, _) in enumerate(descriptors):
            row = sub_g.loc[param_idx]
            y_pos = y_p[i] + offsets[g_idx]
            rmse_v = max(row["rmse_val"], 1e-6)

            ax_err.barh(
                y_pos, rmse_v, height=bar_h * 0.82,
                color=color_map[g], alpha=0.80, edgecolor="black", linewidth=0.8, zorder=2
            )
            q25, med, q75 = np.percentile(row["abs_err_arr"], [25, 50, 75])
            ax_err.errorbar(
                med, y_pos,
                xerr=[[max(med - q25, 0.0)], [max(q75 - med, 0.0)]],
                fmt="o", color="black", ecolor="black", elinewidth=1.1, markersize=3.0, capsize=2, zorder=4
            )
            if annot:
                lbl = f" {rmse_v:.2f}{unit_sym} (Bias²={row['bias_pct_mse']:.0f}%)"
                ax_err.annotate(
                    lbl, xy=(max(rmse_v, q75), y_pos), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=7.6, fontweight="bold", color=color_map[g],
                )

    ax_err.set_xscale("log")
    x_min_1 = max(float(stats_df["rmse_val"].min()) * 0.35, 1e-3)
    x_max_1 = max(float(stats_df["rmse_val"].max()), 1.0)
    ax_err.set_xlim(left=x_min_1, right=x_max_1 * (9.5 if annot else 1.8))
    ax_err.set_yticks(y_p)
    ax_err.set_yticklabels(param_tick_lbls, fontsize=9.5)
    ax_err.set_xlabel(f"Distance to Truth: {unit_lbl} RMSE (Log Scale — Lower is Better)", fontweight="bold")
    ax_err.set_title("D1. Parameter Accuracy: RMSE & Bias² Share of MSE", fontweight="bold")
    ax_err.grid(axis="x", which="both", ls="--", alpha=0.45)

    h1 = [Patch(facecolor=color_map[g], alpha=0.80, edgecolor="black", label=g) for g in all_groups]
    h1.append(Line2D([0], [0], color="black", marker="o", markersize=4, lw=1.1, label="|Err| Median ± IQR"))
    ax_err.legend(handles=h1, loc="lower right", fontsize=7.6, frameon=True, facecolor="white")

    # --- Panel D2: Inference Calibration ---
    n_iter = int(stats_df["n_iter"].iloc[0])
    mc_half = 1.96 * np.sqrt(0.95 * 0.05 / max(n_iter, 1)) * 100.0

    if uq_mode == "se_ratio":
        r_vals = stats_df["se_sd"].values
        x_lo = max(0.05, min(0.55, float(np.nanmin(r_vals)) - 0.15))
        x_hi = max(1.45, float(np.nanmax(r_vals)) + 0.25)

        # Target crosshairs + well-calibrated bands
        ax_uq.axvline(1.0, color="crimson", ls="--", lw=1.4, zorder=2)
        ax_uq.axvspan(0.85, 1.15, color="crimson", alpha=0.06, zorder=1)
        ax_uq.axhline(95.0, color="#2ca02c", ls="--", lw=1.4, zorder=2)
        ax_uq.axhspan(max(95.0 - mc_half, 0.0), min(95.0 + mc_half, 100.0), color="#2ca02c", alpha=0.10, zorder=1)

        # Theoretical zero-bias calibration curve: Cov95(r) = 2*Phi(1.96*r) - 1
        r_grid = np.linspace(x_lo, x_hi, 250)
        cov_unbiased = (2.0 * norm.cdf(1.95996 * r_grid) - 1.0) * 100.0
        ax_uq.plot(r_grid, cov_unbiased, color="#4a5568", ls=":", lw=1.8, zorder=3)

        # Ideal bull's-eye marker at (1.0, 95%)
        ax_uq.scatter([1.0], [95.0], marker="*", s=180, color="gold", edgecolor="black", lw=0.9, zorder=6)

        for g in all_groups:
            sub_g = stats_df[stats_df["method"] == g].set_index("param_idx")
            xs = [sub_g.loc[p_idx, "se_sd"] for p_idx, _, _, _ in descriptors]
            ys = [sub_g.loc[p_idx, "cov95"] for p_idx, _, _, _ in descriptors]
            if len(xs) > 1:
                ax_uq.plot(xs, ys, color=color_map[g], alpha=0.45, lw=1.4, zorder=4)

            for i, (param_idx, _, op, _) in enumerate(descriptors):
                row = sub_g.loc[param_idx]
                ax_uq.scatter(
                    row["se_sd"], row["cov95"],
                    color=color_map[g], marker=marker_map[g],
                    s=90 if i == 0 else 62, edgecolor="black", linewidth=0.9,
                    alpha=0.92 if i == 0 else 0.65, zorder=5
                )
                if annot:
                    y_off = 7 if i == 0 else -11
                    ax_uq.annotate(
                        f"{_fmt_op(op)} (W={row['width95_val']:.1f}{unit_sym})",
                        xy=(row["se_sd"], row["cov95"]),
                        xytext=(6, y_off), textcoords="offset points",
                        fontsize=7.1, fontweight="bold", color=color_map[g],
                    )

        ax_uq.set_xlim(x_lo, x_hi)
        ax_uq.set_ylim(-6.0, 107.0)
        ax_uq.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax_uq.set_xlabel(r"SE Calibration Ratio $\overline{\mathrm{SE}}(\hat{\theta}) / \mathrm{SD}_{\mathrm{emp}}(\hat{\theta})$ (Target $= 1.0$)", fontweight="bold")
        ax_uq.set_ylabel("Empirical 95% Coverage (%)", fontweight="bold")
        ax_uq.set_title("D2. Inference Calibration: Coverage vs. SE/SD Ratio", fontweight="bold")
        ax_uq.grid(True, ls="--", alpha=0.45)

        h2 = [
            Line2D([0], [0], marker="*", color="w", markerfacecolor="gold", markeredgecolor="black",
                   markersize=10, label="Ideal (SE/SD=1, Cov=95%)"),
            Line2D([0], [0], color="#4a5568", ls=":", lw=1.8, label=r"Zero-Bias Curve $2\Phi(1.96r)-1$"),
            *[Line2D([0], [0], marker=marker_map[g], color="w", markerfacecolor=color_map[g],
                     markeredgecolor="black", markersize=7, label=g) for g in all_groups],
        ]
        ax_uq.legend(handles=h2, loc="center left", fontsize=7.4, frameon=True, facecolor="white")

    elif uq_mode == "pareto":
        ax_uq.axhline(95.0, color="#2ca02c", ls="--", lw=1.6, zorder=2)
        ax_uq.axhspan(max(95.0 - mc_half, 0.0), min(95.0 + mc_half, 100.0), color="#2ca02c", alpha=0.12, zorder=1)

        for g in all_groups:
            sub_g = stats_df[stats_df["method"] == g].set_index("param_idx")
            xs = [sub_g.loc[p_idx, "width95_val"] for p_idx, _, _, _ in descriptors]
            ys = [sub_g.loc[p_idx, "cov95"] for p_idx, _, _, _ in descriptors]
            if len(xs) > 1:
                ax_uq.plot(xs, ys, color=color_map[g], alpha=0.45, lw=1.4, zorder=3)
            for i, (param_idx, _, op, _) in enumerate(descriptors):
                row = sub_g.loc[param_idx]
                ax_uq.scatter(
                    row["width95_val"], row["cov95"],
                    color=color_map[g], marker=marker_map[g],
                    s=88 if i == 0 else 62, edgecolor="black", linewidth=0.9,
                    alpha=0.92 if i == 0 else 0.65, zorder=5
                )
                if annot:
                    y_off = 7 if i == 0 else -11
                    ax_uq.annotate(
                        f"{_fmt_op(op)}: SE/SD={row['se_sd']:.2f}",
                        xy=(row["width95_val"], row["cov95"]),
                        xytext=(6, y_off), textcoords="offset points",
                        fontsize=7.2, fontweight="bold", color=color_map[g],
                    )

        ax_uq.set_xscale("log")
        ax_uq.set_xlim(max(float(stats_df["width95_val"].min()) * 0.6, 1e-3), max(float(stats_df["width95_val"].max()) * 2.8, 1.0))
        ax_uq.set_ylim(-6.0, 107.0)
        ax_uq.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax_uq.set_xlabel(f"Mean 95% CI Width: {unit_lbl} (Log Scale — Left is Sharper)", fontweight="bold")
        ax_uq.set_ylabel("Empirical 95% Coverage (%)", fontweight="bold")
        ax_uq.set_title("D2. Parameter Coverage vs. CI Sharpness (Top-Left = Ideal)", fontweight="bold")
        ax_uq.grid(True, which="both", ls="--", alpha=0.45)

        h2 = [
            Line2D([0], [0], color="#2ca02c", ls="--", lw=1.6, label=f"Nominal 95% (±{mc_half:.1f}% MC)"),
            *[Line2D([0], [0], marker=marker_map[g], color="w", markerfacecolor=color_map[g],
                     markeredgecolor="black", markersize=7, label=g) for g in all_groups],
        ]
        ax_uq.legend(handles=h2, loc="center right", fontsize=7.6, frameon=True, facecolor="white")

    else:  # uq_mode == "bar"
        ax_uq.axvline(95.0, color="#2ca02c", ls="--", lw=1.6, zorder=3)
        ax_uq.axvspan(max(95.0 - mc_half, 0.0), min(95.0 + mc_half, 100.0), color="#2ca02c", alpha=0.12, zorder=1)
        for g_idx, g in enumerate(all_groups):
            sub_g = stats_df[stats_df["method"] == g].set_index("param_idx")
            for i, (param_idx, _, _, _) in enumerate(descriptors):
                row = sub_g.loc[param_idx]
                y_pos = y_p[i] + offsets[g_idx]
                ax_uq.barh(
                    y_pos, row["cov95"], height=bar_h * 0.82,
                    color=color_map[g], alpha=0.80, edgecolor="black", linewidth=0.8, zorder=2
                )
                if annot:
                    lbl = f" {row['cov95']:.0f}% | W={row['width95_val']:.2f}{unit_sym} | SE/SD={row['se_sd']:.2f}"
                    ax_uq.annotate(
                        lbl, xy=(row["cov95"], y_pos), xytext=(3, 0),
                        textcoords="offset points", ha="left", va="center",
                        fontsize=7.3, fontweight="bold", color=color_map[g],
                    )
        ax_uq.set_xlim(0, 152 if annot else 108)
        ax_uq.set_yticks(y_p)
        ax_uq.set_yticklabels(param_tick_lbls, fontsize=9.5)
        ax_uq.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax_uq.set_xlabel("Empirical 95% CI Coverage (%)", fontweight="bold")
        ax_uq.set_title("D2. Parameter 95% Coverage, CI Width (W) & SE/SD Calibration", fontweight="bold")
        ax_uq.grid(axis="x", ls="--", alpha=0.45)

    return stats_df


def plot_param_comparison(
    res: pd.DataFrame,
    param_df: dict | pd.DataFrame,
    pde_name: str = "PDE Benchmark",
    save_path: str | None = None,
    annot: bool = True,
    uq_mode: str = "pareto",
):
    """Standalone 2-panel Parameter Comparison (D1: Log RMSE/Bias² + D2: Coverage vs. Sharpness)."""
    all_groups = list(dict.fromkeys(res.index.get_level_values(0).tolist()))
    palette = ["#1f77b4", "#e6550d", "#2ca02c", "#7b3294", "#d62728", "#8c564b", "#17becf", "#e377c2"]
    markers = ["o", "s", "^", "v", "D", "P", "X", "*"]
    color_map = {g: palette[i % len(palette)] for i, g in enumerate(all_groups)}
    marker_map = {g: markers[i % len(markers)] for i, g in enumerate(all_groups)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6.0), layout="constrained")
    stats_df = _draw_param_panels(ax1, ax2, res, param_df, color_map, marker_map, annot=annot, uq_mode=uq_mode)
    fig.suptitle(f"Parameter Estimation & UQ Comparison: {pde_name}", fontsize=14, fontweight="bold")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return fig, (ax1, ax2), stats_df

def _in_notebook() -> bool:
    """Returns True only when running inside a Jupyter/IPython notebook kernel."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and (
            shell.__class__.__name__ == "ZMQInteractiveShell" or hasattr(shell, "kernel")
        )
    except Exception:
        return False


def plot_baseline_summary(
    res: pd.DataFrame,
    param_df: dict | pd.DataFrame,
    pde_name: str = "PDE Benchmark",
    save_path: str | None = None,
    metric_suffix: str = "test",
    annot: bool = True,
    uq_mode: str = "se_ratio",
    normalize_field_uq: bool = True,
    show= None
):
    """
    5-panel publication dashboard:
      Top row (4 columns):
        A. Merged Field Accuracy (Rel L2/H1/H2) & UQ Sharpness (CRPS/MPIW/Winkler) [cols 0:2, Spline]
        B. Field CI Calibration (90%, 95%, 99%)                                    [col  2,   Spline]
        C. Wall-Clock Computation Time per Fit (s, Log Scale)                      [col  3,   ALL]
      Bottom row (4 columns, ALL methods):
        D1. Distance to Truth (Log-Scale Relative RMSE + Bias² Share of MSE)       [cols 0:2]
        D2. Inference Calibration (Empirical 95% Coverage vs. SE/SD Ratio)         [cols 2:4]
    """
    df = res.astype(float)
    all_groups = list(dict.fromkeys(df.index.get_level_values(0).tolist()))
    palette = ["#1f77b4", "#e6550d", "#2ca02c", "#7b3294", "#d62728", "#8c564b", "#17becf", "#e377c2"]
    markers = ["o", "s", "^", "v", "D", "P", "X", "*"]
    color_map = {g: palette[i % len(palette)] for i, g in enumerate(all_groups)}
    marker_map = {g: markers[i % len(markers)] for i, g in enumerate(all_groups)}

    def get_df_group(g):
        return df.xs(g, level=0)

    def get_val(sub_df, key):
        for k in [f"{key}_{metric_suffix}", f"{key}_grid", f"{key}_test", key]:
            if k in sub_df.columns:
                vals = sub_df[k].dropna().values
                if len(vals) > 0:
                    return vals
        return np.array([])

    field_groups = [
        g for g in all_groups
        if (len(get_val(get_df_group(g), "rel_l2")) > 0 or len(get_val(get_df_group(g), "rmse")) > 0)
    ]
    n_fg = len(field_groups)
    w_f = 0.35 if n_fg == 2 else (0.76 / n_fg if n_fg > 1 else 0.45)
    offs_f = np.linspace(-w_f * (n_fg - 1) / 2, w_f * (n_fg - 1) / 2, n_fg) if n_fg > 1 else [0.0]

    # Recover exact true-field RMS scale (rmse / rel_l2) to put CRPS/MPIW/Winkler on the same % scale
    u_rms_vals = []
    for g in field_groups:
        sub_g = get_df_group(g)
        r_l2 = get_val(sub_g, "rel_l2")
        rmse = get_val(sub_g, "rmse")
        if len(r_l2) > 0 and len(rmse) == len(r_l2):
            valid = r_l2 > 1e-12
            if np.any(valid):
                u_rms_vals.append(np.median(rmse[valid] / r_l2[valid]))
    has_signal = len(u_rms_vals) > 0
    u_rms = float(np.median(u_rms_vals)) if has_signal else 1.0
    use_norm_uq = normalize_field_uq and has_signal

    # GridSpec(2, 4): Row 1 = [A (half), B (quarter), C (quarter)]; Row 2 = [D1 (half), D2 (half)]
    fig = plt.figure(figsize=(20.5, 11.2), layout="constrained")
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.08])
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[0, 3])
    ax_d1 = fig.add_subplot(gs[1, 0:2])
    ax_d2 = fig.add_subplot(gs[1, 2:4])

    # Panel A (Merged): Non-redundant Field Accuracy (Sobolev) + UQ Sharpness & Scoring
    if has_signal:
        uq_scale = (100.0 / u_rms) if use_norm_uq else 1.0
        field_items = [
            ("rel_l2",    "Rel. $L^2$",    100.0),
            ("rel_h1",    "Rel. $H^1$",    100.0),
            ("rel_h2",    "Rel. $H^2$",    100.0),
            ("crps",      "Rel. CRPS"     if use_norm_uq else "CRPS",        uq_scale),
            ("mpiw95",    "Rel. 95% MPIW" if use_norm_uq else "95% MPIW",    uq_scale),
            ("winkler95", "Rel. Winkler"  if use_norm_uq else "Winkler 95%", uq_scale),
        ]
        split_idx = 2.5
    else:
        field_items = [
            ("rmse",      "RMSE",        1.0),
            ("crps",      "CRPS",        1.0),
            ("mpiw95",    "95% MPIW",    1.0),
            ("winkler95", "Winkler 95%", 1.0),
        ]
        split_idx = 0.5

    x_a = np.arange(len(field_items))
    for g_idx, g in enumerate(field_groups):
        df_g = get_df_group(g)
        vals_list = [get_val(df_g, k) * mult for k, _, mult in field_items]
        ax_a.boxplot(
            vals_list, positions=x_a + offs_f[g_idx], widths=w_f * 0.84, patch_artist=True,
            boxprops=dict(facecolor=color_map[g], alpha=0.80, edgecolor="black", lw=0.8),
            medianprops=dict(color="black", lw=1.5), showfliers=False,
        )

    ax_a.axvline(split_idx, color="#718096", ls=":", lw=1.4, zorder=1)
    ax_a.set_yscale("log")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl, _ in field_items], fontsize=9.5)
    y_lbl_a = (
        r"Relative Magnitude (% of $\|u^*\|_{L^2}$, Log Scale)"
        if use_norm_uq
        else ("Relative (%) / Field Units (Log Scale)" if has_signal else "Magnitude (Field Units, Log Scale)")
    )
    ax_a.set_ylabel(y_lbl_a, fontweight="bold")
    ax_a.set_title("A. Field Accuracy (Sobolev) & UQ Sharpness (Spline Methods)", fontweight="bold")
    ax_a.grid(axis="y", which="both", ls="--", alpha=0.45)

    ax_a.text(
        0.25 if has_signal else 0.13, 0.97, "Sobolev Error" if has_signal else "Error",
        transform=ax_a.transAxes, ha="center", va="top",
        fontsize=8.5, fontweight="bold", color="#4a5568",
    )
    ax_a.text(
        0.75 if has_signal else 0.62, 0.97, "UQ Sharpness & Scoring",
        transform=ax_a.transAxes, ha="center", va="top",
        fontsize=8.5, fontweight="bold", color="#4a5568",
    )
    ax_a.legend(
        handles=[Patch(facecolor=color_map[g], alpha=0.80, edgecolor="black", label=g) for g in field_groups],
        loc="lower left", ncol=2, fontsize=7.8, frameon=True, facecolor="white",
    )

    # Panel B: Field Coverage Calibration
    nom = np.array([90.0, 95.0, 99.0])
    xc = np.arange(3)
    ax_b.scatter(xc, nom, color="#2ca02c", s=60, zorder=5, marker="D")
    span = w_f * n_fg / 2 + 0.1
    for i in range(3):
        ax_b.hlines(nom[i], xc[i] - span, xc[i] + span, colors="#2ca02c", ls="--", lw=1.4, zorder=4)
    for g_idx, g in enumerate(field_groups):
        emp = [get_val(get_df_group(g), k) * 100.0 for k in ["cov90", "cov95", "cov99"]]
        ax_b.boxplot(
            emp, positions=xc + offs_f[g_idx], widths=w_f * 0.84, patch_artist=True,
            boxprops=dict(facecolor=color_map[g], alpha=0.80, edgecolor="black", lw=0.8),
            medianprops=dict(color="black", lw=1.5), showfliers=False,
        )
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(["90% CI", "95% CI", "99% CI"], fontsize=9.5)
    ax_b.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax_b.set_ylabel("Coverage (%)", fontweight="bold")
    ax_b.set_title("B. Field CI Calibration", fontweight="bold")
    ax_b.grid(axis="y", ls="--", alpha=0.45)

    # Panel C: Wall-Clock Computation Time per Fit (ALL Methods, Log Scale)
    y_t = np.arange(len(all_groups))
    time_lists = [get_val(get_df_group(g), "time_s") for g in all_groups]
    valid_times = (
        np.concatenate([t for t in time_lists if len(t) > 0])
        if any(len(t) > 0 for t in time_lists) else np.array([])
    )
    bp_t = ax_c.boxplot(
        time_lists, positions=y_t, vert=False, widths=0.58, patch_artist=True,
        medianprops=dict(color="black", lw=1.6), showfliers=False,
    )
    for patch, g in zip(bp_t["boxes"], all_groups):
        patch.set_facecolor(color_map[g])
        patch.set_alpha(0.80)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.8)

    if annot:
        for i, (g, t_arr) in enumerate(zip(all_groups, time_lists)):
            if len(t_arr) > 0:
                med_t = float(np.median(t_arr))
                q25_t, q75_t = np.percentile(t_arr, [25, 75])
                inliers = t_arr[t_arr <= q75_t + 1.5 * (q75_t - q25_t)]
                hi_w = float(np.max(inliers)) if len(inliers) > 0 else med_t
                t_str = f" {med_t:.2f}s" if med_t < 10.0 else f" {med_t:.1f}s"
                ax_c.annotate(
                    t_str, xy=(max(hi_w, med_t), y_t[i]), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=7.8, fontweight="bold", color=color_map[g],
                )

    ax_c.set_xscale("log")
    if len(valid_times) > 0:
        ax_c.set_xlim(
            left=max(float(np.min(valid_times)) * 0.5, 1e-3),
            right=float(np.max(valid_times)) * (5.5 if annot else 1.5),
        )
    ax_c.set_yticks(y_t)
    ax_c.set_yticklabels(all_groups, fontsize=8.8)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Wall-Clock Time per Fit (s, Log Scale)", fontweight="bold")
    ax_c.set_title("C. Computation Time (All Methods)", fontweight="bold")
    ax_c.grid(axis="x", which="both", ls="--", alpha=0.45)

    # Row 2: D1 (Parameter Accuracy) & D2 (Inference Calibration)
    stats_df = _draw_param_panels(
        ax_d1, ax_d2, res, param_df, color_map, marker_map, annot=annot, uq_mode=uq_mode
    )

    fig.suptitle(f"Baseline Comparison Dashboard: {pde_name}", fontsize=14.5, fontweight="bold")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    should_show = _in_notebook() if show is None else show
    if should_show:
        plt.show()
    else:
        plt.close(fig)

    return fig, (ax_a, ax_b, ax_c, ax_d1, ax_d2), stats_df

# =============================================================================
# 4. Drop-In Notebook / CLI Experiment Function (Mirrors LinearPDEExp.ipynb)
# =============================================================================
def _run_seed_all(
    seed, bench_name, n_train, sigma_frac, deg, weak_form, bias_corrected, x_all, y_all, sigma_true,
    include_extra_baselines: bool = True,
):
    logging.disable(logging.CRITICAL)
    mod = importlib.import_module(bench_name)
    params = {k: v['default'] for k, v in mod.PDE_PARAMS.items()}
    domain, pde_kwargs, _ = mod.setup_config_func(params)
    bc_dict = run_example.get_bc_dict(
        mod.true_sol_with_derivatives, domain, boundary_conditions=mod.boundary_conditions, **params
    )

    rng = np.random.default_rng(seed)
    idx_tr = np.sort(rng.choice(len(x_all), size=n_train, replace=False))
    X_tr = x_all[idx_tr]
    y_tr = y_all[idx_tr] + rng.normal(0.0, sigma_true, size=n_train)

    common = dict(
        dim=mod.DIM,
        variables=mod.VARIABLES,
        domain=domain,
        boundary_conditions=bc_dict,
        deg=deg,
        weak_form=weak_form,
        bias_corrected=bias_corrected,
        total_grid_size=10000,
        **pde_kwargs,
    )

    is_nonlinear = any(
        isinstance(op, NonlinearOperator) for op in (pde_kwargs.get('operators') or ())
    ) or any(k in pde_kwargs for k in ('linearization', 'free_boundaries', 'test_bc_orders'))

    if is_nonlinear:
        gn_kw = {**common, 'linearization': 'gauss_newton'}
        pic_kw = {**common, 'linearization': 'picard'}
        spline_specs = [
            ("EWA-GN (Ours)",   lambda: NonlinearEWABSplinePDE(**gn_kw)),
            ("EWA-Picard",      lambda: NonlinearEWABSplinePDE(**pic_kw)),
            ("GenProf-REML",    lambda: NonlinearREMLGenProf(**gn_kw)),
            ("GenProf-GCV",     lambda: NonlinearGCVGenProf(**gn_kw)),
            ("TwoStage-Spline", lambda: NonlinearTwoStageSpline(**gn_kw)),
        ]
    else:
        ewa_cls = FunctionalEWABSplinePDE if 'operators' in pde_kwargs else EWABSplinePDE
        spline_specs = [
            ("EWA (Ours)",        lambda: ewa_cls(**common)),
            *([("GenProf-REML",   lambda: REMLGenProf(**common))] if include_extra_baselines else []),
            ("GenProf-GCV",       lambda: GCVGenProf(**common)),
            *([("TwoStage-Spline", lambda: TwoStageSpline(**common))] if include_extra_baselines else []),
            ("GenProf-Fix(0.05)", lambda: FixedLambdaGenProf(fixed_lambda=0.05, **common)),
            ("GenProf-Fix(0.95)", lambda: FixedLambdaGenProf(fixed_lambda=0.95, **common)),
        ]

    seed_rows = {}
    ref_model = None
    for mname, ctor in spline_specs:
        t0 = time.perf_counter()
        m = ctor()
        m.fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        if ref_model is None:
            ref_model = m

        row = pd.Series({'n_obs': n_train, 'time_s': dt})
        metrics = run_example.evaluate_metrics(
            model=m, domain=domain, true_sol_func=mod.true_sol_with_derivatives, true_params=params, prefix="test"
        )
        for k, v in metrics.items():
            row[k] = v
        for i_c, val in enumerate(m.coef_mean):
            row[f'coef_mean_{i_c}'] = val
        for r_idx, c_idx in np.ndindex(m.coef_var.shape):
            row[f'coef_var_{r_idx}_{c_idx}'] = m.coef_var[r_idx, c_idx]
        seed_rows[mname] = row

    # Weak-SINDy baselines (parameter-only: field metrics remain NaN)
    for mname, debias in [("Weak-SINDy (OLS)", False), ("Weak-SINDy (EIV)", True)]:
        th_full, cov_T, dt_ws = fit_weak_sindy_2d(
            X=X_tr,
            y=y_tr,
            domain=domain,
            coef_keys=ref_model._coef_keys,
            trainable_idx=ref_model._trainable_idx,
            init_vals=ref_model._initial_coef_vals,
            force_fn=pde_kwargs.get('force', None),
            operators=pde_kwargs.get('operators', None),
            eiv_debias=debias,
        )
        row = pd.Series({'n_obs': n_train, 'time_s': dt_ws})
        for i_c, val in enumerate(th_full):
            row[f'coef_mean_{i_c}'] = val
        for r_idx, c_idx in np.ndindex(cov_T.shape):
            row[f'coef_var_{r_idx}_{c_idx}'] = cov_T[r_idx, c_idx]
        seed_rows[mname] = row

    return seed_rows


def compare_baselines(
    bench: str,
    n: int = 3000,
    n_iter: int = 50,
    sf: float = 0.1,
    deg: int = 3,
    w: int = 0,
    b: int = 1,
    n_jobs: int = -1,
    save_dir: str = "./output/Baselines",
    show = None,
    include_extra_baselines: bool = True,
):
    """Drop-in replacement for `hypothesis` in LinearPDEExp.ipynb (supports linear, functional, and nonlinear PDEs)."""
    mod = importlib.import_module(bench)
    params = {k: v['default'] for k, v in mod.PDE_PARAMS.items()}
    domain, pde_kwargs, true_params = mod.setup_config_func(params)

    grid_1d = int(min(getattr(mod, "X_MAX_SIZE", 1_000_000) ** (1 / mod.DIM), getattr(mod, "OVERSAMPLE", 100) * n))
    x_all = tensor_prod(*[np.linspace(*d, grid_1d) for d in domain])
    y_all = next(iter(mod.true_sol_with_derivatives(x_all, **params).values()))
    sigma_true = float(np.std(y_all) * sf)

    out = Parallel(n_jobs=n_jobs)(
        delayed(_run_seed_all)(
            s, bench, n, sf, deg, bool(w), bool(b), x_all, y_all, sigma_true, include_extra_baselines
        )
        for s in range(n_iter)
    )

    method_names = list(out[0].keys())
    res_dict = {}
    param_dict = {}
    is_nonlinear = any(
        isinstance(op, NonlinearOperator) for op in (pde_kwargs.get('operators') or ())
    ) or any(k in pde_kwargs for k in ('linearization', 'free_boundaries', 'test_bc_orders'))
    if is_nonlinear:
        model_cls = NonlinearEWABSplinePDE
    elif 'operators' in pde_kwargs:
        model_cls = FunctionalEWABSplinePDE
    else:
        model_cls = EWABSplinePDE

    for mname in method_names:
        df_m = pd.DataFrame([o[mname] for o in out])
        df_m.index.name = "iter"
        res_dict[mname] = df_m
        param_dict[mname] = run_example.align_pde_params(
            true_params,
            res=df_m,
            pde_kwargs=pde_kwargs,
            variables=mod.VARIABLES,
            dim=mod.DIM,
            model_class=model_cls,
        )

    res = pd.concat(res_dict, names=["method"])

    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res.to_pickle(out_path / f"{bench}_n{n}_res.pkl")
    res.to_csv(out_path / f"{bench}_n{n}_res.csv")

    plot_baseline_summary(
        res,
        param_df=param_dict,
        pde_name=f"{bench} (n={n}, deg={deg}, w={w}, b={b})",
        save_path=str(out_path / f"{bench}_n{n}.jpg"),
        show=show
    )
    return res, param_dict


def compare_nonlinear_baselines(
    bench: str,
    n: int = 3000,
    n_iter: int = 20,
    sf: float = 0.1,
    deg: int = 3,
    w: int = 1,
    b: int = 1,
    n_jobs: int = -1,
    save_dir: str = "./output/BaselinesNonlinear",
    show=None,
):
    """Convenience wrapper for nonlinear PDE benchmarks (defaults to weak_form=1)."""
    return compare_baselines(
        bench=bench, n=n, n_iter=n_iter, sf=sf, deg=deg, w=w, b=b,
        n_jobs=n_jobs, save_dir=save_dir, show=show, include_extra_baselines=True,
    )


if __name__ == "__main__":
    proj_dir = REPO_ROOT
    folder = proj_dir / 'examples'
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

    # filenames = [f.stem for f in folder.glob('*.py') if (f.name.endswith('Dir.py')
    #                                                      or f.name.endswith('Neu.py'))
    #                                                      and not f.name.startswith('Nuclear')]
    filenames = ['ConstNeu', 'HighHelmholtzNeu', 'HighPecletNeu', 'TelegraphNeu', 'AnisoHelmholtzDir']
    print("Available PDE Benchmark Suites in examples/:", filenames)

    parser = argparse.ArgumentParser()
    parser.add_argument("--benches", nargs="+", default=filenames)
    parser.add_argument("-n", "--sample_size", type=int, default=3000)
    parser.add_argument("-sf", "--sigma_frac", type=float, default=0.1)
    parser.add_argument("-deg", "--degree", type=int, default=3)
    parser.add_argument("-w", "--weak_form", type=int, default=1)
    parser.add_argument("-b", "--bias_corrected", type=int, default=1)
    parser.add_argument("-i", "--iteration", type=int, default=50)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--save_dir", type=str, default="./output/Baselines")
    args = parser.parse_args()

    for bench in args.benches:
        compare_baselines(
            bench=bench,
            n=args.sample_size,
            n_iter=args.iteration,
            sf=args.sigma_frac,
            deg=args.degree,
            w=args.weak_form,
            b=args.bias_corrected,
            n_jobs=args.n_jobs,
            save_dir=args.save_dir,
            show=False
        )
