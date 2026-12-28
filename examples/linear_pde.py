"""
Apples-to-apples comparison on scattered 2D PDE data:
  1. EWABSplinePDE (Ours: SURE-EWA + adaptive coupled sandwich SE)
  2. GenProf-GCV   (Ramsay et al. 2007: GCV-selected single lambda + plug-in cascade SE)
  3. GenProf-Fix05 (Ramsay et al. 2007: Fixed lambda=0.05 + cascade SE)
  4. GenProf-Fix95 (Ramsay et al. 2007: Fixed lambda=0.95 + cascade SE)
  5. Weak-SINDy    (Messenger & Bortz 2021: Delaunay quadrature + OLS + overlap-aware SE)
  6. Weak-SINDy-EIV(Debiased Weak-SINDy removing quadratic noise trace + overlap-aware SE)

Usage:
  python benchmark_baselines.py --benches AnisoHelmholtzDir PoissonDir HighPecletNeu --n 3000 --seeds 50
"""
import argparse
import importlib
import inspect
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import eigh
from scipy.spatial import Delaunay

from Bsplines import tensor_prod
import util
from ewa import EWABSplinePDE
from run_example import get_bc_dict

logging.disable(logging.INFO)
sys.path.insert(0, str(Path(__file__).resolve().parent / "examples"))


# =============================================================================
# 1. Generalized Profiling Baselines (Exact Same Spline Basis, BCs, and Omega)
# =============================================================================
class FixedLambdaGenProf(EWABSplinePDE):
    """Ramsay et al. (2007) Generalized Profiling with fixed smoothing weight lambda."""

    def __init__(self, *args, fixed_lambda: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_lambda = float(fixed_lambda)

    def _setup_priors_and_lambda(self, X, y):
        super()._setup_priors_and_lambda(X, y)
        self.lam_grid_ = np.array([self.fixed_lambda], dtype=float)
        self.prior_ = np.array([1.0], dtype=float)


class GCVGenProf(EWABSplinePDE):
    """Ramsay et al. (2007) Generalized Profiling with GCV-selected lambda (one-hot weight)."""

    def fit(self, X, y):
        orig_fit_ewa = util.fit_ewa
        sig = inspect.signature(orig_fit_ewa)

        def _gcv_fit_ewa(*args, **kwargs):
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

            omega_mat = res['omega_matrix']      # (n_I, L)
            sm_mat = res['shrinkage_matrix']     # (n_I, L)
            H_r = (lam_vec[None, :] * sm_mat) * ((s * d - f_p)[:, None])

            # Exact spectral GCV score across all candidate lambdas
            y_perp_sq = max(float(np.dot(y_in, y_in) - n * np.dot(d, d)), 0.0)
            rss = y_perp_sq + n * np.sum(H_r ** 2, axis=0)
            df = np.sum(omega_mat, axis=0)
            denom = np.maximum(1.0 - df / n, 1e-8)
            gcv = (rss / n) / (denom ** 2)
            m_best = int(np.argmin(gcv))

            w_gcv = np.zeros_like(res['weights'])
            w_gcv[m_best] = 1.0
            alpha_gcv = d - H_r[:, m_best]

            res['weights'] = w_gcv
            res['shrink_weight'] = omega_mat[:, m_best].copy()
            res['alpha_hat'] = alpha_gcv
            if 'beta_hat' in res:
                res['beta_hat'] = V @ alpha_gcv
            if 'fhat' in res:
                res['fhat'] = U @ alpha_gcv
            return res

        util.fit_ewa = _gcv_fit_ewa
        try:
            return super().fit(X, y)
        finally:
            util.fit_ewa = orig_fit_ewa


# =============================================================================
# 2. Weak-SINDy Baseline (Messenger & Bortz 2021) for Scattered 2D Data
# =============================================================================
def _bump_1d_deriv(x: np.ndarray, center: float, radius: float, order: int, p: int = 4) -> np.ndarray:
    """Exact derivatives of compactly supported bump phi(xi) = (1 - xi^2)^p, |xi| < 1."""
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
    else:
        raise ValueError(f"Unsupported derivative order {order} for bump test function.")

    out[inside] = val
    return out


def _delaunay_quadrature_weights(X: np.ndarray) -> np.ndarray:
    """Lumped piecewise-linear Delaunay vertex weights w_i = (1/3) sum_{T ni i} Area(T)."""
    tri = Delaunay(X, qhull_options="QJ")
    simplices = tri.simplices
    p0 = X[simplices[:, 0]]
    p1 = X[simplices[:, 1]]
    p2 = X[simplices[:, 2]]
    areas = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                         - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    w = np.zeros(len(X), dtype=float)
    np.add.at(w, simplices[:, 0], areas / 3.0)
    np.add.at(w, simplices[:, 1], areas / 3.0)
    np.add.at(w, simplices[:, 2], areas / 3.0)
    return w


def fit_weak_sindy_2d(
    X: np.ndarray,
    y: np.ndarray,
    domain,
    coef_keys,
    trainable_idx,
    init_vals: np.ndarray,
    force_fn=None,
    n_test_1d: int = 12,
    radius_frac: float = 0.15,
    bump_power: int = 4,
    eiv_debias: bool = False,
):
    """
    2D Weak-SINDy on scattered data using compactly supported bump test functions
    (vanishing up to order p-1 on subdomain boundaries -> zero boundary terms) and
    overlap-aware analytical sandwich standard errors.
    """
    t0 = time.perf_counter()
    w_quad = _delaunay_quadrature_weights(X)

    (x0, x1), (y0, y1) = domain
    Lx, Ly = x1 - x0, y1 - y0
    rx, ry = radius_frac * Lx, radius_frac * Ly
    cx_grid = np.linspace(x0 + rx, x1 - rx, n_test_1d)
    cy_grid = np.linspace(y0 + ry, y1 - ry, n_test_1d)
    centers = [(cx, cy) for cx in cx_grid for cy in cy_grid]

    m_ops = len(coef_keys)
    Phi_ops = {k: [] for k in coef_keys}
    Phi_00 = []

    for cx, cy in centers:
        bx0 = _bump_1d_deriv(X[:, 0], cx, rx, 0, bump_power)
        by0 = _bump_1d_deriv(X[:, 1], cy, ry, 0, bump_power)
        psi00 = bx0 * by0
        if np.count_nonzero(psi00) < 10:
            continue
        Phi_00.append(w_quad * psi00)

        bx_cache = {0: bx0}
        by_cache = {0: by0}
        for key in coef_keys:
            dx_ord, dy_ord = key
            if dx_ord not in bx_cache:
                bx_cache[dx_ord] = _bump_1d_deriv(X[:, 0], cx, rx, dx_ord, bump_power)
            if dy_ord not in by_cache:
                by_cache[dy_ord] = _bump_1d_deriv(X[:, 1], cy, ry, dy_ord, bump_power)
            sign = -1.0 if ((dx_ord + dy_ord) % 2 == 1) else 1.0
            Phi_ops[key].append(sign * w_quad * bx_cache[dx_ord] * by_cache[dy_ord])

    Phi_mats = [np.vstack(Phi_ops[k]) for k in coef_keys]   # each (M_test, n)
    Phi_00_mat = np.vstack(Phi_00)                          # (M_test, n)
    M_test = Phi_00_mat.shape[0]

    # Weak features Z[:, a] = Phi_a @ y
    Z = np.column_stack([P @ y for P in Phi_mats])          # (M_test, m_ops)
    g_ws = (Phi_00_mat @ force_fn(X)) if (force_fn is not None) else np.zeros(M_test)

    T = list(trainable_idx)
    Tc = [i for i in range(m_ops) if i not in T]
    theta_fixed = init_vals[Tc]

    # OLS Weak-SINDy solve
    G_raw = Z.T @ Z
    v_vec = Z.T @ g_ws
    rhs_ols = v_vec[T] - G_raw[np.ix_(T, Tc)] @ theta_fixed
    theta_T_ols = np.linalg.solve(G_raw[np.ix_(T, T)], rhs_ols)

    theta_full = init_vals.copy()
    theta_full[T] = theta_T_ols

    # Self-contained noise variance from weak PDE residual r = L(theta) y - g_ws
    L_mat = sum(theta_full[a] * Phi_mats[a] for a in range(m_ops))  # (M_test, n)
    resid = L_mat @ y - g_ws
    sig2_hat = float(np.dot(resid, resid)) / max(float(np.sum(L_mat ** 2)), 1e-12)
    sig2_hat *= M_test / max(M_test - len(T), 1)

    if eiv_debias:
        # Exact EIV trace E[Z_a^T Z_b] = (z_a^*)^T z_b^* + sigma^2 tr(Phi_a Phi_b^T)
        G_bias = sig2_hat * np.array(
            [[float(np.sum(Phi_mats[a] * Phi_mats[b])) for b in range(m_ops)] for a in range(m_ops)]
        )
        try:
            mu_max = float(np.max(eigh(G_bias[np.ix_(T, T)], G_raw[np.ix_(T, T)], eigvals_only=True)))
        except np.linalg.LinAlgError:
            mu_max = np.inf
        eta = 1.0 if mu_max <= 0.95 else (0.95 / mu_max if (np.isfinite(mu_max) and mu_max > 0.0) else 0.0)
        G_use = G_raw - eta * G_bias
        rhs = v_vec[T] - G_use[np.ix_(T, Tc)] @ theta_fixed
        theta_T = np.linalg.solve(G_use[np.ix_(T, T)], rhs)
        theta_full[T] = theta_T
        L_mat = sum(theta_full[a] * Phi_mats[a] for a in range(m_ops))
        resid = L_mat @ y - g_ws
        sig2_hat = float(np.dot(resid, resid)) / max(float(np.sum(L_mat ** 2)), 1e-12)
        sig2_hat *= M_test / max(M_test - len(T), 1)
    else:
        G_use = G_raw
        theta_T = theta_T_ols

    # Overlap-aware analytical sandwich covariance: A^{-1} (Z_T^T Cov(r) Z_T) A^{-T}
    A_inv = np.linalg.inv(G_use[np.ix_(T, T)])
    Z_T = Z[:, T]
    ZTL = Z_T.T @ L_mat                                     # (|T|, n)
    B_meat = sig2_hat * (ZTL @ ZTL.T)
    cov_theta = A_inv @ B_meat @ A_inv.T
    se_theta = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))

    elapsed = time.perf_counter() - t0
    return theta_T, se_theta, elapsed


# =============================================================================
# 3. Field Metric Helper & Single-Replicate Runner
# =============================================================================
def _eval_spline_field(model, X_eval: np.ndarray, truth_dict: dict):
    preds = model.predict(X_eval)
    u_true = truth_dict[(0, 0)]
    u_hat = np.asarray(preds['fhat'], dtype=float)
    ci_lo = np.asarray(preds['ci_lower'], dtype=float)
    ci_hi = np.asarray(preds['ci_upper'], dtype=float)

    rel_l2 = float(np.linalg.norm(u_hat - u_true) / max(np.linalg.norm(u_true), 1e-12))
    field_cov95 = float(np.mean((u_true >= ci_lo) & (u_true <= ci_hi)) * 100.0)

    # H2 seminorm relative error (second derivatives)
    h2_err_sq, h2_true_sq = 0.0, 0.0
    for key in [(2, 0), (0, 2)]:
        if key in truth_dict:
            d_hat = np.asarray(model.predict_derivative(X_eval, deriv_orders=key), dtype=float).ravel()
            d_true = truth_dict[key]
            h2_err_sq += float(np.sum((d_hat - d_true) ** 2))
            h2_true_sq += float(np.sum(d_true ** 2))
    rel_h2 = np.sqrt(h2_err_sq / max(h2_true_sq, 1e-12)) if h2_true_sq > 0 else np.nan
    return rel_l2, rel_h2, field_cov95


def _run_seed(seed, bench_name, n_train, sigma_frac, deg, weak_form, bias_corrected, x_all, y_all, sigma_true, X_eval, truth_eval):
    logging.disable(logging.INFO)
    mod = importlib.import_module(bench_name)
    params = {k: v['default'] for k, v in mod.PDE_PARAMS.items()}
    domain, pde_kwargs, true_params = mod.setup_config_func(params)
    bc_dict = get_bc_dict(mod.true_sol_with_derivatives, domain, boundary_conditions=mod.boundary_conditions, **params)

    rng = np.random.default_rng(1000 + seed)
    idx = np.sort(rng.choice(len(x_all), size=n_train, replace=False))
    X_tr = x_all[idx]
    y_tr = y_all[idx] + rng.normal(0.0, sigma_true, size=n_train)

    common_kwargs = dict(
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

    spline_models = [
        ("1. EWABSplinePDE (Ours)",   lambda: EWABSplinePDE(**common_kwargs)),
        ("2. GenProf-GCV",            lambda: GCVGenProf(**common_kwargs)),
        ("3. GenProf-Fixed(0.05)",    lambda: FixedLambdaGenProf(fixed_lambda=0.05, **common_kwargs)),
        ("4. GenProf-Fixed(0.95)",    lambda: FixedLambdaGenProf(fixed_lambda=0.95, **common_kwargs)),
    ]

    results = {}
    ref_model = None
    for name, ctor in spline_models:
        t0 = time.perf_counter()
        m = ctor()
        m.fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        if ref_model is None:
            ref_model = m

        T = m._trainable_idx
        est = m.coef_mean[T].copy()
        se = np.sqrt(np.maximum(np.diag(m.coef_var), 0.0))
        rel_l2, rel_h2, fcov95 = _eval_spline_field(m, X_eval, truth_eval)
        results[name] = (est, se, rel_l2, rel_h2, fcov95, dt)

    # Weak-SINDy baselines using the exact same operator list and fixed normalization
    ws_common = dict(
        X=X_tr,
        y=y_tr,
        domain=domain,
        coef_keys=ref_model._coef_keys,
        trainable_idx=ref_model._trainable_idx,
        init_vals=ref_model._initial_coef_vals,
        force_fn=pde_kwargs.get('force', None),
    )
    est_ws, se_ws, dt_ws = fit_weak_sindy_2d(**ws_common, eiv_debias=False)
    results["5. Weak-SINDy (OLS)"] = (est_ws, se_ws, np.nan, np.nan, np.nan, dt_ws)

    est_wse, se_wse, dt_wse = fit_weak_sindy_2d(**ws_common, eiv_debias=True)
    results["6. Weak-SINDy (EIV)"] = (est_wse, se_wse, np.nan, np.nan, np.nan, dt_wse)

    T = ref_model._trainable_idx
    param_names = [ref_model.deriv_map[ref_model._coef_keys[i]] for i in T]
    theta_true = np.array([true_params[p] for p in param_names], dtype=float)
    return results, param_names, theta_true


# =============================================================================
# 4. Main Benchmark Orchestration & Summary Output
# =============================================================================
def run_comparison(benches, n_train, sigma_frac, deg, weak_form, bias_corrected, n_seeds, n_jobs, out_csv):
    all_rows = []

    for bench_name in benches:
        mod = importlib.import_module(bench_name)
        params = {k: v['default'] for k, v in mod.PDE_PARAMS.items()}
        domain, _, _ = mod.setup_config_func(params)

        x_all = tensor_prod(*[np.linspace(*d, 500) for d in domain])
        y_all = mod.true_sol_with_derivatives(x_all, **params)[(0, 0)]
        sigma_true = float(np.std(y_all) * sigma_frac)

        X_eval = tensor_prod(*[np.linspace(*d, 60) for d in domain])
        truth_eval = mod.true_sol_with_derivatives(X_eval, **params)

        out = Parallel(n_jobs=n_jobs)(
            delayed(_run_seed)(
                s, bench_name, n_train, sigma_frac, deg, weak_form, bias_corrected,
                x_all, y_all, sigma_true, X_eval, truth_eval
            )
            for s in range(n_seeds)
        )

        param_names = out[0][1]
        theta_true = out[0][2]
        method_names = list(out[0][0].keys())

        print("\n" + "=" * 124)
        print(f"BENCHMARK: {bench_name} | n={n_train}, sf={sigma_frac}, deg={deg}, weak={int(weak_form)}, b={int(bias_corrected)}, seeds={n_seeds}")
        print(f"Trainable Params: {dict(zip(param_names, np.round(theta_true, 4)))}")
        print("=" * 124)

        for mname in method_names:
            ests = np.array([o[0][mname][0] for o in out])
            ses = np.array([o[0][mname][1] for o in out])
            rel_l2 = float(np.nanmean([o[0][mname][2] for o in out]))
            rel_h2 = float(np.nanmean([o[0][mname][3] for o in out]))
            fcov95 = float(np.nanmean([o[0][mname][4] for o in out]))
            runtime = float(np.mean([o[0][mname][5] for o in out]))

            bias = ests.mean(axis=0) - theta_true
            rmse = np.sqrt(np.mean((ests - theta_true) ** 2, axis=0))
            emp_sd = ests.std(axis=0, ddof=1)
            rep_se = ses.mean(axis=0)
            se_sd = rep_se / np.maximum(emp_sd, 1e-12)
            z = (ests - theta_true) / np.maximum(ses, 1e-12)
            cov95 = np.mean(np.abs(z) <= 1.95996, axis=0) * 100.0

            for k, pname in enumerate(param_names):
                all_rows.append({
                    'Benchmark': bench_name,
                    'Method': mname,
                    'Param': pname,
                    'True': theta_true[k],
                    'Bias': bias[k],
                    'RMSE': rmse[k],
                    'EmpSD': emp_sd[k],
                    'RepSE': rep_se[k],
                    'SE_over_SD': se_sd[k],
                    'MeanZ': z[:, k].mean(),
                    'ParamCov95': cov95[k],
                    'Field_RelL2': rel_l2,
                    'Field_RelH2': rel_h2,
                    'Field_Cov95': fcov95,
                    'Time_s': runtime,
                })

            p_str = " | ".join(
                f"{p}: RMSE={rmse[k]:.4g}, SE/SD={se_sd[k]:.2f}, Z={z[:,k].mean():+.2f}, Cov95={cov95[k]:4.1f}%"
                for k, p in enumerate(param_names)
            )
            f_str = (
                f"L2={rel_l2:.3e}, H2={rel_h2:.3e}, FCov={fcov95:4.1f}%"
                if np.isfinite(rel_l2) else "Field: N/A (param-only)"
            )
            print(f"{mname:<24} | {p_str} | {f_str} | {runtime:.2f}s")

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved full results table to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benches", nargs="+", default=["AnisoHelmholtzDir", "PoissonDir", "HighPecletNeu"])
    parser.add_argument("-n", "--sample_size", type=int, default=3000)
    parser.add_argument("-sf", "--sigma_frac", type=float, default=0.1)
    parser.add_argument("-deg", "--degree", type=int, default=3)
    parser.add_argument("-w", "--weak_form", type=int, default=0)
    parser.add_argument("-b", "--bias_corrected", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--out", type=str, default="baseline_comparison.csv")
    args = parser.parse_args()

    run_comparison(
        benches=args.benches,
        n_train=args.sample_size,
        sigma_frac=args.sigma_frac,
        deg=args.degree,
        weak_form=bool(args.weak_form),
        bias_corrected=bool(args.bias_corrected),
        n_seeds=args.seeds,
        n_jobs=args.n_jobs,
        out_csv=args.out,
    )