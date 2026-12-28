"""Generic Nonlinear EWA B-Spline PDE Estimator.

Generalizes FunctionalEWABSplinePDE (ewa_op.py) and EWABSplinePDE (ewa.py) to arbitrary
d-dimensional nonlinear PDEs that are linear in unknown parameters theta:

    N(u; theta) := sum_{a=0}^{K-1} theta_a * F_a(u) = g(x),     x in Omega subset R^d

Each operator F_a(u) may be either:
  - A linear ewa_op.Operator (cached once before the outer loop), or
  - A NonlinearOperator composed of NonlinearSubOperator terms of the general weak form:
        coeff * int_Omega weight_fn(x) * (D^{deriv_u} v) * phi(D^{g_1} u, ..., D^{g_R} u) dx

Iterative Quasilinearization Inside Inherited EWABSplinePDE.fit():
  - Iteration 0 (warm_start=True): smooth thin-plate EWA fit -> denoised u^(0) and theta^(0).
  - Iterations k >= 1: linearize each NonlinearOperator around u^(k) via Gauss-Newton
    (exact Frechet Jacobian K_{a,I}^{GN} with generic RHS shift f_{nl,a} = K_a^{GN} beta^(k) - r_a(beta^(k)))
    or Picard (scaled homogeneous linearization with zero RHS shift), then delegate
    penalty/BC projection to PDEAssemblyMixin._build_penalty_and_force() and solve the
    GEVP + spectral SURE + Gibbs EWA step inside EWABSplinePDE.fit().
  - Dual nonlinear EIV debiasing in compute_theta_system_pde():
      (1) First-moment Hessian debiasing of phi(z_hat) using pointwise spline covariances,
      (2) Second-moment Gauss-Newton Gram noise bias subtraction with PSD damping.
  - Fixed-point sandwich inference in compute_asymptotic_variance():
      Adds exact forcing-shift Frechet derivatives to F_g_dict for nonlinear operators and
      delegates directly to PDEInferenceMixin.compute_asymptotic_variance().
"""

from dataclasses import dataclass
import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from sklearn.utils.validation import check_is_fitted

from ewa_op import FunctionalEWABSplinePDE, Operator, SubOperator
import plot
import run_example

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# 1. Declarative Nonlinear Weak-Form Operator Primitives
# -----------------------------------------------------------------------------
@dataclass
class NonlinearSubOperator:
    """
    A single weak-form nonlinear PDE term tested against D^{deriv_u} v:

        coeff * int_Omega weight_fn(x) * (D^{deriv_u} v(x)) * eval_fn(z_1, ..., z_R) dx

    where z_r(x) = D^{arg_derivs[r]} u(x).

    Example (conservative Burgers advection u*u_x = 0.5 * d_x(u^2) -> -0.5 <v_x, u^2>):
        NonlinearSubOperator(
            deriv_u=(1, 0),
            arg_derivs=((0, 0),),
            eval_fn=lambda u: u ** 2,
            jac_fns=(lambda u: 2.0 * u,),
            hess_fns={(0, 0): lambda u: np.full_like(u, 2.0)},
            picard_scale=0.5,
            poly_degree=2,
            coeff=-0.5,
            strong_fn=lambda d: d[(0, 0)] * d[(1, 0)],
        )
    """

    deriv_u: Tuple[int, ...]
    arg_derivs: Tuple[Tuple[int, ...], ...]
    eval_fn: Callable[..., np.ndarray]
    jac_fns: Tuple[Callable[..., np.ndarray], ...]
    hess_fns: Optional[Dict[Tuple[int, int], Callable[..., np.ndarray]]] = None
    picard_scale: Optional[float] = None
    picard_fn: Optional[Callable[['NonlinearEWABSplinePDE', np.ndarray], sp.csc_matrix]] = None
    poly_degree: int = 2
    weight_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    coeff: float = 1.0
    strong_fn: Optional[Callable[[Dict[Tuple[int, ...], np.ndarray]], np.ndarray]] = None

    def __post_init__(self):
        assert len(self.arg_derivs) == len(self.jac_fns), (
            "jac_fns must have one partial-derivative callable per entry in arg_derivs."
        )


@dataclass
class NonlinearOperator:
    """
    Nonlinear counterpart to ewa_op.Operator.
    Can combine any mix of NonlinearSubOperator and linear SubOperator terms under
    a single learnable (or locked) scalar coefficient theta_a.
    """

    name: str
    sub_operators: List[Union[NonlinearSubOperator, SubOperator]]
    initial_val: float = 1.0
    trainable: bool = True


OperatorLike = Union[Operator, NonlinearOperator]


# -----------------------------------------------------------------------------
# 2. Generic Nonlinear EWA B-Spline Estimator
# -----------------------------------------------------------------------------
class NonlinearEWABSplinePDE(FunctionalEWABSplinePDE):
    """
    Generic Iterative Weak-Form Nonlinear EWA B-Spline PDE Estimator.

    Subclasses FunctionalEWABSplinePDE (ewa_op.py) so that _parse_physics_configuration(),
    EWABSplinePDE.fit(), PDEAssemblyMixin._build_penalty_and_force(),
    BoundaryConditionMixin.add_boundary_conditions(), and
    PDEInferenceMixin.compute_asymptotic_variance() are all reused directly.

    Future nonlinear PDE examples can either:
      1. Pass a list of ewa_op.Operator and NonlinearOperator objects directly (zero
         subclassing required), or
      2. Subclass NonlinearEWABSplinePDE and override only problem-specific hooks
         (e.g. _build_warmstart_penalty or _eval_merit).
    """

    def __init__(
        self,
        *args,
        operators: Optional[List[OperatorLike]] = None,
        linearization: str = 'gauss_newton',
        n_picard_warmup: int = 2,
        warm_start: bool = True,
        debias_nonlinear: bool = True,
        free_boundaries: Optional[Sequence[str]] = None,
        test_bc_orders: Optional[Sequence[int]] = None,
        merit_backtracking: bool = True,
        jensen_tol_rel: float = 1e-3,
        **kwargs,
    ):
        assert linearization in ('gauss_newton', 'picard'), (
            f"Unsupported linearization='{linearization}'. Choose 'gauss_newton' or 'picard'."
        )
        kwargs.setdefault('weak_form', True)
        kwargs.setdefault('max_iter', 50)
        super().__init__(*args, operators=operators, **kwargs)
        self.linearization = linearization
        self.n_picard_warmup = n_picard_warmup
        self.warm_start = warm_start
        self.debias_nonlinear = debias_nonlinear
        self.free_boundaries = list(free_boundaries) if free_boundaries is not None else None
        self.test_bc_orders = tuple(test_bc_orders) if test_bc_orders is not None else None
        self.merit_backtracking = merit_backtracking
        self.jensen_tol_rel = jensen_tol_rel

    # ------------------------------------------------------------------
    # Hook 1: Partial-Face Boundary Filtering & Auto-Detected IBP Test Space
    # ------------------------------------------------------------------
    def add_boundary_conditions(self, bc_dict):
        """
        Omits any faces listed in self.free_boundaries (e.g. ['t_max'] for time-dependent
        IBVPs) before delegating to BoundaryConditionMixin.add_boundary_conditions().
        """
        if self.free_boundaries and len(bc_dict) > 0:
            free_parsed = {self._parse_boundary_key(b) for b in self.free_boundaries}
            bc_dict = {
                k: v for k, v in bc_dict.items()
                if self._parse_boundary_key(k[0]) not in free_parsed
            }
        return super().add_boundary_conditions(bc_dict)

    def locate_boundary_idx(self):
        """
        Constructs the exact weak test space V_{h,test} by auto-detecting along each axis d
        the highest test-function derivative order k_d = max(sub.deriv_u[d]) across all
        operators (unless test_bc_orders is explicitly provided).

        Dropping k_d boundary splines on each side of axis d ensures D^m v = 0 on that face
        for all m < k_d (exact zero boundary terms under integration by parts) while retaining
        all test functions along non-IBP axes (such as time t in parabolic/hyperbolic IBVPs),
        preventing spurious rank-deficient outflow nullspaces.
        """
        if self.test_bc_orders is not None:
            orders = [int(k) for k in self.test_bc_orders]
            assert len(orders) == self.dim
        else:
            orders = [0] * self.dim
            for op in (self.operators or ()):
                for sub in op.sub_operators:
                    for d in range(self.dim):
                        orders[d] = max(orders[d], int(sub.deriv_u[d]))

        is_test = np.zeros(self.n_splines, dtype=bool)
        slices = tuple(slice(k, -k) if k > 0 else slice(None) for k in orders)
        is_test[slices] = True
        self.idx_I = np.flatnonzero(is_test)
        self.idx_B = np.flatnonzero(~is_test)
        return self.idx_B, self.idx_I

    # ------------------------------------------------------------------
    # Hook 2: Cached Quadrature, Linear Blocks & Warm-Start Smoothness
    # ------------------------------------------------------------------
    @staticmethod
    def _is_nonlinear_operator(op: OperatorLike) -> bool:
        return isinstance(op, NonlinearOperator) or any(
            isinstance(sub, NonlinearSubOperator) for sub in op.sub_operators
        )

    def _sub_quad_weights(self, sub: Union[SubOperator, NonlinearSubOperator]) -> np.ndarray:
        w = self._quad_w * sub.coeff
        if sub.weight_fn is not None:
            w = w * np.asarray(sub.weight_fn(self._quad_pts), dtype=float).ravel()
        return w

    def _assemble_linear_sub_I(self, sub: SubOperator) -> sp.csc_matrix:
        B_u_I = self._basis_I_cache[sub.deriv_u]
        B_v = self._basis_cache[sub.deriv_v]
        W_diag = sp.diags(self._sub_quad_weights(sub), format='csr')
        return (B_u_I.T @ (W_diag @ B_v)).tocsc()

    def _eval_sub_weak_vector(
        self,
        sub: Union[SubOperator, NonlinearSubOperator],
        beta: np.ndarray,
        Vw: Optional[np.ndarray] = None,
        sigma: Optional[float] = None,
        bias_corrected: bool = False,
        zv_cache: Optional[Dict[Tuple[int, ...], np.ndarray]] = None,
    ) -> np.ndarray:
        """Evaluates <D^{deriv_u} v, ...> in interior test space for a linear or nonlinear sub-operator."""
        if isinstance(sub, SubOperator):
            K_sub = self._assemble_linear_sub_I(sub)
            return np.asarray(K_sub @ beta, dtype=float).ravel()

        z_vals = [np.asarray(self._basis_cache[g] @ beta, dtype=float).ravel() for g in sub.arg_derivs]
        phi_q = np.asarray(sub.eval_fn(*z_vals), dtype=float).ravel().copy()

        # Generic 2nd-order Taylor first-moment EIV debiasing:
        #   E[phi(z_hat)] ~= phi(z*) + 0.5 * sum_{r,s} d^2 phi / (dz_r dz_s) * Cov(e_r, e_s)
        if (
            bias_corrected
            and self.debias_nonlinear
            and sub.hess_fns is not None
            and Vw is not None
            and sigma is not None
        ):
            scale = (sigma ** 2) / self.n_train
            cache = zv_cache if zv_cache is not None else {}
            for (r, s), h_fn in sub.hess_fns.items():
                g_r, g_s = sub.arg_derivs[r], sub.arg_derivs[s]
                if g_r not in cache:
                    cache[g_r] = np.asarray(self._basis_cache[g_r] @ Vw, dtype=float)
                if g_s not in cache:
                    cache[g_s] = np.asarray(self._basis_cache[g_s] @ Vw, dtype=float)
                cov_rs = scale * np.sum(cache[g_r] * cache[g_s], axis=1)
                # Factor 0.5 for diagonal terms (or when both (r,s) and (s,r) are supplied);
                # factor 1.0 when only upper-triangle (r,s) is supplied for r != s.
                mult = 0.5 if (r == s or (s, r) in sub.hess_fns) else 1.0
                phi_q -= mult * np.asarray(h_fn(*z_vals), dtype=float).ravel() * cov_rs

        B_u_I = self._basis_I_cache[sub.deriv_u]
        return np.asarray(B_u_I.T @ (self._sub_quad_weights(sub) * phi_q), dtype=float).ravel()

    def _assemble_sub_jacobian_I(
        self,
        sub: Union[SubOperator, NonlinearSubOperator],
        beta: np.ndarray,
        scheme: str = 'gauss_newton',
    ) -> sp.csc_matrix:
        """Assembles the linearized weak matrix K_{sub,I} (exact Frechet Jacobian or Picard)."""
        if isinstance(sub, SubOperator):
            return self._assemble_linear_sub_I(sub)

        if scheme == 'picard' and sub.picard_fn is not None:
            return sub.picard_fn(self, beta).tocsc()

        z_vals = [np.asarray(self._basis_cache[g] @ beta, dtype=float).ravel() for g in sub.arg_derivs]
        w_base = self._sub_quad_weights(sub)
        B_u_I = self._basis_I_cache[sub.deriv_u]

        K_jac = sp.csr_matrix((len(self.idx_I), self.total_n_splines), dtype=float)
        for g_r, jac_fn in zip(sub.arg_derivs, sub.jac_fns):
            df_q = np.asarray(jac_fn(*z_vals), dtype=float).ravel()
            W_diag = sp.diags(w_base * df_q, format='csr')
            K_jac = K_jac + (B_u_I.T @ (W_diag @ self._basis_cache[g_r]))

        if scheme == 'picard':
            scale = (
                sub.picard_scale
                if sub.picard_scale is not None
                else (1.0 / max(int(sub.poly_degree), 1))
            )
            K_jac = K_jac * float(scale)

        return K_jac.tocsc()

    def _assemble_operator_jacobian_I(self, op_idx: int, beta: np.ndarray, scheme: str) -> sp.csc_matrix:
        """Assembles the full operator Jacobian K_{op_idx,I} (cached for purely linear operators)."""
        if op_idx not in self._nl_indices:
            return self._K_I_list[op_idx]
        K_op = sp.csc_matrix((len(self.idx_I), self.total_n_splines), dtype=float)
        for sub in self.operators[op_idx].sub_operators:
            K_op = K_op + self._assemble_sub_jacobian_I(sub, beta, scheme=scheme)
        return K_op.tocsc()

    def _eval_operator_weak_vector(
        self,
        op_idx: int,
        beta: np.ndarray,
        Vw: Optional[np.ndarray] = None,
        sigma: Optional[float] = None,
        bias_corrected: bool = False,
        zv_cache: Optional[Dict[Tuple[int, ...], np.ndarray]] = None,
    ) -> np.ndarray:
        """Evaluates exact weak residual vector r_{op_idx}(beta) in interior test space."""
        if op_idx not in self._nl_indices:
            return np.asarray(self._K_I_list[op_idx] @ beta, dtype=float).ravel()
        r_vec = np.zeros(len(self.idx_I), dtype=float)
        for sub in self.operators[op_idx].sub_operators:
            r_vec += self._eval_sub_weak_vector(
                sub, beta, Vw=Vw, sigma=sigma, bias_corrected=bias_corrected, zv_cache=zv_cache
            )
        return r_vec

    def _build_warmstart_penalty(self) -> np.ndarray:
        """
        Builds a d-dimensional thin-plate smoothness penalty (2nd-order Sobolev energy,
        or 1st-order Dirichlet energy if deg < 2) using PDEAssemblyMixin.compute_K_uv().
        Subclasses may override this hook for custom warm-start priors.
        """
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

    def precompute_forcing_components(self):
        """
        Precomputes and caches:
          - d-dimensional Gauss-Legendre quadrature nodes/weights (exact for nonlinear degree)
          - Sparse quadrature basis evaluations for all needed derivative orders
          - Interior test-space mass matrix M_I and its sparse LU factorization
          - All constant linear Operator matrices K_{a,I} and their omega blocks
          - External forcing vector f_g = <v, g>
          - Thin-plate warm-start smoothness penalty
        """
        if self.operators is None:
            return super().precompute_forcing_components()

        self._n_ops = len(self.operators)
        self._nl_indices = [
            i for i, op in enumerate(self.operators) if self._is_nonlinear_operator(op)
        ]
        self._lin_indices = [i for i in range(self._n_ops) if i not in self._nl_indices]

        # Select Gauss-Legendre order exact for (1 + max_poly_degree) * deg polynomials
        max_poly_deg = 1
        needed_derivs = {self._zero_deriv}
        for op in self.operators:
            for sub in op.sub_operators:
                needed_derivs.add(sub.deriv_u)
                if isinstance(sub, NonlinearSubOperator):
                    max_poly_deg = max(max_poly_deg, int(sub.poly_degree))
                    for g in sub.arg_derivs:
                        needed_derivs.add(g)
                else:
                    needed_derivs.add(sub.deriv_v)

        n_gl = max(4, ((max_poly_deg + 1) * self.deg + 2) // 2)
        xi, wi = np.polynomial.legendre.leggauss(n_gl)
        pts_1d, wts_1d = [], []
        for p in range(self.dim):
            spl = self.spline_objs[p]
            int_knots = spl.t[spl.k:-spl.k]
            x_L, x_R = int_knots[:-1], int_knots[1:]
            valid = x_R > x_L
            x_L, x_R = x_L[valid], x_R[valid]
            mid = 0.5 * (x_L + x_R)
            hw = 0.5 * (x_R - x_L)
            pts_1d.append((mid[:, None] + hw[:, None] * xi[None, :]).ravel())
            wts_1d.append((hw[:, None] * wi[None, :]).ravel())

        grids = np.meshgrid(*pts_1d, indexing='ij')
        self._quad_pts = np.column_stack([g.ravel() for g in grids])
        quad_w = wts_1d[0]
        for p in range(1, self.dim):
            quad_w = np.kron(quad_w, wts_1d[p])
        self._quad_w = quad_w

        self._basis_cache: Dict[Tuple[int, ...], sp.csr_matrix] = {}
        self._basis_I_cache: Dict[Tuple[int, ...], sp.csc_matrix] = {}
        for d_ord in needed_derivs:
            B_nd = sp.csr_matrix(self.spline_objs[0](pts_1d[0], nu=d_ord[0]))
            for p in range(1, self.dim):
                B_nd = sp.kron(B_nd, sp.csr_matrix(self.spline_objs[p](pts_1d[p], nu=d_ord[p])), format='csr')
            self._basis_cache[d_ord] = B_nd
            self._basis_I_cache[d_ord] = B_nd[:, self.idx_I].tocsc()

        # Interior mass matrix M_I and sparse LU factorization
        B0 = self._basis_cache[self._zero_deriv]
        M_full = B0.T @ (sp.diags(self._quad_w, format='csr') @ B0)
        self.gram = M_full
        self._M_I_solver = spla.factorized(M_full[self.idx_I, :][:, self.idx_I].tocsc())

        # External forcing vector f_g = <v, g>
        g_vals = np.asarray(self.force(self._quad_pts), dtype=float).ravel()
        B0_I = self._basis_I_cache[self._zero_deriv]
        self._f_g_I = np.asarray(B0_I.T @ (self._quad_w * g_vals), dtype=float).ravel()
        self._invM_fg = self._M_I_solver(self._f_g_I)
        self.force_norm = float(self._f_g_I @ self._invM_fg)

        # Assemble and cache all constant (purely linear) operators and their omega pairs
        self._K_I_list: List[Optional[sp.csc_matrix]] = [None] * self._n_ops
        self._invM_K_list: List[Optional[np.ndarray]] = [None] * self._n_ops
        self._omega_dict = {}
        self.F_g_dict = {}

        for u_idx in self._lin_indices:
            K_u = sp.csc_matrix((len(self.idx_I), self.total_n_splines), dtype=float)
            for sub in self.operators[u_idx].sub_operators:
                K_u = K_u + self._assemble_linear_sub_I(sub)
            K_u = K_u.tocsc()
            self._K_I_list[u_idx] = K_u
            self._invM_K_list[u_idx] = self._M_I_solver(K_u.toarray())

        for u_pos, u_idx in enumerate(self._lin_indices):
            for v_idx in self._lin_indices[u_pos:]:
                om = np.asarray(self._K_I_list[u_idx].T @ self._invM_K_list[v_idx], dtype=float)
                self._omega_dict[(u_idx, v_idx)] = om
                self._omega_dict[(v_idx, u_idx)] = om.T

        self._P_smooth = self._build_warmstart_penalty()

        # Outer-loop nonlinear state trackers for inherited EWABSplinePDE.fit()
        self._nl_iter = 0
        self._beta_prev = None
        self._f_nl_I_curr: Dict[int, np.ndarray] = {
            idx: np.zeros(len(self.idx_I), dtype=float) for idx in self._nl_indices
        }
        self._in_final_variance = False

    # ------------------------------------------------------------------
    # Hook 3: Refresh Nonlinear Operator Blocks & Delegate to ewa_assembly
    # ------------------------------------------------------------------
    def _refresh_nonlinear_operators(self, beta_curr: np.ndarray, coef_vals: np.ndarray, scheme: str):
        """
        Refreshes ONLY the nonlinear Operator matrices K_{a,I}, their omega_dict pairs,
        the generic Gauss-Newton forcing shifts f_{nl,a} = K_a^{GN} beta^(k) - r_a(beta^(k)),
        and the effective forcing vectors F_g_dict[a] = K_a^T M_I^{-1} f_eff.
        """
        # 1. Update K_{a,I} and M_I^{-1} K_{a,I} for all nonlinear operators
        for nl_idx in self._nl_indices:
            K_nl = self._assemble_operator_jacobian_I(nl_idx, beta_curr, scheme=scheme)
            self._K_I_list[nl_idx] = K_nl
            self._invM_K_list[nl_idx] = self._M_I_solver(K_nl.toarray())

        # 2. Update omega_dict entries touching any nonlinear operator
        for nl_idx in self._nl_indices:
            invM_Knl = self._invM_K_list[nl_idx]
            for u_idx in range(self._n_ops):
                om = np.asarray(self._K_I_list[u_idx].T @ invM_Knl, dtype=float)
                self._omega_dict[(u_idx, nl_idx)] = om
                self._omega_dict[(nl_idx, u_idx)] = om.T

        # 3. Compute exact generic Gauss-Newton RHS shift f_{nl,a} = K_a^{GN} beta^(k) - r_a(beta^(k))
        f_eff_I = self._f_g_I.copy()
        for nl_idx in self._nl_indices:
            if scheme == 'gauss_newton':
                r_nl = self._eval_operator_weak_vector(nl_idx, beta_curr, bias_corrected=False)
                K_nl_beta = np.asarray(self._K_I_list[nl_idx] @ beta_curr, dtype=float).ravel()
                f_nl = K_nl_beta - r_nl
            else:
                f_nl = np.zeros(len(self.idx_I), dtype=float)
            self._f_nl_I_curr[nl_idx] = f_nl
            f_eff_I = f_eff_I + coef_vals[nl_idx] * f_nl

        # 4. Project effective forcing into F_g_dict for PDEAssemblyMixin._build_penalty_and_force()
        invM_feff = self._M_I_solver(f_eff_I)
        for u_idx in range(self._n_ops):
            self.F_g_dict[u_idx] = np.asarray(self._K_I_list[u_idx].T @ invM_feff, dtype=float).ravel()

    def _build_penalty_and_force(self, coef_vals: np.ndarray):
        """
        Iteration 0 (warm_start=True): returns the IBVP-projected smooth thin-plate penalty
        so inherited EWABSplinePDE.fit() yields denoised u^(0) and initial theta^(0).
        Iterations >= 1: refreshes nonlinear operator blocks around self.beta_full_ and
        delegates directly to PDEAssemblyMixin._build_penalty_and_force().
        """
        if not self._nl_indices:
            return super()._build_penalty_and_force(coef_vals)

        if self._nl_iter == 0 and self.warm_start:
            self._nl_iter += 1
            P_sm = self._P_smooth
            if len(self.boundary_conditions) > 0:
                T_mat = self.T_matrix_.toarray() if sp.issparse(self.T_matrix_) else self.T_matrix_
                return T_mat.T @ P_sm @ T_mat, -T_mat.T @ (P_sm @ self.d_vec_)
            return P_sm, np.zeros(self.total_n_splines, dtype=float)

        scheme = (
            'picard'
            if (self.linearization == 'picard' or self._nl_iter <= self.n_picard_warmup)
            else 'gauss_newton'
        )
        beta_ref = getattr(self, 'beta_full_', np.zeros(self.total_n_splines, dtype=float))
        self._refresh_nonlinear_operators(beta_ref, coef_vals, scheme=scheme)
        self._nl_iter += 1
        return super()._build_penalty_and_force(coef_vals)

    # ------------------------------------------------------------------
    # Hook 4: Merit Backtracking + Generic Dual Nonlinear EIV Debiasing
    # ------------------------------------------------------------------
    def _eval_merit(self, beta: np.ndarray, theta: np.ndarray, lam_bar: float) -> float:
        """
        Aggregated nonlinear penalized objective at mean EWA weight lam_bar:
            (1 - lam_bar) * ||y - B beta||_2^2 + lam_bar * ||M_I^{-1/2} r_N(beta; theta)||_2^2
        """
        data_res = self.y_fit_ - np.asarray(self.B_data_ @ beta, dtype=float).ravel()
        rss = float(np.dot(data_res, data_res))

        r_tot = -self._f_g_I.copy()
        for idx in range(self._n_ops):
            r_tot += theta[idx] * self._eval_operator_weak_vector(idx, beta, bias_corrected=False)
        pde_pen = float(np.dot(r_tot, self._M_I_solver(r_tot)))
        return (1.0 - lam_bar) * rss + lam_bar * pde_pen

    def compute_theta_system_pde(self, omega_dict, beta, theta, bias_corrected=False, sigma=None):
        """
        Builds the EIV-debiased parameter Gram matrix and forcing projection for general
        nonlinear weak-form PDEs:
          1. Optional globalization backtracking safeguard on self.beta_full_.
          2. First-moment Hessian debiasing of nonlinear integrands phi(z_hat).
          3. Second-moment Gauss-Newton Gram EIV bias subtraction with PSD damping.
        """
        if not self._nl_indices:
            return super().compute_theta_system_pde(
                omega_dict, beta, theta, bias_corrected=bias_corrected, sigma=sigma
            )

        if self.merit_backtracking and not self._in_final_variance:
            if self._beta_prev is not None and self._nl_iter > 1:
                lam_bar = float((self.lam_grid_ * self.ewa_res_['weights']).sum())
                merit_old = self._eval_merit(self._beta_prev, theta, lam_bar)
                merit_full = self._eval_merit(beta, theta, lam_bar)
                jensen_tol = self.jensen_tol_rel * abs(merit_old)
                if merit_full > merit_old + jensen_tol:
                    best_beta, best_merit = beta, merit_full
                    for rho in (0.5, 0.25, 0.125, 0.0625):
                        beta_trial = (1.0 - rho) * self._beta_prev + rho * beta
                        merit_trial = self._eval_merit(beta_trial, theta, lam_bar)
                        if merit_trial < best_merit:
                            best_merit, best_beta = merit_trial, beta_trial
                        if merit_trial <= merit_old + jensen_tol:
                            break
                    beta = best_beta
                    self.beta_full_ = beta
            self._beta_prev = beta.copy()

        zv_cache: Dict[Tuple[int, ...], np.ndarray] = {}
        r_list = [
            self._eval_operator_weak_vector(
                idx, beta, Vw=self.Vw, sigma=sigma, bias_corrected=bias_corrected, zv_cache=zv_cache
            )
            for idx in range(self._n_ops)
        ]
        z_list = [self._M_I_solver(r) for r in r_list]

        G_raw = np.zeros((self._n_ops, self._n_ops), dtype=float)
        for a in range(self._n_ops):
            for b in range(a, self._n_ops):
                val = float(np.dot(r_list[a], z_list[b]))
                G_raw[a, b] = G_raw[b, a] = val

        proj_vec = np.array([float(np.dot(r_list[a], self._invM_fg)) for a in range(self._n_ops)])

        if bias_corrected and len(self._trainable_idx) > 0:
            K_gn_list = [
                self._assemble_operator_jacobian_I(idx, beta, scheme='gauss_newton')
                for idx in range(self._n_ops)
            ]
            W_list = [np.asarray(K_a @ self.Vw, dtype=float) for K_a in K_gn_list]
            invM_W_list = [self._M_I_solver(W_a) for W_a in W_list]

            G_bias = np.zeros((self._n_ops, self._n_ops), dtype=float)
            scale = (sigma ** 2) / self.n_train
            for a in range(self._n_ops):
                for b in range(a, self._n_ops):
                    val = scale * float(np.sum(W_list[a] * invM_W_list[b]))
                    G_bias[a, b] = G_bias[b, a] = val

            T = self._trainable_idx
            try:
                mu_max = float(np.max(eigh(G_bias[np.ix_(T, T)], G_raw[np.ix_(T, T)], eigvals_only=True)))
            except np.linalg.LinAlgError:
                mu_max = np.inf
            eps_floor = 0.05
            if mu_max <= 1.0 - eps_floor:
                eta = 1.0
            elif np.isfinite(mu_max) and mu_max > 0.0:
                eta = (1.0 - eps_floor) / mu_max
            else:
                eta = 0.0
            Gram = G_raw - eta * G_bias
        else:
            Gram = G_raw

        return Gram, proj_vec, None

    # ------------------------------------------------------------------
    # Hook 5: Generic Fixed-Point Sandwich Inference Reusing PDEInferenceMixin
    # ------------------------------------------------------------------
    def compute_asymptotic_variance(self, theta, fit_res, y_fit, force_proj, lam_vec, U, V, s):
        """
        Adds the exact Frechet derivatives of all Gauss-Newton forcing shifts
        (theta_a * f_{nl,a}) to F_g_dict[a] and delegates directly to
        PDEInferenceMixin.compute_asymptotic_variance() (ewa_inference.py).
        """
        if not self._nl_indices:
            return super().compute_asymptotic_variance(
                theta, fit_res, y_fit, force_proj, lam_vec, U, V, s
            )

        orig_Fg = {idx: self.F_g_dict[idx].copy() for idx in self._nl_indices}
        self._in_final_variance = True
        try:
            K_tot_I = sum(theta[i] * self._K_I_list[i] for i in range(self._n_ops))
            for idx in self._nl_indices:
                f_nl = self._f_nl_I_curr[idx]
                if np.any(f_nl != 0.0):
                    invM_fnl = self._M_I_solver(f_nl)
                    self.F_g_dict[idx] = orig_Fg[idx] + np.asarray(
                        K_tot_I.T @ invM_fnl, dtype=float
                    ).ravel()
            return super().compute_asymptotic_variance(
                theta, fit_res, y_fit, force_proj, lam_vec, U, V, s
            )
        finally:
            for idx, vec in orig_Fg.items():
                self.F_g_dict[idx] = vec
            self._in_final_variance = False

    # ------------------------------------------------------------------
    # Generic Strong-Form Pointwise Residual Diagnostic Plot
    # ------------------------------------------------------------------
    def _eval_strong_operator_on_grid(self, op: OperatorLike, x_grid: np.ndarray, deriv_cache: dict) -> np.ndarray:
        """Evaluates an Operator / NonlinearOperator pointwise on x_grid for plot_fit()."""
        out = np.zeros(x_grid.shape[0], dtype=float)
        for sub in op.sub_operators:
            if isinstance(sub, NonlinearSubOperator):
                if sub.strong_fn is not None:
                    val = np.asarray(sub.strong_fn(deriv_cache), dtype=float).ravel()
                else:
                    args = [deriv_cache[g] for g in sub.arg_derivs]
                    val = sub.coeff * np.asarray(sub.eval_fn(*args), dtype=float).ravel()
            else:
                # Weak-to-strong correspondence: coeff * (-1)^|deriv_u| * D^{deriv_u + deriv_v} u
                strong_ord = tuple(a + b for a, b in zip(sub.deriv_u, sub.deriv_v))
                if strong_ord not in deriv_cache:
                    deriv_cache[strong_ord] = self.predict_derivative(x_grid, strong_ord)
                sign = -1.0 if (sum(sub.deriv_u) % 2 == 1) else 1.0
                val = sub.coeff * sign * deriv_cache[strong_ord]
            if sub.weight_fn is not None:
                val = val * np.asarray(sub.weight_fn(x_grid), dtype=float).ravel()
            out += val
        return out

    def plot_fit(self, x_test=None, y_test=None, true_coef_vals=None):
        """Plots data residuals alongside pointwise nonlinear PDE residuals on the evaluation grid."""
        check_is_fitted(self, 'ewa_res_')
        x_grid = self.gridpoints_
        fit_preds_grid = self.predict(x_grid)

        x_scatter, y_scatter = (self.X_fit_, self.y_fit_) if x_test is None else (x_test, y_test)
        data_residuals = y_scatter - self.predict(x_scatter)['fhat'].values
        err_ci_upper = fit_preds_grid['ci_upper'] - fit_preds_grid['fhat']

        # Precompute common derivatives up to order 2 for strong_fn & linear strong terms
        deriv_cache = {self._zero_deriv: self.predict_derivative(x_grid, self._zero_deriv)}
        for d in range(self.dim):
            d1 = tuple(1 if i == d else 0 for i in range(self.dim))
            d2 = tuple(2 if i == d else 0 for i in range(self.dim))
            deriv_cache[d1] = self.predict_derivative(x_grid, d1)
            if self.deg >= 2:
                deriv_cache[d2] = self.predict_derivative(x_grid, d2)

        op_vals = [self._eval_strong_operator_on_grid(op, x_grid, deriv_cache) for op in self.operators]
        g_vals = self.force(x_grid).ravel()

        pde_loss_learnt = sum(self.coef_mean[i] * op_vals[i] for i in range(self._n_ops)) - g_vals
        pde_loss_true = None
        if true_coef_vals is not None:
            th = (
                [true_coef_vals[name] for name in self.coef_keys]
                if isinstance(true_coef_vals, dict)
                else list(true_coef_vals)
            )
            pde_loss_true = sum(th[i] * op_vals[i] for i in range(self._n_ops)) - g_vals

        n_subplots = 3 if pde_loss_true is not None else 2
        fig, axes = plt.subplots(1, n_subplots, figsize=(5.5 * n_subplots, 5), layout='constrained')

        if self.dim == 2:
            xlabel, ylabel = self.variables
            X_mesh = x_grid[:, 0].reshape(*self.grid_size_)
            Y_mesh = x_grid[:, 1].reshape(*self.grid_size_)

            vmax_res = max(float(np.max(np.abs(data_residuals))), 1e-8)
            cs = axes[0].contour(
                X_mesh, Y_mesh, err_ci_upper.values.reshape(*self.grid_size_),
                levels=5, colors='black', alpha=0.4, linestyles='dashed',
            )
            axes[0].clabel(cs, inline=True, fontsize=8, fmt='CI: ±%.2f')
            sc = axes[0].scatter(
                x_scatter[:, 0], x_scatter[:, 1], c=data_residuals,
                norm=plot.norm_color(vmin=-vmax_res, vmax=vmax_res),
                cmap=plot.CMAP, edgecolors='black', s=20,
            )
            fig.colorbar(sc, ax=axes[0], shrink=0.8, pad=0.04)
            axes[0].set(title=r"Data Residuals $(Y - \hat{Y})$", xlabel=xlabel, ylabel=ylabel)

            Z_learnt = pde_loss_learnt.reshape(*self.grid_size_)
            vmax_pde = max(float(np.max(np.abs(Z_learnt))), 1e-8)
            plot.contour_plot(X_mesh, Y_mesh, Z_learnt, ax=axes[1], vmin=-vmax_pde, vmax=vmax_pde, levels=30, cbar=False)
            fig.colorbar(plot.map_color(vmin=-vmax_pde, vmax=vmax_pde), ax=axes[1], shrink=0.8, pad=0.04)
            axes[1].set(title="Learnt Nonlinear PDE Residual", xlabel=xlabel, ylabel=ylabel)

            if pde_loss_true is not None:
                Z_true = pde_loss_true.reshape(*self.grid_size_)
                vmax_true = max(float(np.max(np.abs(Z_true))), 1e-8)
                plot.contour_plot(X_mesh, Y_mesh, Z_true, ax=axes[2], vmin=-vmax_true, vmax=vmax_true, levels=30, cbar=False)
                fig.colorbar(plot.map_color(vmin=-vmax_true, vmax=vmax_true), ax=axes[2], shrink=0.8, pad=0.04)
                axes[2].set(title="True Nonlinear PDE Residual", xlabel=xlabel, ylabel=ylabel)
        else:
            logger.warning(f"plot_fit visualization currently supports dim=2; got dim={self.dim}.")

        coef_fmt = {str(k): float(f"{v:.4g}") for k, v in zip(self.coef_keys, self.coef_mean)}
        fig.suptitle(
            f"Nonlinear EWA Fit Diagnostics | n={len(x_scatter)} | deg={self.deg} | {self.linearization}\n"
            f"Learnt Coefs: {coef_fmt}",
            fontsize=13, y=1.05,
        )
        plt.show()


# -----------------------------------------------------------------------------
# 3. Transparent Dispatch Hook for run_example.run_pde_experiment()
# -----------------------------------------------------------------------------
class _FunctionalEWADispatcher(FunctionalEWABSplinePDE):
    """
    Idempotent dispatcher registered on run_example.FunctionalEWABSplinePDE so both CLI
    runs and notebook helpers (e.g. LinearPDEDemo.execute_benchmark) automatically select:
      - a custom subclass when 'nonlinear_cls' is supplied in pde_kwargs,
      - NonlinearEWABSplinePDE whenever any operator is a NonlinearOperator (or
        nonlinear kwargs such as 'free_boundaries'/'linearization' are provided),
      - standard ewa_op.FunctionalEWABSplinePDE unchanged for all linear functional PDEs.
    """

    def __new__(cls, *args, **kwargs):
        custom_cls = kwargs.pop('nonlinear_cls', None)
        if custom_cls is not None:
            return custom_cls(*args, **kwargs)
        ops = kwargs.get('operators') or ()
        if any(isinstance(op, NonlinearOperator) for op in ops) or any(
            k in kwargs for k in ('linearization', 'free_boundaries', 'test_bc_orders')
        ):
            return NonlinearEWABSplinePDE(*args, **kwargs)
        return FunctionalEWABSplinePDE(*args, **kwargs)


run_example.FunctionalEWABSplinePDE = _FunctionalEWADispatcher
