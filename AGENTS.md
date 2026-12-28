# EWABsplinePDE — Repository Guide for Agents

## Overview
Exponentially Weighted Aggregation (EWA) B-Spline PDE discovery, field reconstruction, and uncertainty quantification across constant-coefficient linear PDEs, spatially varying functional PDEs, and nonlinear PDEs (Picard & Gauss–Newton quasilinearization).

## Core Modules
- `ewa.py` — `EWABSplinePDE`: core spectral GEVP + SURE-weighted EWA solver, BCD parameter loop, and prediction (`bc_mode='hard'` or `'soft'`).
- `ewa_assembly.py` — `PDEAssemblyMixin`: strong and weak-form B-spline operator assembly (`compute_K_uv`, `compute_Weak_K_u`, `precompute_forcing_components`).
- `ewa_bc.py` — `BoundaryConditionMixin`: shell-peeling affine boundary elimination (`T_matrix_`, `d_vec_`) and soft-BC penalty assembly.
- `ewa_inference.py` — `PDEInferenceMixin`: EIV bias-corrected parameter system, SURE/GEVP implicit derivatives, sandwich parameter variance (`coef_var`), and coupled field covariance (`cov_beta_sqrt`).
- `ewa_op.py` — `FunctionalEWABSplinePDE`, `Operator`, `SubOperator`: spatially weighted weak-form operators via Gauss–Legendre quadrature.
- `ewa_nl.py` — `NonlinearEWABSplinePDE`, `NonlinearOperator`, `NonlinearSubOperator`: generic iterative nonlinear PDE solver (Picard / Gauss–Newton, dual nonlinear EIV debiasing, merit backtracking, fixed-point sandwich UQ).
- `run_example.py` — Shared CLI/notebook runner (`run_pde_experiment`, `evaluate_metrics`, `align_pde_params`).
- `examples/` — 12 linear PDE benchmarks (`*Dir.py`, `*Neu.py`), 4 1D viscous Burgers nonlinear benchmarks (`Burgers*.py`), and `compare_baselines.py`.
- `notebook/` — `LinearPDEDemo.ipynb` (16 benchmarks incl. Burgers Picard/GN) and `CompareBaselines.ipynb` (50-seed baseline comparison).
- `paper/` & `slides/` — LaTeX manuscript (`EWABSplinePDE.pdf`) and slides (`ewabsplinepde_slides.pdf`).

## Environment Setup (Linux Cloud Sandbox / Local)
```bash
pip install -r requirements.txt
```

## Quick Verification Commands
```bash
# Run a single-seed linear PDE demo
python examples/AnisoHelmholtzDir.py -n 1000 -w 1 -b 1 -i 1 -s 0 -d 0

# Run a single-seed nonlinear Burgers demo
python examples/BurgersDir.py -n 1000 -w 1 -b 1 -i 1 -s 0 -d 0

# Run baseline comparison (small seed count for quick verification)
python examples/compare_baselines.py --benches CornerSingDir -n 1000 -i 2 -w 1 -b 1 --n_jobs 2
```
