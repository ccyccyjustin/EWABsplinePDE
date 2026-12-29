"""
Multi-Benchmark Summary Heatmap, Leaderboard & LaTeX Table Generator
for the 11 constant-coefficient PDE suites in `examples/`.

CLI usage:
  python summarize_baselines.py --save_dir ./output/Baselines -n 3000

Notebook usage:
  from summarize_baselines import summarize_multibench
  out = summarize_multibench(save_dir="./output/Baselines", n=3000)
  display(out["leaderboard"])
"""
import argparse
import importlib
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

import run_example
from ewa import EWABSplinePDE
import ewa_nl  # registers NonlinearEWABSplinePDE dispatcher on run_example.FunctionalEWABSplinePDE

logging.disable(logging.CRITICAL)

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))

# Canonical order of the 12 linear/functional PDEs (matching LinearPDEDemo.ipynb)
CONST_COEF_BENCHMARKS = [
    "AnisoHelmholtzDir",
    "NuclearDir",
    "WaveDir",
    "TransportDir",
    "CornerSingDir",
    "PoissonDir",
    "DegenEllipNeu",
    "ConstNeu",
    "HighHelmholtzNeu",
    "HighPecletNeu",
    "TelegraphNeu",
    "CollinHarmNeu",
]

NONLINEAR_BENCHMARKS = [
    "BurgersDir",
    "BurgersTravelDir",
    "BurgersDeltaDir",
    "BurgersNWaveDir",
    "KdVDir",
    "ReactionDiffusionDir",
]

SHORT_METHOD_LABELS = {
    "EWA (Ours)": "EWA (Ours)",
    "EWA-GN (Ours)": "EWA-GN (Ours)",
    "EWA-Picard": "EWA-Picard",
    "GenProf-REML": "GenProf-REML",
    "GenProf-GCV": "GenProf-GCV",
    "TwoStage-Spline": "TwoStage",
    "GenProf-Fix(0.05)": "GenProf-Fix(0.05)",
    "GenProf-Fix(0.95)": "GenProf-Fix(0.95)",
    "Weak-SINDy (OLS)": "W-SINDy (OLS)",
    "Weak-SINDy (EIV)": "W-SINDy (EIV)",
}


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and (
            shell.__class__.__name__ == "ZMQInteractiveShell" or hasattr(shell, "kernel")
        )
    except Exception:
        return False


def _load_res_file(save_dir: Path, bench: str, n: int) -> pd.DataFrame | None:
    pkl_path = save_dir / f"{bench}_n{n}_res.pkl"
    csv_path = save_dir / f"{bench}_n{n}_res.csv"
    if pkl_path.exists():
        try:
            return pd.read_pickle(pkl_path)
        except Exception:
            pass
    if csv_path.exists():
        return pd.read_csv(csv_path, index_col=[0, 1])
    return None


def _fmt_compact_err(val: float, is_rel: bool) -> str:
    if not np.isfinite(val):
        return "N/A"
    suffix = "%" if is_rel else "*"
    if val >= 100.0:
        return f"{val:.0f}{suffix}"
    if val >= 10.0:
        return f"{val:.1f}{suffix}"
    if val >= 0.1:
        return f"{val:.2f}{suffix}"
    if val >= 0.001:
        return f"{val:.3f}{suffix}"
    return f"{val:.1e}{suffix}"


def _fmt_time(sec: float) -> str:
    if not np.isfinite(sec):
        return "N/A"
    return f"{sec:.2f}s" if sec < 10.0 else f"{sec:.1f}s"


def _sanitize_finite(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


# =============================================================================
# 1. Load & Aggregate All Benchmarks Into Tidy Summary DataFrames
# =============================================================================
def load_multibench_results(
    save_dir: str | Path = "./output/Baselines",
    n: int = 3000,
    benches: list[str] | None = None,
    metric_suffix: str = "test",
):
    """Loads all completed `{bench}_n{n}_res.{pkl,csv}` files and computes tidy parameter & field summaries."""
    save_dir = Path(save_dir)
    if benches is None:
        all_candidates = CONST_COEF_BENCHMARKS + NONLINEAR_BENCHMARKS
        benches = [b for b in all_candidates if _load_res_file(save_dir, b, n) is not None]
    if not benches:
        raise FileNotFoundError(f"No '*_n{n}_res.pkl' or '.csv' files found in {save_dir}")

    param_rows = []
    field_rows = []
    method_order = []

    for bench in benches:
        res = _load_res_file(save_dir, bench, n)
        if res is None or res.empty:
            continue

        mod = importlib.import_module(bench)
        params = {k: v["default"] for k, v in mod.PDE_PARAMS.items()}
        _, pde_kwargs, true_params = mod.setup_config_func(params)

        methods = list(dict.fromkeys(res.index.get_level_values(0).tolist()))
        for m in methods:
            if m not in method_order:
                method_order.append(m)

        model_cls = (
            run_example.FunctionalEWABSplinePDE
            if "operators" in pde_kwargs
            else EWABSplinePDE
        )
        ref_pdf = run_example.align_pde_params(
            true_params,
            res=res.xs(methods[0], level=0),
            pde_kwargs=pde_kwargs,
            variables=mod.VARIABLES,
            dim=mod.DIM,
            model_class=model_cls,
        )
        trainable_rows = ref_pdf[ref_pdf["Role"].astype(str).str.lower() == "trainable"]

        # Detect zero-signal nullity benchmark (ConstNeu)
        l2_col = f"rel_l2_{metric_suffix}"
        is_nullity = (bench == "ConstNeu") or (
            l2_col in res.columns and res[l2_col].dropna().empty
        )

        # --- Field & Runtime Summary ---
        for m in methods:
            df_m = _sanitize_finite(res.xs(m, level=0).astype(float))

            def _agg(key, fn):
                col = f"{key}_{metric_suffix}" if f"{key}_{metric_suffix}" in df_m.columns else key
                if col in df_m.columns:
                    vals = df_m[col].dropna().values
                    return float(fn(vals)) if len(vals) > 0 else np.nan
                return np.nan

            rel_l2 = _agg("rel_l2", np.median) * 100.0
            rel_h1 = _agg("rel_h1", np.median) * 100.0
            rel_h2 = _agg("rel_h2", np.median) * 100.0
            rmse_f = _agg("rmse", np.median)

            field_rows.append({
                "Benchmark": bench,
                "Method": m,
                "Is_Nullity": is_nullity,
                "RelL2_pct": rel_l2,
                "RelH1_pct": rel_h1,
                "RelH2_pct": rel_h2,
                "Field_RMSE": rmse_f,
                "Field_Err_Display": rmse_f if is_nullity else rel_l2,
                "Field_Err_IsRel": not is_nullity,
                "CRPS": _agg("crps", np.median),
                "MPIW95": _agg("mpiw95", np.median),
                "Winkler95": _agg("winkler95", np.median),
                "Field_Cov90": _agg("cov90", np.mean) * 100.0,
                "Field_Cov95": _agg("cov95", np.mean) * 100.0,
                "Field_Cov99": _agg("cov99", np.mean) * 100.0,
                "Time_s": _agg("time_s", np.median),
                "n_iter": len(df_m),
            })

        # --- Parameter Recovery & Inference Summary ---
        for t_pos, (_, prow) in enumerate(trainable_rows.iterrows()):
            param_idx = int(str(prow["Index"]).split("_")[-1])
            op_label = str(prow["Operator"]).strip()
            true_v = float(prow["True_Value"]) if pd.notna(prow["True_Value"]) else np.nan
            is_rel = (not np.isnan(true_v)) and (abs(true_v) > 1e-6)
            scale = abs(true_v) if is_rel else 1.0

            row_label = f"{bench} : {op_label}"
            if is_nullity:
                row_label += " [Null]"
            elif not is_rel:
                row_label += r" ($\theta^*=0$)"

            for m in methods:
                df_m = _sanitize_finite(res.xs(m, level=0).astype(float))
                est_col = f"coef_mean_{param_idx}"
                var_col = (
                    f"coef_var_{t_pos}_{t_pos}"
                    if f"coef_var_{t_pos}_{t_pos}" in df_m.columns
                    else f"coef_var_{param_idx}_{param_idx}"
                )
                valid_df = df_m[[est_col, var_col]].dropna()
                ests = valid_df[est_col].values
                ses = np.sqrt(np.maximum(valid_df[var_col].values, 1e-16))
                m_len = len(ests)

                if m_len == 0:
                    err_disp = rmse = bias = bias_pct = sd_emp = rep_se = se_sd = cov95 = width95 = winkler95 = np.nan
                else:
                    err = ests - true_v if not np.isnan(true_v) else ests
                    mse = float(np.mean(err ** 2))
                    rmse = float(np.sqrt(mse))
                    bias = float(np.mean(err))
                    bias_pct = 100.0 * (bias ** 2) / max(mse, 1e-30)
                    sd_emp = float(np.std(ests, ddof=1)) if m_len > 1 else 0.0
                    rep_se = float(np.mean(ses))
                    se_sd = rep_se / max(sd_emp, 1e-12)
                    cov95 = float(np.mean(np.abs(err) <= 1.95996 * ses)) * 100.0
                    width95 = float(np.mean(2.0 * 1.95996 * ses))
                    err_disp = (rmse / scale) * 100.0 if is_rel else rmse

                    lo, hi = ests - 1.95996 * ses, ests + 1.95996 * ses
                    winkler95 = float(np.mean(
                        (hi - lo)
                        + 40.0 * np.maximum(lo - true_v, 0.0)
                        + 40.0 * np.maximum(true_v - hi, 0.0)
                    )) if not np.isnan(true_v) else np.nan

                param_rows.append({
                    "Benchmark": bench,
                    "Param": op_label,
                    "RowLabel": row_label,
                    "ParamIdx": param_idx,
                    "True_Value": true_v,
                    "Is_Rel": is_rel,
                    "Is_Nullity": is_nullity,
                    "Method": m,
                    "Bias": bias,
                    "RMSE": rmse,
                    "Err_Display": err_disp,
                    "Bias_pct_MSE": bias_pct,
                    "EmpSD": sd_emp,
                    "RepSE": rep_se,
                    "SE_over_SD": se_sd,
                    "Cov95": cov95,
                    "Width95_Display": (width95 / scale) * 100.0 if (is_rel and np.isfinite(width95)) else width95,
                    "Winkler95_Display": (winkler95 / scale) * 100.0 if (is_rel and np.isfinite(winkler95)) else winkler95,
                    "n_iter": m_len,
                })

    return pd.DataFrame(param_rows), pd.DataFrame(field_rows), method_order


# =============================================================================
# 2. Cross-Benchmark Method Leaderboard Table
# =============================================================================
def build_method_leaderboard(
    param_df: pd.DataFrame,
    field_df: pd.DataFrame,
    method_order: list[str],
    exclude_nullity: bool = True,
) -> pd.DataFrame:
    """Aggregates win counts, median error ratios, UQ calibration, field accuracy, and runtime per method."""
    p_eval = param_df[~param_df["Is_Nullity"]].copy() if exclude_nullity else param_df.copy()
    f_eval = field_df[~field_df["Is_Nullity"]].copy() if exclude_nullity else field_df.copy()

    p_piv = _sanitize_finite(p_eval.pivot(index="RowLabel", columns="Method", values="Err_Display"))
    p_min = p_piv.min(axis=1).replace(0.0, np.nan)
    p_ratio = p_piv.div(p_min, axis=0)
    p_winners = p_piv.dropna(how="all").idxmin(axis=1)

    f_piv = _sanitize_finite(f_eval.pivot(index="Benchmark", columns="Method", values="RelL2_pct"))
    f_valid = f_piv.dropna(how="all")
    f_winners = f_valid.idxmin(axis=1) if not f_valid.empty else pd.Series(dtype=object)

    rows = []
    n_p, n_f = len(p_piv.dropna(how="all")), len(f_valid)
    for m in method_order:
        pm = p_eval[p_eval["Method"] == m]
        fm = f_eval[f_eval["Method"] == m]
        fm_all = field_df[field_df["Method"] == m]

        p_wins = int((p_winners == m).sum()) if not p_winners.empty else 0
        f_wins = int((f_winners == m).sum()) if not f_winners.empty else 0
        has_field = fm["RelL2_pct"].notna().any()

        rows.append({
            "Method": m,
            "Param_Wins": f"{p_wins}/{n_p}",
            "Med_RMSE_Ratio": float(p_ratio[m].median()) if m in p_ratio.columns else np.nan,
            "Mean_Param_Cov95": float(pm["Cov95"].mean()) if not pm.empty else np.nan,
            "Med_Abs_SESD_Err": float((pm["SE_over_SD"] - 1.0).abs().median()) if not pm.empty else np.nan,
            "Field_L2_Wins": f"{f_wins}/{n_f}" if has_field else "N/A",
            "Med_RelL2_pct": float(fm["RelL2_pct"].median()) if has_field else np.nan,
            "Med_RelH2_pct": float(fm["RelH2_pct"].median()) if has_field else np.nan,
            "Mean_Field_Cov95": float(fm["Field_Cov95"].mean()) if has_field else np.nan,
            "Med_Time_s": float(fm_all["Time_s"].median()) if not fm_all.empty else np.nan,
        })

    return pd.DataFrame(rows).set_index("Method")


# =============================================================================
# 3. 5-Panel Multi-Benchmark Summary Heatmap Figure
# =============================================================================
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from scipy.stats import rankdata

# Curated academic palette: deep botanical green (best) -> pale neutral -> muted crimson (worst)
RANK_PALETTE = [
    "#1b7837",  # 1st (Best)
    "#74c476",  # 2nd
    "#d9f0d3",  # 3rd
    "#fde8c8",  # 4th
    "#f4a582",  # 5th
    "#c53030",  # 6th (Worst)
]
CMAP_RANK = LinearSegmentedColormap.from_list("academic_rank_g2r", RANK_PALETTE, N=256)
CMAP_RANK.set_bad(color="#f1f5f9")


def _relative_luminance(rgba) -> float:
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * _lin(rgba[0]) + 0.7152 * _lin(rgba[1]) + 0.0722 * _lin(rgba[2])


def _text_color_for_rank(u: float) -> str:
    if not np.isfinite(u):
        return "#94a3b8"
    return "#ffffff" if _relative_luminance(CMAP_RANK(u)) < 0.36 else "#1e293b"


def _row_rank_matrix(
    score_mat: np.ndarray,
    tie_breaker: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Maps each row of lower-is-better scores to normalized ordinal ranks u in [0, 1]
    (0.0 = best/greenest, 1.0 = worst/reddest), completely independent of raw value scale.
    Returns (u_mat, is_best_mask).
    """
    n_r, n_c = score_mat.shape
    u_mat = np.full((n_r, n_c), np.nan, dtype=float)
    is_best = np.zeros((n_r, n_c), dtype=bool)

    for r in range(n_r):
        row = score_mat[r]
        valid = np.isfinite(row)
        k = int(valid.sum())
        if k == 0:
            continue
        if k == 1:
            u_mat[r, valid] = 0.0
            is_best[r, valid] = True
            continue

        vals = row[valid].astype(float)
        if tie_breaker is not None:
            tb = np.where(np.isfinite(tie_breaker[r, valid]), tie_breaker[r, valid], np.inf)
            order = np.lexsort((tb, vals))
            ranks = np.empty(k, dtype=float)
            i = 0
            while i < k:
                j = i + 1
                while (
                    j < k
                    and np.isclose(vals[order[j]], vals[order[i]], rtol=1e-12, atol=1e-12)
                    and np.isclose(tb[order[j]], tb[order[i]], rtol=1e-12, atol=1e-12)
                ):
                    j += 1
                ranks[order[i:j]] = 0.5 * (i + 1 + j)
                i = j
        else:
            ranks = rankdata(vals, method="average")

        min_r = ranks.min()
        u_vals = (ranks - 1.0) / max(k - 1.0, 1.0)
        # Ensure tied winners still receive the greenest rank (0.0)
        u_vals = np.where(np.isclose(ranks, min_r), 0.0, u_vals)
        u_mat[r, valid] = u_vals
        is_best[r, valid] = np.isclose(ranks, min_r)

    return u_mat, is_best


def plot_multibench_heatmaps(
    param_df: pd.DataFrame,
    field_df: pd.DataFrame,
    method_order: list[str],
    title: str = "Multi-Benchmark PDE Comparison Summary (11 Constant-Coefficient PDEs)",
    save_path: str | Path | None = None,
    show: bool | None = None,
    show_rank_legend: bool = True,
    highlight_method: str | None = "EWA (Ours)",
):
    """
    Publication-grade 5-row vertical heatmap summary (one panel per row, no colorbars):
      Row 1 (A): Parameter Estimation Accuracy — Rel. RMSE % (* = raw RMSE for theta*=0)
      Row 2 (B): Parameter UQ Calibration — 95% Coverage % (SE/SD Ratio)
      Row 3 (C): Field Reconstruction Accuracy — Rel. L2 / Rel. H2 % (* = raw RMSE for ConstNeu)
      Row 4 (D): Field Pointwise 95% CI Coverage (%)
      Row 5 (E): Median Wall-Clock Runtime per Fit (s)

    Coloring is strictly row-wise ordinal rank (1st/Best = greenest -> Worst = reddest).
    """
    row_order_p = list(dict.fromkeys(param_df["RowLabel"].tolist()))
    row_order_f = list(dict.fromkeys(field_df["Benchmark"].tolist()))
    col_labels = [SHORT_METHOD_LABELS.get(m, m) for m in method_order]

    p_meta = param_df.drop_duplicates("RowLabel").set_index("RowLabel").reindex(row_order_p)
    p_benches = p_meta["Benchmark"].tolist()
    bench_dividers = [i - 0.5 for i in range(1, len(p_benches)) if p_benches[i] != p_benches[i - 1]]

    p_ylabels = []
    for rl in row_order_p:
        b = p_meta.loc[rl, "Benchmark"]
        op = p_meta.loc[rl, "Param"]
        is_null = bool(p_meta.loc[rl, "Is_Nullity"])
        is_rel = bool(p_meta.loc[rl, "Is_Rel"])
        tag = " [Null]" if is_null else ("" if is_rel else r" ($\theta^*=0$)")
        p_ylabels.append(f"{b} · {op}{tag}")

    p_err = _sanitize_finite(param_df.pivot(index="RowLabel", columns="Method", values="Err_Display")).reindex(index=row_order_p, columns=method_order)
    p_cov = _sanitize_finite(param_df.pivot(index="RowLabel", columns="Method", values="Cov95")).reindex(index=row_order_p, columns=method_order)
    p_sesd = _sanitize_finite(param_df.pivot(index="RowLabel", columns="Method", values="SE_over_SD")).reindex(index=row_order_p, columns=method_order)

    f_meta = field_df.drop_duplicates("Benchmark").set_index("Benchmark").reindex(row_order_f)
    f_err = _sanitize_finite(field_df.pivot(index="Benchmark", columns="Method", values="Field_Err_Display")).reindex(index=row_order_f, columns=method_order)
    f_h2 = _sanitize_finite(field_df.pivot(index="Benchmark", columns="Method", values="RelH2_pct")).reindex(index=row_order_f, columns=method_order)
    f_cov = _sanitize_finite(field_df.pivot(index="Benchmark", columns="Method", values="Field_Cov95")).reindex(index=row_order_f, columns=method_order)
    f_time = _sanitize_finite(field_df.pivot(index="Benchmark", columns="Method", values="Time_s")).reindex(index=row_order_f, columns=method_order)

    n_p, n_f, n_c = len(row_order_p), len(row_order_f), len(method_order)

    # Exact inch-calibrated vertical geometry (scales cleanly for any number of benchmarks)
    row_h_p, row_h_f = 0.35, 0.38
    h_panels = [n_p * row_h_p, n_p * row_h_p, n_f * row_h_f, n_f * row_h_f, n_f * row_h_f]
    gap_in = 1.05
    top_in = 1.65 if show_rank_legend else 1.25
    bot_in = 0.85
    total_h = sum(h_panels) + 4.0 * gap_in + top_in + bot_in
    hspace = gap_in / (sum(h_panels) / 5.0)

    hi_idx = method_order.index(highlight_method) if (highlight_method in method_order) else None

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 0.9,
    }):
        fig = plt.figure(figsize=(13.6, total_h), dpi=300, facecolor="white")
        gs = GridSpec(5, 1, figure=fig, height_ratios=h_panels, hspace=hspace)
        axes = [fig.add_subplot(gs[i, 0]) for i in range(5)]

        def _render_panel(ax, u_mat, is_best, text_mat, y_labels, panel_title, dividers=None):
            n_r = len(y_labels)
            ax.imshow(u_mat, cmap=CMAP_RANK, vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")

            # Crisp white cell separators
            ax.set_xticks(np.arange(-0.5, n_c, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, n_r, 1), minor=True)
            ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6, zorder=2)
            ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)

            # Publication-table style column headers on TOP of every panel
            ax.xaxis.tick_top()
            ax.set_xticks(np.arange(n_c))
            ax.set_xticklabels(col_labels, fontsize=9.2, fontweight="bold", color="#0f172a")
            ax.tick_params(axis="x", length=0, pad=6)
            if hi_idx is not None:
                ax.get_xticklabels()[hi_idx].set_color("#14532d")

            ax.set_yticks(np.arange(n_r))
            ax.set_yticklabels(y_labels, fontsize=8.9, color="#1e293b")
            ax.tick_params(axis="y", length=0, pad=7)

            # Horizontal group dividers between multi-parameter PDEs
            if dividers:
                for y_div in dividers:
                    ax.axhline(y_div, color="#334155", linewidth=1.35, zorder=4)

            # Clean accent frame around proposed method column
            if hi_idx is not None:
                ax.add_patch(Rectangle(
                    (hi_idx - 0.495, -0.495), 0.99, n_r - 0.01,
                    fill=False, edgecolor="#0f172a", linewidth=1.6, zorder=5,
                ))

            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#94a3b8")
                spine.set_linewidth(0.9)

            for r in range(n_r):
                for c in range(n_c):
                    u = u_mat[r, c]
                    t_col = _text_color_for_rank(u)
                    ax.text(
                        c, r, text_mat[r][c],
                        ha="center", va="center",
                        fontsize=8.7,
                        fontweight="bold" if is_best[r, c] else "normal",
                        color=t_col, zorder=6,
                    )

            ax.set_title(panel_title, loc="left", fontsize=11.0, fontweight="bold", color="#0f172a", pad=24)

        # --- Row 1 (Panel A): Parameter Error ---
        u_a, best_a = _row_rank_matrix(p_err.values)
        txt_a = [
            [
                ("★ " if best_a[r, c] else "")
                + (_fmt_compact_err(p_err.iloc[r, c], bool(p_meta["Is_Rel"].iloc[r])) if np.isfinite(p_err.iloc[r, c]) else "—")
                for c in range(n_c)
            ]
            for r in range(n_p)
        ]
        _render_panel(
            axes[0], u_a, best_a, txt_a, p_ylabels,
            r"A. Parameter Estimation Accuracy — Relative RMSE %  ($\ast$ = Raw RMSE for $\theta^*=0$)",
            dividers=bench_dividers,
        )

        # --- Row 2 (Panel B): Parameter UQ Calibration ---
        u_b, best_b = _row_rank_matrix(np.abs(p_cov.values - 95.0), tie_breaker=np.abs(p_sesd.values - 1.0))
        txt_b = [
            [
                (f"{p_cov.iloc[r, c]:.0f}%  ({p_sesd.iloc[r, c]:.2f})" if np.isfinite(p_sesd.iloc[r, c]) else f"{p_cov.iloc[r, c]:.0f}%  (—)")
                if np.isfinite(p_cov.iloc[r, c]) else "—"
                for c in range(n_c)
            ]
            for r in range(n_p)
        ]
        _render_panel(
            axes[1], u_b, best_b, txt_b, p_ylabels,
            r"B. Parameter Uncertainty Calibration — Empirical 95% Coverage %  ($\overline{\mathrm{SE}}/\mathrm{SD}_{\mathrm{emp}}$)",
            dividers=bench_dividers,
        )

        # --- Row 3 (Panel C): Field Reconstruction Error (Rel L2 / Rel H2 on one crisp line) ---
        u_c, best_c = _row_rank_matrix(f_err.values)
        txt_c = []
        for r in range(n_f):
            is_rel_r = bool(f_meta["Field_Err_IsRel"].iloc[r])
            row_t = []
            for c in range(n_c):
                v, h2v = f_err.iloc[r, c], f_h2.iloc[r, c]
                if np.isfinite(v):
                    star = "★ " if best_c[r, c] else ""
                    l2_s = _fmt_compact_err(v, is_rel_r)
                    row_t.append(
                        f"{star}{l2_s}  /  {_fmt_compact_err(h2v, True)}"
                        if (is_rel_r and np.isfinite(h2v)) else f"{star}{l2_s}"
                    )
                else:
                    row_t.append("—")
            txt_c.append(row_t)
        _render_panel(
            axes[2], u_c, best_c, txt_c, row_order_f,
            r"C. Field Reconstruction Accuracy — Relative $L^2$  /  Relative $H^2$ Error %  ($\ast$ = Raw RMSE)",
        )

        # --- Row 4 (Panel D): Field Pointwise 95% Coverage ---
        u_d, best_d = _row_rank_matrix(np.abs(f_cov.values - 95.0))
        txt_d = [
            [
                (("★ " if best_d[r, c] else "") + f"{f_cov.iloc[r, c]:.1f}%")
                if np.isfinite(f_cov.iloc[r, c]) else "—"
                for c in range(n_c)
            ]
            for r in range(n_f)
        ]
        _render_panel(
            axes[3], u_d, best_d, txt_d, row_order_f,
            "D. Field Pointwise 95% Confidence Interval Coverage (%)",
        )

        # --- Row 5 (Panel E): Computational Efficiency ---
        u_e, best_e = _row_rank_matrix(f_time.values)
        txt_e = [
            [
                (("★ " if best_e[r, c] else "") + _fmt_time(f_time.iloc[r, c]))
                if np.isfinite(f_time.iloc[r, c]) else "—"
                for c in range(n_c)
            ]
            for r in range(n_f)
        ]
        _render_panel(
            axes[4], u_e, best_e, txt_e, row_order_f,
            "E. Computational Efficiency — Median Wall-Clock Runtime per Fit (s)",
        )

        # --- Title, Discrete Rank Legend (No Colorbar), and Footnote ---
        fig.suptitle(title, fontsize=14.5, fontweight="bold", color="#0f172a", y=1.0 - 0.30 / total_h)

        if show_rank_legend:
            rank_labels = ["1st (Best)", "2nd", "3rd", "4th", "5th", "6th (Worst)"]
            legend_handles = [
                Patch(facecolor=RANK_PALETTE[i], edgecolor="#cbd5e1", linewidth=0.8, label=rank_labels[i])
                for i in range(len(RANK_PALETTE))
            ] + [Patch(facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.8, label="—  N/A (Param-Only)")]
            fig.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.59, 1.0 - 0.68 / total_h),
                ncol=len(legend_handles),
                frameon=False,
                fontsize=8.6,
                handlelength=1.35,
                handleheight=0.95,
                columnspacing=1.15,
            )

        fig.text(
            0.59,
            0.22 / total_h,
            "Cells are colored strictly by within-row ordinal rank (greenest = best, reddest = worst), independent of raw magnitudes. "
            "Panel B ranks by |Cov95 − 95%| with ties broken by |SE/SD − 1|.\n"
            "★ marks the row winner; bold outline highlights the proposed EWA (Ours) estimator; "
            "— denotes parameter-only baselines that do not reconstruct continuous fields.",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#475569",
            style="italic",
        )

        fig.subplots_adjust(left=0.23, right=0.985, top=1.0 - top_in / total_h, bottom=bot_in / total_h)

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")

        should_show = _in_notebook() if show is None else show
        if should_show:
            plt.show()
        else:
            plt.close(fig)

    return fig


# =============================================================================
# 4. Booktabs LaTeX Table Exporter (Paper-Ready)
# =============================================================================
def export_multibench_latex(
    param_df: pd.DataFrame,
    field_df: pd.DataFrame,
    leaderboard_df: pd.DataFrame,
    method_order: list[str],
    out_path: str | Path | None = None,
) -> str:
    """Exports Parameter Recovery, Field Reconstruction, and Aggregate Leaderboard booktabs LaTeX tables."""
    def _esc(s: str) -> str:
        return str(s).replace("_", r"\_").replace("%", r"\%")

    short_hdrs = [m.replace("GenProf-", "GP-").replace("Weak-SINDy", "WS") for m in method_order]

    # --- Table 1: Parameter Recovery ---
    lines = [
        r"% === Table 1: Multi-Benchmark Parameter Recovery (Rel. RMSE % (Cov95%)) ===",
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\caption{Parameter estimation accuracy (Relative RMSE \%; $^*$raw RMSE when $\theta^*=0$) and 95\% CI coverage across 11 constant-coefficient PDE benchmarks. Lowest RMSE per row in \textbf{bold}.}",
        rf"\begin{{tabular}}{{ll{'c' * len(method_order)}}}",
        r"\toprule",
        "Benchmark & Param & " + " & ".join(_esc(h) for h in short_hdrs) + r" \\",
        r"\midrule",
    ]

    row_order_p = list(dict.fromkeys(param_df["RowLabel"].tolist()))
    p_err = _sanitize_finite(param_df.pivot(index="RowLabel", columns="Method", values="Err_Display")).reindex(index=row_order_p, columns=method_order)
    p_cov = _sanitize_finite(param_df.pivot(index="RowLabel", columns="Method", values="Cov95")).reindex(index=row_order_p, columns=method_order)
    p_meta = param_df.drop_duplicates("RowLabel").set_index("RowLabel").reindex(row_order_p)

    prev_b = None
    for rl in row_order_p:
        b, op, is_rel = p_meta.loc[rl, "Benchmark"], p_meta.loc[rl, "Param"], bool(p_meta.loc[rl, "Is_Rel"])
        b_disp = _esc(b) if b != prev_b else ""
        prev_b = b
        vals = p_err.loc[rl].values
        best_c = int(np.nanargmin(vals)) if np.any(np.isfinite(vals)) else -1

        cells = []
        for c, m in enumerate(method_order):
            ev, cv = p_err.loc[rl, m], p_cov.loc[rl, m]
            if np.isfinite(ev):
                e_str = _fmt_compact_err(ev, is_rel).replace("%", r"\%").replace("*", r"$^*$")
                c_str = f"{cv:.0f}\\%" if np.isfinite(cv) else "--"
                cells.append(rf"\textbf{{{e_str}}} ({c_str})" if c == best_c else f"{e_str} ({c_str})")
            else:
                cells.append("--")
        lines.append(f"{b_disp} & {op} & " + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # --- Table 2: Field Reconstruction (Spline Methods) ---
    spline_methods = [m for m in method_order if field_df[field_df["Method"] == m]["Field_Err_Display"].notna().any()]
    spline_hdrs = [m.replace("GenProf-", "GP-") for m in spline_methods]
    lines += [
        r"% === Table 2: Field Reconstruction Rel. L2 % (Field Cov95%) ===",
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\caption{Field reconstruction Relative $L^2$ error \% ($^*$raw RMSE for zero-signal \texttt{ConstNeu}) and pointwise 95\% CI coverage across spline methods (Weak-SINDy is parameter-only).}",
        rf"\begin{{tabular}}{{l{'c' * len(spline_methods)}}}",
        r"\toprule",
        "Benchmark & " + " & ".join(_esc(h) for h in spline_hdrs) + r" \\",
        r"\midrule",
    ]
    row_order_f = list(dict.fromkeys(field_df["Benchmark"].tolist()))
    f_err = _sanitize_finite(field_df.pivot(index="Benchmark", columns="Method", values="Field_Err_Display")).reindex(index=row_order_f, columns=spline_methods)
    f_cov = _sanitize_finite(field_df.pivot(index="Benchmark", columns="Method", values="Field_Cov95")).reindex(index=row_order_f, columns=spline_methods)
    f_meta = field_df.drop_duplicates("Benchmark").set_index("Benchmark").reindex(row_order_f)

    for b in row_order_f:
        is_rel = bool(f_meta.loc[b, "Field_Err_IsRel"])
        vals = f_err.loc[b].values
        best_c = int(np.nanargmin(vals)) if np.any(np.isfinite(vals)) else -1
        cells = []
        for c, m in enumerate(spline_methods):
            ev, cv = f_err.loc[b, m], f_cov.loc[b, m]
            if np.isfinite(ev):
                e_str = _fmt_compact_err(ev, is_rel).replace("%", r"\%").replace("*", r"$^*$")
                c_str = f"{cv:.1f}\\%" if np.isfinite(cv) else "--"
                cells.append(rf"\textbf{{{e_str}}} ({c_str})" if c == best_c else f"{e_str} ({c_str})")
            else:
                cells.append("--")
        lines.append(f"{_esc(b)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # --- Table 3: Aggregate Method Leaderboard ---
    lines += [
        r"% === Table 3: Cross-Benchmark Aggregate Method Leaderboard ===",
        r"\begin{table}[t]",
        r"\centering\footnotesize",
        r"\caption{Aggregate performance across all non-null constant-coefficient PDE benchmarks.}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Param Wins & Med. Err Ratio & Param Cov95 & Med. $|\mathrm{SE/SD}-1|$ & Field $L^2$ (\%) & Field Cov95 & Time (s) \\",
        r"\midrule",
    ]
    for m, row in leaderboard_df.iterrows():
        l2_s = f"{row['Med_RelL2_pct']:.2f}" if np.isfinite(row["Med_RelL2_pct"]) else "--"
        fc_s = f"{row['Mean_Field_Cov95']:.1f}\\%" if np.isfinite(row["Mean_Field_Cov95"]) else "--"
        pc_s = f"{row['Mean_Param_Cov95']:.1f}\\%" if np.isfinite(row["Mean_Param_Cov95"]) else "--"
        mr_s = f"{row['Med_RMSE_Ratio']:.2f}$\\times$" if np.isfinite(row["Med_RMSE_Ratio"]) else "--"
        sr_s = f"{row['Med_Abs_SESD_Err']:.2f}" if np.isfinite(row["Med_Abs_SESD_Err"]) else "--"
        lines.append(
            f"{_esc(m)} & {row['Param_Wins']} & {mr_s} & {pc_s} & {sr_s} & {l2_s} & {fc_s} & {row['Med_Time_s']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    tex_str = "\n".join(lines)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(tex_str, encoding="utf-8")
    return tex_str


# =============================================================================
# 5. One-Call Wrapper (Notebook & CLI)
# =============================================================================
def summarize_multibench(
    save_dir: str | Path = "./output/Baselines",
    n: int = 3000,
    benches: list[str] | None = None,
    exclude_nullity: bool = True,
    show: bool | None = None,
):
    """Loads all completed benchmarks, saves CSVs + LaTeX + 5-panel heatmap, and returns tables."""
    save_dir = Path(save_dir)
    param_df, field_df, method_order = load_multibench_results(save_dir, n=n, benches=benches)
    leaderboard = build_method_leaderboard(param_df, field_df, method_order, exclude_nullity=exclude_nullity)

    param_df.to_csv(save_dir / f"multibench_param_summary_n{n}.csv", index=False)
    field_df.to_csv(save_dir / f"multibench_field_summary_n{n}.csv", index=False)
    leaderboard.to_csv(save_dir / f"multibench_leaderboard_n{n}.csv")

    tex_str = export_multibench_latex(
        param_df, field_df, leaderboard, method_order,
        out_path=save_dir / f"multibench_tables_n{n}.tex",
    )

    n_benches = field_df["Benchmark"].nunique()
    hi_method = "EWA-GN (Ours)" if "EWA-GN (Ours)" in method_order else "EWA (Ours)"
    fig = plot_multibench_heatmaps(
        param_df, field_df, method_order,
        title=f"Multi-Benchmark PDE Comparison Summary ({n_benches} PDEs, n={n})",
        save_path=save_dir / f"multibench_heatmap_n{n}.jpg",
        show=show,
        highlight_method=hi_method,
    )

    return {
        "leaderboard": leaderboard,
        "param_df": param_df,
        "field_df": field_df,
        "param_err_pivot": param_df.pivot(index="RowLabel", columns="Method", values="Err_Display")[method_order],
        "param_cov_pivot": param_df.pivot(index="RowLabel", columns="Method", values="Cov95")[method_order],
        "field_l2_pivot": field_df.pivot(index="Benchmark", columns="Method", values="Field_Err_Display")[method_order],
        "latex": tex_str,
        "fig": fig,
    }


if __name__ == "__main__":
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", type=str, default="./output/Baselines")
    parser.add_argument("-n", "--sample_size", type=int, default=3000)
    parser.add_argument("--benches", nargs="+", default=None)
    args = parser.parse_args()

    out = summarize_multibench(save_dir=args.save_dir, n=args.sample_size, benches=args.benches, show=False)
    print("\n=== Cross-Benchmark Method Leaderboard ===")
    print(out["leaderboard"].to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved heatmap, CSVs, and LaTeX tables to {args.save_dir}")
