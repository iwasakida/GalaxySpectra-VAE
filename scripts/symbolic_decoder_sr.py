"""Symbolic regression backends for mapping 6D latent coordinates to spectral basis coefficients.

Supports:
  - ``pysr``: Full genetic-programming symbolic regression via PySR / SymbolicRegression.jl.
  - ``sparse_poly``: Fast, deterministic, pure-Python sparse symbolic regression
    using Orthogonal Matching Pursuit (OMP) + ridge/OLS refit over an interpretable
    library of polynomial & smooth nonlinear terms (exp, tanh, softplus/asinh-like),
    selecting the Pareto-optimal formula by validation BIC / complexity cap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from scipy.stats import spearmanr
from sklearn.linear_model import OrthogonalMatchingPursuit


@dataclass
class SymbolicEquation:
    """A fitted closed-form symbolic expression for one basis coefficient."""

    coef_name: str
    coef_kind: str
    backend: str
    target_transform: str
    transform_scale: float
    complexity: int
    sympy_str: str
    latex_str: str
    train_r2: float
    val_r2: float
    val_rmse: float
    val_spearman: float
    pareto_front: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "coef_name": self.coef_name,
            "coef_kind": self.coef_kind,
            "backend": self.backend,
            "target_transform": self.target_transform,
            "transform_scale": self.transform_scale,
            "complexity": self.complexity,
            "sympy": self.sympy_str,
            "latex": self.latex_str,
            "train_r2": self.train_r2,
            "val_r2": self.val_r2,
            "val_rmse": self.val_rmse,
            "val_spearman": self.val_spearman,
            "pareto_front": self.pareto_front,
        }


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-30)


def _forward_transform(
    y: np.ndarray, transform: str, scale: float | None = None
) -> tuple[np.ndarray, float]:
    if transform == "none":
        return y.astype(np.float64), 1.0
    if transform == "asinh":
        if scale is None:
            med = float(np.median(np.abs(y)))
            iqr = float(np.percentile(np.abs(y), 75) - np.percentile(np.abs(y), 25))
            scale = max(med, iqr, 1.0)
        return np.arcsinh(y.astype(np.float64) / scale), float(scale)
    raise ValueError(f"Unknown target transform: {transform!r}")


def _inverse_transform(y_t: np.ndarray, transform: str, scale: float) -> np.ndarray:
    if transform == "none":
        return y_t
    if transform == "asinh":
        return scale * np.sinh(np.clip(y_t, -12.0, 12.0))
    raise ValueError(f"Unknown target transform: {transform!r}")


def evaluate_equation(
    sympy_str: str,
    feature_names: list[str],
    x: np.ndarray,
    target_transform: str = "none",
    transform_scale: float = 1.0,
) -> np.ndarray:
    """Evaluate a SymPy expression string on feature matrix x (N, D)."""
    symbols = [sp.Symbol(name) for name in feature_names]
    expr = sp.sympify(sympy_str, locals={name: sym for name, sym in zip(feature_names, symbols)})
    fn = sp.lambdify(symbols, expr, modules="numpy")
    args = [x[:, i].astype(np.float64) for i in range(x.shape[1])]
    pred_t = np.asarray(fn(*args), dtype=np.float64)
    if pred_t.ndim == 0:
        pred_t = np.full(len(x), float(pred_t), dtype=np.float64)
    return _inverse_transform(pred_t, target_transform, transform_scale)


def _build_symbolic_library(
    x: np.ndarray,
    feature_names: list[str],
    max_degree: int = 2,
    include_nonlinear: bool = True,
) -> tuple[np.ndarray, list[sp.Expr], list[int]]:
    """Construct a candidate library of interpretable symbolic terms over x."""
    n, d = x.shape
    syms = [sp.Symbol(name) for name in feature_names]
    cols: list[np.ndarray] = []
    exprs: list[sp.Expr] = []
    costs: list[int] = []

    # Degree 1
    for i in range(d):
        cols.append(x[:, i])
        exprs.append(syms[i])
        costs.append(1)

    # Degree 2 (squares and pairwise interactions)
    if max_degree >= 2:
        for i in range(d):
            for j in range(i, d):
                cols.append(x[:, i] * x[:, j])
                exprs.append(syms[i] ** 2 if i == j else syms[i] * syms[j])
                costs.append(2)

    # Degree 3 (pure cubes and leading pairwise cubes)
    if max_degree >= 3:
        for i in range(d):
            cols.append(x[:, i] ** 3)
            exprs.append(syms[i] ** 3)
            costs.append(3)
        for i in range(d):
            for j in range(d):
                if i != j:
                    cols.append((x[:, i] ** 2) * x[:, j])
                    exprs.append((syms[i] ** 2) * syms[j])
                    costs.append(3)

    # Smooth nonlinear univariate terms (bounded or astrophysically natural)
    if include_nonlinear:
        for i in range(d):
            xi = x[:, i]
            # tanh(x_i) — saturating transition (e.g. red/blue bimodality)
            cols.append(np.tanh(xi))
            exprs.append(sp.tanh(syms[i]))
            costs.append(2)
            # 1 / (1 + x_i^2) — localized bump
            cols.append(1.0 / (1.0 + xi**2))
            exprs.append(1 / (1 + syms[i] ** 2))
            costs.append(3)
            # asinh(x_i) — logarithmic-like compression for tails
            cols.append(np.arcsinh(xi))
            exprs.append(sp.asinh(syms[i]))
            costs.append(2)

    Phi = np.column_stack(cols).astype(np.float64)
    return Phi, exprs, costs


def _fit_sparse_poly(
    x_train: np.ndarray,
    y_train_t: np.ndarray,
    x_val: np.ndarray,
    y_val_orig: np.ndarray,
    feature_names: list[str],
    target_transform: str,
    transform_scale: float,
    max_terms: int = 8,
    max_degree: int = 2,
    include_nonlinear: bool = True,
) -> tuple[sp.Expr, int, list[dict[str, Any]]]:
    """Fit a Pareto front of sparse symbolic expressions via OMP + ridge-stabilized refit."""
    Phi_tr, exprs, costs = _build_symbolic_library(
        x_train, feature_names, max_degree=max_degree, include_nonlinear=include_nonlinear
    )
    Phi_va, _, _ = _build_symbolic_library(
        x_val, feature_names, max_degree=max_degree, include_nonlinear=include_nonlinear
    )

    # Standardize columns for fair greedy selection
    col_mean = Phi_tr.mean(axis=0)
    col_std = Phi_tr.std(axis=0)
    col_std = np.where(col_std > 1e-12, col_std, 1.0)
    Phi_tr_std = (Phi_tr - col_mean) / col_std
    y_centered = y_train_t - y_train_t.mean()

    pareto: list[dict[str, Any]] = []
    best_expr: sp.Expr = sp.Float(round(float(y_train_t.mean()), 4))
    best_complexity = 1
    best_score = float("inf")
    n_val = len(y_val_orig)
    val_var = max(float(np.var(y_val_orig)), 1e-12)

    for k in range(1, min(max_terms, Phi_tr.shape[1]) + 1):
        omp = OrthogonalMatchingPursuit(n_nonzero_coefs=k, fit_intercept=False)
        omp.fit(Phi_tr_std, y_centered)
        active = np.flatnonzero(omp.coef_)
        if len(active) == 0:
            continue

        # Ridge-stabilized refit on unstandardized selected columns + intercept
        design_tr = np.column_stack([np.ones(len(x_train)), Phi_tr[:, active]])
        design_va = np.column_stack([np.ones(len(x_val)), Phi_va[:, active]])
        reg = np.eye(design_tr.shape[1]) * 1e-4
        reg[0, 0] = 0.0
        beta = np.linalg.solve(design_tr.T @ design_tr + reg, design_tr.T @ y_train_t)

        # Build clean rounded SymPy expression and evaluate it directly on val
        expr = sp.Float(round(float(beta[0]), 4))
        for coef_val, idx in zip(beta[1:], active):
            if abs(coef_val) < 1e-6:
                continue
            expr = expr + sp.Float(round(float(coef_val), 4)) * exprs[idx]

        pred_va = evaluate_equation(
            str(expr), feature_names, x_val, target_transform, transform_scale
        )
        if not np.isfinite(pred_va).all():
            continue

        mse_va = float(np.mean((y_val_orig - pred_va) ** 2))
        r2_va = _r2_score(y_val_orig, pred_va)
        complexity = 1 + sum(costs[idx] + 1 for idx in active)

        # BIC-like parsimony objective on normalized validation MSE
        bic_like = n_val * np.log(max(mse_va / val_var, 1e-12)) + complexity * np.log(n_val) * 3.0
        pareto.append(
            {
                "n_terms": int(len(active)),
                "complexity": int(complexity),
                "val_r2": float(r2_va),
                "val_rmse": float(np.sqrt(mse_va)),
                "bic_like": float(bic_like),
                "sympy": str(expr),
            }
        )
        if bic_like < best_score:
            best_score = bic_like
            best_expr = expr
            best_complexity = int(complexity)

    return best_expr, best_complexity, pareto


def _round_sympy_floats(expr: sp.Expr, ndigits: int = 3) -> sp.Expr:
    """Round floating-point constants in a SymPy expression for readable output."""
    return expr.xreplace(
        {
            atom: sp.Float(round(float(atom), ndigits))
            for atom in expr.atoms(sp.Float)
        }
    )


def _fit_pysr(
    x_train: np.ndarray,
    y_train_t: np.ndarray,
    x_val: np.ndarray,
    y_val_orig: np.ndarray,
    feature_names: list[str],
    target_transform: str,
    transform_scale: float,
    coef_name: str,
    pysr_dir: Path,
    niterations: int = 40,
    populations: int = 16,
    maxsize: int = 20,
    parsimony: float = 0.003,
    timeout_in_seconds: int | None = 120,
    no_nesting: bool = False,
    no_division: bool = False,
    seed: int = 42,
) -> tuple[sp.Expr, int, list[dict[str, Any]]]:
    """Fit symbolic regression with PySRRegressor."""
    try:
        from pysr import PySRRegressor
    except ImportError as exc:
        raise ImportError(
            "PySR is not installed in this environment. Run with:\n"
            "  uv run --with pysr --with torch --with numpy --with pyarrow "
            "--with scipy --with scikit-learn --with sympy --with matplotlib "
            "scripts/run_symbolic_decoder.py --sr-backend pysr ..."
        ) from exc

    pysr_dir.mkdir(parents=True, exist_ok=True)
    binary_ops = ["+", "-", "*"] if no_division else ["+", "-", "*", "/"]
    # Avoid double-exponential sinh(exp(x)) when target_transform == "asinh"
    if no_nesting:
        unary_ops = ["tanh", "asinh"] if target_transform == "asinh" else ["tanh", "exp"]
        nested_constraints = {op: {other: 0 for other in unary_ops} for op in unary_ops}
    else:
        unary_ops = ["tanh", "asinh", "square"] if target_transform == "asinh" else ["tanh", "asinh", "square", "exp"]
        nested_constraints = None

    model = PySRRegressor(
        niterations=niterations,
        populations=populations,
        maxsize=maxsize,
        binary_operators=binary_ops,
        unary_operators=unary_ops,
        nested_constraints=nested_constraints,
        parsimony=parsimony,
        timeout_in_seconds=timeout_in_seconds,
        random_state=seed,
        deterministic=True,
        parallelism="serial",
        model_selection="best",
        output_directory=str(pysr_dir),
        run_id=coef_name,
        progress=False,
        verbosity=0,
    )
    model.fit(x_train, y_train_t, variable_names=feature_names)

    pareto: list[dict[str, Any]] = []
    n_val = len(y_val_orig)
    val_var = max(float(np.var(y_val_orig)), 1e-12)
    best_expr = sp.Float(round(float(y_train_t.mean()), 3))
    best_complexity = 1
    best_bic = float("inf")

    for _, row in model.equations_.iterrows():
        raw_expr = sp.sympify(str(row["sympy_format"]))
        expr_clean = _round_sympy_floats(sp.simplify(raw_expr), ndigits=3)
        expr_str = str(expr_clean)
        comp = int(row["complexity"])
        try:
            pred_va = evaluate_equation(
                expr_str, feature_names, x_val, target_transform, transform_scale
            )
            if not np.isfinite(pred_va).all():
                continue
            mse_va = float(np.mean((y_val_orig - pred_va) ** 2))
            val_r2 = _r2_score(y_val_orig, pred_va)
            val_rmse = float(np.sqrt(mse_va))
        except Exception:
            continue
        bic_like = n_val * np.log(max(mse_va / val_var, 1e-12)) + comp * np.log(n_val) * 2.5
        pareto.append(
            {
                "complexity": comp,
                "train_loss": float(row["loss"]),
                "score": float(row["score"]),
                "val_r2": float(val_r2),
                "val_rmse": float(val_rmse),
                "bic_like": float(bic_like),
                "sympy": expr_str,
            }
        )
        if bic_like < best_bic:
            best_bic = bic_like
            best_expr = expr_clean
            best_complexity = comp

    return best_expr, best_complexity, pareto


def fit_symbolic_coefficient(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    coef_name: str,
    coef_kind: str,
    backend: str = "sparse_poly",
    target_transform: str = "none",
    max_terms: int = 8,
    max_degree: int = 2,
    include_nonlinear: bool = True,
    pysr_dir: Path | None = None,
    pysr_kwargs: dict[str, Any] | None = None,
) -> SymbolicEquation:
    """Fit a closed-form symbolic formula for a single basis coefficient."""
    y_train_t, scale = _forward_transform(y_train, target_transform)

    if backend == "sparse_poly":
        expr, complexity, pareto = _fit_sparse_poly(
            x_train,
            y_train_t,
            x_val,
            y_val,
            feature_names,
            target_transform,
            scale,
            max_terms=max_terms,
            max_degree=max_degree,
            include_nonlinear=include_nonlinear,
        )
    elif backend == "pysr":
        kwargs = dict(pysr_kwargs or {})
        expr, complexity, pareto = _fit_pysr(
            x_train,
            y_train_t,
            x_val,
            y_val,
            feature_names,
            target_transform,
            scale,
            coef_name=coef_name,
            pysr_dir=pysr_dir or Path("pysr_runs"),
            **kwargs,
        )
    else:
        raise ValueError(f"Unsupported sr backend {backend!r}; use 'pysr' or 'sparse_poly'")

    sympy_str = str(expr)
    latex_str = sp.latex(expr)
    if target_transform == "asinh":
        latex_str = rf"{scale:.3g}\,\sinh\!\left({latex_str}\right)"

    pred_tr = evaluate_equation(
        sympy_str, feature_names, x_train, target_transform, scale
    )
    pred_va = evaluate_equation(
        sympy_str, feature_names, x_val, target_transform, scale
    )
    rho = float(spearmanr(y_val, pred_va).statistic)

    return SymbolicEquation(
        coef_name=coef_name,
        coef_kind=coef_kind,
        backend=backend,
        target_transform=target_transform,
        transform_scale=float(scale),
        complexity=int(complexity),
        sympy_str=sympy_str,
        latex_str=latex_str,
        train_r2=_r2_score(y_train, pred_tr),
        val_r2=_r2_score(y_val, pred_va),
        val_rmse=float(np.sqrt(np.mean((y_val - pred_va) ** 2))),
        val_spearman=rho,
        pareto_front=pareto,
    )
