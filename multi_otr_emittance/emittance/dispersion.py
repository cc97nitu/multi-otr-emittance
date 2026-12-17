"""Shot averages, dispersion (fitted or zero) and subtraction of the dispersive beam size.

The dispersion is a separate step: fit_dispersion() needs off-energy conditions,
zero_dispersion() is the default when there are none or the fit is not wanted.
subtract_dispersion() takes either table. dispersion_at_reference() fits the
dispersion at the reference point to the dispersion measured at the screens.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

M3 = ("sxx", "sxy", "syy")
ERR = tuple(f"e_{k}" for k in M3)                # standard deviations of the moments


def nominal_moments(spots: pd.DataFrame, nominal) -> pd.DataFrame:
    """Beam moments per screen from the shots of the nominal condition(s), as in the notebooks.

    Columns: screen, n, delta, sxx, sxy, syy and their errors e_sxx, e_sxy, e_syy
    (shot-to-shot standard deviations). gauss2d (sxy given): mean and standard
    deviation of the per-shot moments. profile1d (sxy NaN): sxx = (mean σx)² with
    error 2·mean(σx)·std(σx), the same for y. NaN errors with a single shot.
    """
    rows = []
    for screen, g in spots[spots["condition"].isin(list(nominal))].groupby("screen"):
        row = dict(screen=screen, n=len(g), delta=g["delta"].mean())
        if g["sxy"].notna().any():
            for k in M3:
                row.update({k: g[k].mean(), f"e_{k}": g[k].std()})
        else:
            row.update(sxy=np.nan, e_sxy=np.nan)
            for k in ("sxx", "syy"):
                s = np.sqrt(g[k])
                row.update({k: s.mean() ** 2, f"e_{k}": 2 * s.mean() * s.std()})
        rows.append(row)
    return pd.DataFrame(rows)


def fit_dispersion(spots: pd.DataFrame) -> pd.DataFrame:
    """Dispersion per screen: np.polyfit of degree 1 to the individual shot centroids
    x(δ), y(δ) of all conditions in spots (shot-to-shot jitter enters as scatter).

    Columns screen, Dx, Dx_err, Dy, Dy_err, x0, y0 [m]; the errors are polyfit's
    (covariance scaled by the residuals), x0, y0 the intercepts. Raises ValueError
    if a screen has data at only one δ (e.g. only Δf = 0).
    """
    rows = []
    for screen, g in spots.groupby("screen"):
        d = g["delta"].to_numpy(float)
        if np.unique(d).size < 2:
            raise ValueError(f"{screen}: dispersion fit needs at least two different Δf, "
                             f"data exist only at δ = {d[0]:.2e}")
        row = dict(screen=screen)
        for c in ("x", "y"):
            (D, u0), cov = np.polyfit(d, g[c].to_numpy(float), 1, cov=True)
            row.update({f"D{c}": D, f"D{c}_err": np.sqrt(cov[0, 0]), f"{c}0": u0})
        rows.append(row)
    return pd.DataFrame(rows)


def zero_dispersion(screens) -> pd.DataFrame:
    """The default dispersion table: D = 0 ± 0 at every screen."""
    return pd.DataFrame(dict(screen=list(screens), Dx=0.0, Dx_err=0.0, Dy=0.0, Dy_err=0.0))


def subtract_dispersion(nominal: pd.DataFrame, disp: pd.DataFrame, sigma_delta):
    """Betatron moments per screen: m − σδ²·(Dx², Dx·Dy, Dy²), as in the notebooks.

    nominal: nominal_moments() rows; disp: fit_dispersion() or zero_dispersion()
    table. The errors of the moments are left as they are.
    """
    out = nominal.copy()
    d = disp.set_index("screen")
    for idx, row in nominal.iterrows():
        Dx, Dy = d.loc[row["screen"], ["Dx", "Dy"]]
        corrected = np.array([row[k] for k in M3]) - sigma_delta ** 2 * np.array([Dx * Dx, Dx * Dy, Dy * Dy])
        out.loc[idx, list(M3)] = corrected
    return out


@dataclass
class DispersionFit:
    d0: np.ndarray                   # (Dx [m], Dx' [rad], Dy [m], Dy' [rad]) at the reference point
    cov: np.ndarray                  # 4×4 covariance of d0
    chi2_dof: float                  # weighted fit: χ²/dof; NaN if unweighted or no degree of freedom
    condition_number: float          # of the (weighted) design matrix
    weighted: bool
    predicted: pd.DataFrame          # screen, Dx, Dy [m] at the screens from d0


def dispersion_at_reference(disp: pd.DataFrame, matrices) -> DispersionFit:
    """Dispersion vector D0 at the reference point from the dispersion at the screens.

    No dispersion is generated in between (quadrupoles passed on axis, no bends), so
    (Dx, Dy) at screen s = rows x, y of M_s·D0, M_s the 4×4 transfer matrix from the
    reference point. disp: fit_dispersion() table; matrices: {screen: 4×4}.

    Least squares over all screens, weighted with 1/Dx_err², 1/Dy_err² when all errors
    are positive; with all errors exactly zero unweighted, the covariance then from the
    scatter about the fit, s²·(AᵀA)⁻¹ with s² = residual sum of squares / dof. The
    weighted covariance (AᵀWA)⁻¹ is scaled by χ²/dof when that exceeds 1. Raises
    ValueError for errors that are partly zero, negative or not finite, and when the
    screens do not determine all four components.
    """
    A = np.vstack([np.asarray(matrices[s], float)[[0, 2], :4] for s in disp["screen"]])
    b = disp[["Dx", "Dy"]].to_numpy(float).ravel()
    e = disp[["Dx_err", "Dy_err"]].to_numpy(float).ravel()
    if np.all(e == 0):
        weighted, w = False, np.ones_like(e)
    elif np.all(np.isfinite(e) & (e > 0)):
        weighted, w = True, 1 / e
    else:
        raise ValueError("dispersion errors must be all positive, or all zero for an unweighted fit")
    Aw, bw = A * w[:, None], b * w
    if np.linalg.matrix_rank(Aw) < 4:
        raise ValueError(f"{len(b)} equations from {list(disp['screen'])} do not determine Dx, Dx', Dy, Dy'")
    sv = np.linalg.svd(Aw, compute_uv=False)
    d0 = np.linalg.lstsq(Aw, bw, rcond=None)[0]
    dof = len(b) - 4
    ss = float(np.sum((bw - Aw @ d0) ** 2)) / dof if dof > 0 else np.nan
    cov = np.linalg.inv(Aw.T @ Aw)
    cov = cov * (max(ss, 1.0) if np.isfinite(ss) else 1.0) if weighted else cov * ss
    fit = (A @ d0).reshape(-1, 2)
    predicted = pd.DataFrame(dict(screen=list(disp["screen"]), Dx=fit[:, 0], Dy=fit[:, 1]))
    return DispersionFit(d0, cov, ss if weighted else np.nan, float(sv[0] / sv[-1]), weighted, predicted)
