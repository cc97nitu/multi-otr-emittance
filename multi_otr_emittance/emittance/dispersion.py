"""Shot averages, dispersion (fitted or zero) and subtraction of the dispersive beam size.

The dispersion is a separate step: fit_dispersion() needs off-energy conditions,
zero_dispersion() is the default when there are none or the fit is not wanted.
subtract_dispersion() takes either table.
"""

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
