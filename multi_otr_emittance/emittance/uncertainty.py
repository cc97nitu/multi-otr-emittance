"""Statistical uncertainties of the emittances: Monte Carlo and bootstrap.

Both return a DataFrame indexed by quantity with columns value (mean of the
samples), err (their standard deviation), as in the notebooks, and frac_invalid
(fraction of samples where the beam matrix or its block is not positive definite;
those are left out, where the notebooks took abs() of the matrix elements).
"""

import numpy as np
import pandas as pd

from .beam_matrix import FitResult, emittances, theta_to_sigma


def _summarise(names, samples: list) -> pd.DataFrame:
    rows = {}
    for name in names:
        col = np.array([s.get(name, np.nan) for s in samples], float)
        ok = col[np.isfinite(col)]
        rows[name] = dict(value=ok.mean() if ok.size else np.nan, err=ok.std() if ok.size else np.nan,
                          frac_invalid=1 - ok.size / col.size)
    return pd.DataFrame.from_dict(rows, orient="index")


def monte_carlo(fit: FitResult, n=5000, rng=None) -> pd.DataFrame:
    """Sample θ ~ N(θ̂, Cov θ̂) and evaluate the emittances of every sample.
    NaN everywhere if Cov θ̂ is not finite (a screen with a single shot)."""
    names = emittances(fit.sigma0)
    if not np.all(np.isfinite(fit.cov)):
        return _summarise(names, [{}])
    thetas = np.random.default_rng(rng).multivariate_normal(fit.theta, fit.cov, size=n, method="eigh")
    return _summarise(names, [emittances(theta_to_sigma(t)) for t in thetas])


def bootstrap(spots: pd.DataFrame, pipeline, n=200, rng=None) -> pd.DataFrame:
    """Resample shots with replacement within each (screen, condition) and redo everything.

    pipeline(spots) -> dict of emittances: the evaluation steps chained by the caller.
    Includes the shot scatter, and the dispersion uncertainty if the pipeline fits it.
    """
    rng = np.random.default_rng(rng)
    groups = list(spots.groupby(["screen", "condition"]).indices.values())
    samples = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(g, size=g.size) for g in groups])
        try:
            samples.append(pipeline(spots.iloc[idx].reset_index(drop=True)))
        except (ValueError, np.linalg.LinAlgError):
            samples.append({})
    return _summarise(pipeline(spots), samples)
