"""Spot fits on single OTR frames.

Pixel (row i, column j) of an oriented image[y, x] has its centre at x = j·h,
y = i·v [m], with h, v the calibration of the insertion (the notebooks'
convention). Both estimators return a dict with the centroid x, y [m], the
second moments sxx, sxy, syy [m²], success and message. A failed fit gives NaN
and success=False; earlier results are never reused.
"""

import numpy as np
from scipy.optimize import least_squares

MIN_SIGNIFICANCE = 5.0       # fitted amplitude must exceed this many of its standard errors


def _result(values=(np.nan,) * 5, message=""):
    return dict(zip(("x", "y", "sxx", "sxy", "syy"), values), success=not message, message=message)


def subtract_background(beam, background):
    """beam − mean(background frames), as float; no clipping (it would bias the moments)."""
    img = np.asarray(beam, dtype=float)
    return img - np.mean(background, axis=0) if len(background) else img


def _significant(fit):
    """Amplitude (parameter 0) above MIN_SIGNIFICANCE standard errors (σ from s²·(JᵀJ)⁻¹)."""
    s2 = float(fit.fun @ fit.fun) / max(fit.fun.size - fit.x.size, 1)
    try:
        var = np.linalg.inv(fit.jac.T @ fit.jac)[0, 0] * s2
    except np.linalg.LinAlgError:
        return False
    return var >= 0 and fit.x[0] > MIN_SIGNIFICANCE * max(np.sqrt(var), 1e-6)


# ------------------------------------------------------------------ profile1d

def _fit_profile(y, sigma0, loss):
    """A·exp(−(x−μ)²/(2σ²)) + c fitted to a profile; start values as tooling.fit_gaussian."""
    x = np.arange(y.size, dtype=float)
    q = y.size // 4
    c0 = np.median(y)
    p0 = [max(y.max() - c0, 1e-9), float(np.argmax(y[q:y.size - q]) + q), sigma0, c0]
    model = lambda p: p[0] * np.exp(-(x - p[1]) ** 2 / (2 * p[2] ** 2)) + p[3]
    return least_squares(lambda p: model(p) - y, p0, loss=loss,
                         bounds=([0, 0, 1, -np.inf], [np.inf, x[-1], np.inf, np.inf]))


def profile1d(img, h, v):
    """The notebooks' method: vertical profile (mean over columns) first, then the
    horizontal profile averaged over the rows within ±4σ_v. sxy is not measured (NaN).
    Fixed against the notebooks: Gaussian formula, gate clipped to the image."""
    try:
        fv = _fit_profile(img.mean(axis=1), 12.0, "soft_l1")
        lo = max(0, int(fv.x[1] - 4 * fv.x[2]))
        hi = min(img.shape[0], int(fv.x[1] + 4 * fv.x[2]))
        if not fv.success or hi <= lo:
            return _result(message="vertical fit failed")
        prof = img[lo:hi].mean(axis=0)
        fh = _fit_profile(prof, (prof.size - 1) / 10, "linear")
    except (ValueError, np.linalg.LinAlgError) as e:
        return _result(message=str(e))
    if not (fh.success and _significant(fh) and _significant(fv)):
        return _result(message="no significant spot")
    return _result((fh.x[1] * h, fv.x[1] * v, (fh.x[2] * h) ** 2, np.nan, (fv.x[2] * v) ** 2))


# ------------------------------------------------------------------ gauss2d

def _gauss2d(p, x, y):
    """A·exp(−½ dᵀC⁻¹d) + c with C = L·Lᵀ, L = [[l11, 0], [l21, l22]] (pixel units)."""
    A, mx, my, l11, l21, l22, c = p
    u1 = (x - mx) / l11
    u2 = (y - my - l21 * u1) / l22
    return A * np.exp(-0.5 * (u1 * u1 + u2 * u2)) + c


def _gauss2d_jac(p, x, y):
    A, mx, my, l11, l21, l22, c = p
    u1 = (x - mx) / l11
    u2 = (y - my - l21 * u1) / l22
    e = np.exp(-0.5 * (u1 * u1 + u2 * u2))
    g = -A * e                                   # d f / d u_k = g · u_k
    return np.column_stack([
        e,
        g * (-u1 / l11 + u2 * l21 / (l11 * l22)),
        g * (-u2 / l22),
        g * (-u1 * u1 / l11 + u2 * l21 * u1 / (l11 * l22)),
        g * (-u2 * u1 / l22),
        g * (-u2 * u2 / l22),
        np.ones_like(x),
    ])


def gauss2d(img, h, v, gate_k=4.0):
    """Rotated 2D Gaussian + pedestal, fitted to all pixels in ±gate_k·σ around the
    profile1d result; covariance parametrised by its Cholesky factor (always
    positive definite, no undefined angle).

    Fixed against the notebooks: no intensity threshold (it lets the pedestal be
    fitted on bright pixels only and biases the sizes low), correct units.
    Loss soft_l1 with scale 3× the pixel noise suppresses hot pixels; plain least
    squares for images without noise (simulation).
    """
    start = profile1d(img, 1.0, 1.0)
    if not start["success"]:
        return _result(message="no start values: " + start["message"])
    mx, my, sx, sy = start["x"], start["y"], np.sqrt(start["sxx"]), np.sqrt(start["syy"])
    ny, nx = img.shape
    i0, i1 = max(0, int(my - gate_k * sy)), min(ny, int(my + gate_k * sy) + 1)
    j0, j1 = max(0, int(mx - gate_k * sx)), min(nx, int(mx + gate_k * sx) + 1)
    yy, xx = np.mgrid[i0:i1, j0:j1]
    x, y, z = xx.ravel().astype(float), yy.ravel().astype(float), img[i0:i1, j0:j1].ravel()
    c0 = float(np.median(img))
    noise = 1.4826 * np.median(np.abs(img - c0))
    lower = [0, j0 - 1, i0 - 1, 0.3, -np.inf, 0.3, -np.inf]
    upper = [np.inf, j1, i1, np.inf, np.inf, np.inf, np.inf]
    p0 = np.clip([max(z.max() - c0, 1e-9), mx, my, sx, 0.0, sy, c0], np.add(lower, 1e-9), np.subtract(upper, 1e-9))
    try:
        fit = least_squares(lambda p: _gauss2d(p, x, y) - z, p0, jac=lambda p: _gauss2d_jac(p, x, y),
                            loss="soft_l1" if noise > 0 else "linear", f_scale=3 * max(noise, 1e-9),
                            bounds=(lower, upper), x_scale="jac")
    except (ValueError, np.linalg.LinAlgError) as e:
        return _result(message=str(e))
    if not fit.success or not _significant(fit):
        return _result(message="no significant spot" if fit.success else fit.message)
    _, mx, my, l11, l21, l22, _ = fit.x
    return _result((mx * h, my * v, (l11 * h) ** 2, l11 * l21 * h * v, (l21 ** 2 + l22 ** 2) * v ** 2))


ESTIMATORS = {"gauss2d": gauss2d, "profile1d": profile1d}
