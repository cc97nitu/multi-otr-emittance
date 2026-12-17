"""Reconstruction of the 4×4 beam matrix Σ0 at the reference point, the emittances and
the coupled Twiss functions.

Σ_s = M_s Σ0 M_sᵀ at every screen s; the measured (Σxx, Σxy, Σyy) give linear
equations in the 10 independent elements of Σ0 (order PARAMS; coordinates
x, x', y, y'). The transfer matrices M_s from the reference point are an input.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .dispersion import M3

PARAMS = ((0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
MEASURED = ((0, 0), (0, 2), (2, 2))                  # Σxx, Σxy, Σyy = sxx, sxy, syy
FREE = {"4d": list(range(10)), "2x2d": [0, 1, 4, 7, 8, 9]}   # 2x2d: cross block fixed to 0
J4 = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], float)
DEGENERATE = 0.01                    # relative difference of the mode emittances below which twiss() warns


def theta_to_sigma(theta):
    s = np.zeros((4, 4))
    for t, (i, j) in zip(theta, PARAMS):
        s[i, j] = s[j, i] = t
    return s


def design_rows(M):
    """3×10 matrix: (Σxx, Σxy, Σyy) at the screen as linear functions of PARAMS of Σ0."""
    M = np.asarray(M, float)[:4, :4]
    rows = np.zeros((3, len(PARAMS)))
    for p, (i, j) in enumerate(PARAMS):
        S = np.outer(M[:, i], M[:, j])
        S = S + S.T if i != j else S
        rows[:, p] = [S[a, b] for a, b in MEASURED]
    return rows


@dataclass
class FitResult:
    theta: np.ndarray                # 10 elements of Σ0 (PARAMS order); fixed ones are 0
    cov: np.ndarray                  # 10×10, zero rows/columns for fixed elements
    condition_number: float          # of the design matrix
    mode: str
    constrained: bool = False

    @property
    def sigma0(self):
        return theta_to_sigma(self.theta)

    @property
    def positive_definite(self):
        return bool(np.all(np.linalg.eigvalsh(self.sigma0) > 0))


def _system(moments: pd.DataFrame, matrices, mode):
    """Linear system A·θ = y for the free parameters of the mode, and the errors of y."""
    used = (0, 1, 2) if mode == "4d" else (0, 2)      # 2x2d: sxx and syy only
    free = FREE[mode]
    A, y, e = [], [], []
    for _, row in moments.iterrows():
        if mode == "4d" and not np.isfinite(row["sxy"]):
            raise ValueError(f"{row['screen']}: no sxy; use mode '2x2d' or the gauss2d estimator")
        A.append(design_rows(matrices[row["screen"]])[np.ix_(used, free)])
        y.append([row[M3[i]] for i in used])
        e.append([row[f"e_{M3[i]}"] for i in used])
    A, y, e = np.vstack(A), np.concatenate(y), np.concatenate(e)
    if np.linalg.matrix_rank(A) < len(free):
        raise ValueError(f"{len(y)} equations from {list(moments['screen'])} do not determine {len(free)} parameters")
    s = np.linalg.svd(A, compute_uv=False)
    return A, y, e, free, float(s[0] / s[-1])


def _propagate(P, e):
    """Covariance of P·y for uncorrelated y with standard deviations e. The notebooks
    have P·diag(e)·Pᵀ, squared element-wise afterwards; corrected to P·diag(e²)·Pᵀ."""
    return P @ np.diag(e ** 2) @ P.T


def fit_sigma0(moments: pd.DataFrame, matrices, mode="4d") -> FitResult:
    """Unweighted least squares for Σ0 (np.linalg.lstsq, as in the notebooks).

    moments: one row per screen with sxx, sxy, syy and their errors e_* (dispersion-
    corrected). matrices: {screen: 4×4 transfer matrix}. Mode "4d": 10 elements
    from Σxx, Σxy, Σyy; "2x2d": the two 2×2 blocks from Σxx, Σyy. The covariance
    of Σ0 is the errors propagated through the fit: (AᵀA)⁻¹Aᵀ·diag(e²)·A(AᵀA)⁻¹.
    """
    A, y, e, free, cond = _system(moments, matrices, mode)
    theta, cov = np.zeros(10), np.zeros((10, 10))
    theta[free] = np.linalg.lstsq(A, y, rcond=None)[0]
    cov[np.ix_(free, free)] = _propagate(np.linalg.pinv(A), e)
    return FitResult(theta, cov, cond, mode)


def _cholesky_to_theta(l, mode):
    L = np.zeros((4, 4))
    if mode == "4d":
        L[np.tril_indices(4)] = l
    else:
        L[[0, 1, 1, 2, 3, 3], [0, 0, 1, 2, 2, 3]] = l
    S = L @ L.T
    return np.array([S[i, j] for i, j in PARAMS])


def fit_sigma0_constrained(moments: pd.DataFrame, matrices, mode="4d") -> FitResult:
    """The same unweighted fit with Σ0 = L·Lᵀ, positive semi-definite by construction
    (replaces the notebooks' abs() on matrix elements). Starts from fit_sigma0
    projected onto the positive-definite matrices; the errors are propagated
    through the linearised fit."""
    A, y, e, free, cond = _system(moments, matrices, mode)
    w, U = np.linalg.eigh(fit_sigma0(moments, matrices, mode).sigma0)
    L0 = np.linalg.cholesky(U @ np.diag(np.maximum(w, w.max() * 1e-6)) @ U.T)
    l0 = L0[np.tril_indices(4)] if mode == "4d" else L0[[0, 1, 1, 2, 3, 3], [0, 0, 1, 2, 2, 3]]
    scale, ys = np.abs(l0).max(), np.abs(y).max()     # O(1) unknowns and residuals for the solver
    fit = least_squares(lambda u: (A @ _cholesky_to_theta(u * scale, mode)[free] - y) / ys,
                        l0 / scale, method="lm", xtol=1e-14, ftol=1e-14)
    l = fit.x * scale
    G = np.zeros((10, l.size))                        # dθ/dl, numerically
    for k in range(l.size):
        h = 1e-6 * max(abs(l[k]), scale * 1e-3)
        dl = np.zeros(l.size)
        dl[k] = h
        G[:, k] = (_cholesky_to_theta(l + dl, mode) - _cholesky_to_theta(l - dl, mode)) / (2 * h)
    cov_l = _propagate(np.linalg.pinv(A @ G[free]), e)
    return FitResult(_cholesky_to_theta(l, mode), G @ cov_l @ G.T, cond, mode, True)


def emittances(sigma) -> dict:
    """Projected (eps_x, eps_y) and eigen-emittances (eps_1 ≥ eps_2) [m·rad].

    Eigen-emittances are |Im λ| of the eigenvalues ±iε of J·Σ, sorted, one per ±
    pair (the notebooks' eigvals()[[0, 2]] depends on numpy's order). NaN where
    the matrix or its 2×2 block is not positive definite.
    """
    sigma = np.asarray(sigma, float)
    out = {}
    for p, sl in (("x", slice(0, 2)), ("y", slice(2, 4))):
        det = np.linalg.det(sigma[sl, sl])
        out[f"eps_{p}"] = np.sqrt(det) if det > 0 and sigma[sl, sl][0, 0] > 0 else np.nan
    lam = np.linalg.eigvals(J4 @ sigma)
    im = np.sort(np.abs(lam.imag))[::-1]
    physical = np.all(np.abs(lam.real) <= 1e-6 * max(im.max(), 1e-300))
    out["eps_1"], out["eps_2"] = (im[0], im[2]) if physical else (np.nan, np.nan)
    return out


def twiss(sigma) -> dict:
    """Coupled Twiss functions of a positive-definite Σ, with MAD-NG's names and conventions.

    Σ = T·diag(ε1, ε1, ε2, ε2)·Tᵀ with T symplectic, its columns being the real and
    imaginary parts of the eigenvectors of Σ·J (eigenvalues ±iε). Mode 2 is the mode
    with the larger weight in the y rows of T, mode 1 the other; the phases are chosen
    such that T12 = T34 = 0 and T11, T33 > 0. Keys: betaij [m], alfaij, gamaij [1/m] with
    i the plane (1 = x, 2 = y) and j the mode, and the mode emittances eps_1, eps_2
    [m·rad]. Those follow the mode order, whereas emittances() sorts them by size.
    Raises ValueError if Σ is not positive definite.
    """
    sigma = np.asarray(sigma, float)
    lam, vec = np.linalg.eig(sigma @ J4)
    modes = np.flatnonzero(lam.imag > 0)
    if len(modes) != 2 or not np.all(np.linalg.eigvalsh(sigma) > 0):
        raise ValueError("the beam matrix is not positive definite")
    eps, T = lam.imag[modes], np.zeros((4, 4))
    for k, v in enumerate(vec[:, modes].T):
        v = v / np.sqrt(v.real @ J4 @ v.imag)                    # symplectic normalisation
        T[:, 2 * k], T[:, 2 * k + 1] = v.real, v.imag
    if np.sum(T[2:, :2] ** 2) > np.sum(T[2:, 2:] ** 2):          # the first one is y-like
        eps, T = eps[::-1], T[:, [2, 3, 0, 1]]
    for k in (0, 2):                                             # rotate each mode: T12 = T34 = 0
        c, s = T[k, k:k + 2] / np.hypot(*T[k, k:k + 2])
        T[:, k:k + 2] = T[:, k:k + 2] @ np.array([[c, -s], [s, c]])
    if abs(eps[0] - eps[1]) < DEGENERATE * eps.max():
        warnings.warn(f"mode emittances {eps[0]:.4g} and {eps[1]:.4g} m·rad are nearly equal: "
                      "the modes and their Twiss functions are not well defined")
    out = {}
    for i in (1, 2):
        for j in (1, 2):
            q, p = T[2 * i - 2:2 * i, 2 * j - 2:2 * j]           # position and angle rows of the block
            out.update({f"beta{i}{j}": float(q @ q), f"alfa{i}{j}": float(-q @ p), f"gama{i}{j}": float(p @ p)})
    return dict(out, eps_1=float(eps[0]), eps_2=float(eps[1]))
