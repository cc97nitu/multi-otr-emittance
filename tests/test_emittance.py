"""Emittance numerics on synthetic data: design rows, least squares and its errors, eigen-emittances,
dispersion, constrained fit, uncertainties, and the chain from a spot table."""

import warnings

import numpy as np
import pandas as pd

from multi_otr_emittance.emittance import (bootstrap, design_rows, dispersion_at_reference, emittances, fit_dispersion,
                                           fit_sigma0, fit_sigma0_constrained, monte_carlo, nominal_moments,
                                           subtract_dispersion, twiss, zero_dispersion)
from multi_otr_emittance.emittance.beam_matrix import J4, PARAMS

SCREENS = ["OTR0X", "OTR1X", "OTR2X", "OTR3X"]
EX, EY = 2e-9, 30e-12


def rotation(phi):                      # x-y rotation: couples the planes, symplectic
    c, s = np.cos(phi), np.sin(phi)
    return np.block([[c * np.eye(2), s * np.eye(2)], [-s * np.eye(2), c * np.eye(2)]])


def phase_matrix(mu, beta, alpha):
    """2×2 transport with phase advance mu between points with the same β, α."""
    c, s = np.cos(mu), np.sin(mu)
    return np.array([[c + alpha * s, beta * s], [-(1 + alpha * alpha) / beta * s, c - alpha * s]])


def beamline(seed=0):
    """Transfer matrices to 4 screens: spread phase advances and a different small x-y
    rotation at each screen (so the cross terms are measurable)."""
    rng = np.random.default_rng(seed)
    out = {}
    for s, mx, my, p in zip(SCREENS, np.radians([10, 50, 95, 140]) + rng.uniform(-.05, .05, 4),
                            np.radians([20, 70, 115, 160]) + rng.uniform(-.05, .05, 4), [0, .08, -.06, .12]):
        M = np.zeros((4, 4))
        M[:2, :2], M[2:, 2:] = phase_matrix(mx, 6.0, -1.0), phase_matrix(my, 3.0, 1.5)
        out[s] = rotation(p) @ M
    return out


def sigma0_true():
    S = np.zeros((4, 4))
    S[:2, :2] = EX * np.array([[6.0, 1.0], [1.0, 2 / 6.0]])          # β=6, α=−1
    S[2:, 2:] = EY * np.array([[3.0, -1.5], [-1.5, 3.25 / 3.0]])     # β=3, α=1.5
    return rotation(0.02) @ S @ rotation(0.02).T     # coupled, eigen-emittances EX, EY


def exact_moments(S0, matrices, rel_err=1e-3):
    rows = []
    for s, M in matrices.items():
        S = M @ S0 @ M.T
        err = rel_err * np.array([S[0, 0], np.sqrt(S[0, 0] * S[2, 2]), S[2, 2]])
        rows.append(dict(screen=s, sxx=S[0, 0], sxy=S[0, 2], syy=S[2, 2], e_sxx=err[0], e_sxy=err[1], e_syy=err[2]))
    return pd.DataFrame(rows)


def test_design_rows():
    rng = np.random.default_rng(1)
    M, A = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
    S0 = A @ A.T
    S = M @ S0 @ M.T
    np.testing.assert_allclose(design_rows(M) @ [S0[i, j] for i, j in PARAMS], [S[0, 0], S[0, 2], S[2, 2]])
    # the notebooks' hand-written 2D row for Σxx: (M11², 2·M11·M12, M12²)
    np.testing.assert_allclose(design_rows(M)[0, [0, 1, 4]], [M[0, 0] ** 2, 2 * M[0, 0] * M[0, 1], M[0, 1] ** 2])


def test_least_squares_exact_and_errors():
    S0, mats = sigma0_true(), beamline()
    base = exact_moments(S0, mats)
    fit = fit_sigma0(base, mats)
    np.testing.assert_allclose(fit.sigma0, S0, rtol=1e-6, atol=1e-6 * np.abs(S0).max())
    rng = np.random.default_rng(2)       # noise with the stated errors: scatter of θ = propagated errors
    thetas = []
    for _ in range(400):
        noisy = base.copy()
        for k in ("sxx", "sxy", "syy"):
            noisy[k] = base[k] + rng.normal(size=4) * base[f"e_{k}"]
        thetas.append(fit_sigma0(noisy, mats).theta)
    ratio = np.std(thetas, axis=0) / np.sqrt(np.diag(fit.cov))
    assert np.all((0.85 < ratio) & (ratio < 1.15)), ratio


def test_2x2d_mode_on_uncoupled_beam():
    S0 = sigma0_true()
    S0[:2, 2:] = S0[2:, :2] = 0
    mats = {s: np.block([[M[:2, :2], np.zeros((2, 2))], [np.zeros((2, 2)), M[2:, 2:]]]) for s, M in beamline(3).items()}
    mom = exact_moments(S0, mats).assign(sxy=np.nan)
    fit = fit_sigma0(mom, mats, "2x2d")
    np.testing.assert_allclose(fit.sigma0, S0, rtol=1e-6, atol=1e-6 * np.abs(S0).max())


def test_emittances():
    S0 = sigma0_true()
    e = emittances(S0)
    np.testing.assert_allclose([e["eps_1"], e["eps_2"]], [EX, EY], rtol=1e-9)
    assert e["eps_y"] > EY                           # projected εy grows with coupling
    M = beamline()["OTR3X"]                          # invariant under symplectic transport
    assert np.allclose(M.T @ J4 @ M, J4)
    e2 = emittances(M @ S0 @ M.T)
    np.testing.assert_allclose([e2["eps_1"], e2["eps_2"]], [EX, EY], rtol=1e-6)
    bad = S0.copy()
    bad[2, 2] = -bad[2, 2]
    assert np.isnan(emittances(bad)["eps_2"]) and np.isnan(emittances(bad)["eps_y"])


def block(tw, i, j):
    """ε-normalised 2×2 block of plane i from mode j."""
    b, a, g = (tw[f"{f}{i}{j}"] for f in ("beta", "alfa", "gama"))
    return np.array([[b, -a], [-a, g]])


def test_twiss_uncoupled():
    S = rotation(-0.02) @ sigma0_true() @ rotation(-0.02).T
    tw = twiss(S)
    expected = dict(beta11=6, alfa11=-1, gama11=2 / 6, beta22=3, alfa22=1.5, gama22=3.25 / 3, eps_1=EX, eps_2=EY)
    for name, value in expected.items():
        assert np.isclose(tw[name], value, rtol=1e-6), name
    for name in ("beta12", "alfa12", "gama12", "beta21", "alfa21", "gama21"):
        assert abs(tw[name]) < 1e-9, name


def test_twiss_coupled():
    # analytic: an x-y rotation by φ splits each mode into cos²φ and sin²φ parts
    phi = 0.3
    S = rotation(phi) @ rotation(-0.02) @ sigma0_true() @ rotation(-0.02).T @ rotation(phi).T
    tw = twiss(S)
    c2, s2 = np.cos(phi) ** 2, np.sin(phi) ** 2
    X, Y = np.array([[6, 1], [1, 2 / 6]]), np.array([[3, -1.5], [-1.5, 3.25 / 3]])
    for i, j, B in ((1, 1, c2 * X), (2, 1, s2 * X), (1, 2, s2 * Y), (2, 2, c2 * Y)):
        assert np.allclose(block(tw, i, j), B, rtol=1e-6), (i, j)
    for i, sl in ((1, slice(0, 2)), (2, slice(2, 4))):
        assert np.allclose(tw["eps_1"] * block(tw, i, 1) + tw["eps_2"] * block(tw, i, 2), S[sl, sl], rtol=1e-9)


def test_twiss_mode_order_and_limits():
    S = rotation(-0.02) @ sigma0_true() @ rotation(-0.02).T
    S[:2, :2] *= 1e-3 * EY / EX                                    # x-like mode has the smaller emittance
    tw = twiss(S)
    assert np.isclose(tw["eps_1"], 1e-3 * EY) and np.isclose(tw["eps_2"], EY) and np.isclose(tw["beta11"], 6)
    try:
        twiss(np.diag([1.0, 1.0, 1.0, -1.0]))
        raise AssertionError("no exception for a matrix that is not positive definite")
    except ValueError:
        pass
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tw = twiss(1e-9 * np.diag([2.0, 0.5, 4.0, 0.25]))
    assert len(w) == 1 and np.isclose(tw["beta11"], 2) and np.isclose(tw["beta22"], 4)


def test_constrained_fit():
    S0, mats = sigma0_true(), beamline()
    mom = exact_moments(S0, mats)
    np.testing.assert_allclose(fit_sigma0_constrained(mom, mats).sigma0, S0, rtol=1e-5, atol=1e-5 * np.abs(S0).max())
    rng = np.random.default_rng(7)       # large noise in y until the linear fit is unphysical
    for _ in range(200):
        noisy = mom.assign(syy=mom["syy"] * (1 + rng.normal(0, 0.4, 4)), e_syy=0.4 * mom["syy"])
        lin = fit_sigma0(noisy, mats)
        if not lin.positive_definite:
            con = fit_sigma0_constrained(noisy, mats)
            assert np.all(np.linalg.eigvalsh(con.sigma0) >= -1e-30) and np.all(np.isfinite(con.cov))
            return
    raise AssertionError("no unphysical case generated")


def test_dispersion_fit_and_subtraction():
    rng = np.random.default_rng(4)
    rows = [dict(screen="OTR0X", condition=c, delta=d, x=1e-4 + 0.3 * d + rng.normal(0, 5e-6),
                 y=2e-4 - 0.01 * d + rng.normal(0, 1e-6), sxx=1e-8, sxy=1e-11, syy=1e-10)
            for c, d in enumerate([0, 2.67e-3, -2.67e-3, 0]) for _ in range(20)]
    spots = pd.DataFrame(rows)
    r = fit_dispersion(spots).iloc[0]
    assert abs(r["Dx"] - 0.3) < 3 * r["Dx_err"] and abs(r["Dy"] + 0.01) < 3 * r["Dy_err"]
    nom = nominal_moments(spots, [0, 3])
    out = subtract_dispersion(nom, fit_dispersion(spots), 7.5e-4).iloc[0]
    assert np.isclose(out["sxx"], 1e-8 - 7.5e-4 ** 2 * r["Dx"] ** 2)
    assert np.isclose(out["sxy"], 1e-11 - 7.5e-4 ** 2 * r["Dx"] * r["Dy"])
    assert out["e_sxx"] == nom["e_sxx"].iloc[0]       # errors unchanged
    same = subtract_dispersion(nom, zero_dispersion(["OTR0X"]), 7.5e-4)   # default: unchanged
    pd.testing.assert_frame_equal(same, nom)


D0 = np.array([-21.5e-3, 7.1e-3, -1.4e-3, -6.7e-3])       # Dx, Dx', Dy, Dy' as on 2026-12-09


def dispersion_table(mats, err, noise=None, seed=0):
    """Dispersion at the screens from D0, plus Gaussian noise of `noise` (default: err)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, M in mats.items():
        Dx, Dy = (M @ D0)[[0, 2]] + rng.normal(0, err if noise is None else noise, 2)
        rows.append(dict(screen=s, Dx=Dx, Dx_err=err, Dy=Dy, Dy_err=err))
    return pd.DataFrame(rows)


def test_dispersion_at_reference():
    mats = beamline()
    exact = dispersion_at_reference(dispersion_table(mats, 1e-4, noise=0.0), mats)
    assert exact.weighted and np.allclose(exact.d0, D0, rtol=1e-9, atol=1e-12) and exact.chi2_dof < 1e-12
    assert np.allclose(exact.predicted[["Dx", "Dy"]].to_numpy().ravel(),
                       np.concatenate([(M @ D0)[[0, 2]] for M in mats.values()]))
    pulls = []                                                      # errors: pulls of unit width
    for seed in range(300):
        fit = dispersion_at_reference(dispersion_table(mats, 1e-4, seed=seed), mats)
        pulls.append((fit.d0 - D0) / np.sqrt(np.diag(fit.cov)))
    assert np.all(np.abs(np.std(pulls, axis=0) - 1) < 0.15)
    big = dispersion_at_reference(dispersion_table(mats, 1e-4, noise=1e-3), mats)    # χ²/dof ≈ 100: scaled
    unscaled = np.linalg.inv((np.vstack([M[[0, 2]] for M in mats.values()]) / 1e-4).T
                             @ (np.vstack([M[[0, 2]] for M in mats.values()]) / 1e-4))
    assert big.chi2_dof > 10 and np.allclose(big.cov, unscaled * big.chi2_dof)


def test_dispersion_at_reference_unweighted_and_refusals():
    mats = beamline()
    table = dispersion_table(mats, 1e-4)
    zero = table.assign(Dx_err=0.0, Dy_err=0.0)
    fit = dispersion_at_reference(zero, mats)
    assert not fit.weighted and np.isnan(fit.chi2_dof)
    assert np.allclose(fit.d0, dispersion_at_reference(table, mats).d0)    # equal errors: same solution
    assert np.all(np.diag(fit.cov) > 0)
    for bad, word in ((table.assign(Dx_err=[0, 1e-4, 1e-4, 1e-4]), "all positive"),
                      (table.assign(Dy_err=np.nan), "all positive"),
                      (table.iloc[:1], "do not determine")):
        try:
            dispersion_at_reference(bad, mats)
            raise AssertionError("not refused")
        except ValueError as e:
            assert word in str(e)


def test_nominal_moments_as_notebook():
    """gauss2d: mean and std of the moments; profile1d: (mean σ)² and 2·mean(σ)·std(σ)."""
    sx = np.array([10e-6, 12e-6, 14e-6])
    g = pd.DataFrame(dict(screen="OTR0X", condition=0, delta=0.0, sxx=sx ** 2, sxy=[1e-12, 2e-12, 3e-12], syy=1e-10))
    r = nominal_moments(g, [0]).iloc[0]
    assert np.isclose(r["sxx"], np.mean(sx ** 2)) and np.isclose(r["e_sxx"], np.std(sx ** 2, ddof=1))
    assert np.isclose(r["sxy"], 2e-12) and r["e_syy"] == 0
    r = nominal_moments(g.assign(sxy=np.nan), [0]).iloc[0]
    assert np.isclose(r["sxx"], 12e-6 ** 2) and np.isclose(r["e_sxx"], 2 * 12e-6 * 2e-6) and np.isnan(r["sxy"])


def test_dispersion_fit_needs_two_energies():
    spots = pd.DataFrame(dict(screen="OTR0X", condition=[0, 0, 1, 1], delta=0.0, x=1e-4, y=0.0,
                              sxx=1e-8, sxy=0.0, syy=1e-10))
    try:
        fit_dispersion(spots)
        raise AssertionError("not refused")
    except ValueError as e:
        assert "two different" in str(e)


def test_dispersion_fit_identical_shots():
    """Identical shots per δ (simulation with jitter 0): polyfit on the individual centroids works."""
    spots = pd.DataFrame(dict(screen="OTR0X", condition=np.repeat([0, 1, 2], 10), delta=np.repeat([0.0, 2e-3, -2e-3], 10),
                              x=np.repeat([1e-4, 1e-4 + 0.3 * 2e-3, 1e-4 - 0.3 * 2e-3 + 1e-6], 10), y=0.0,
                              sxx=1e-8, sxy=0.0, syy=1e-10))
    r = fit_dispersion(spots).iloc[0]
    assert np.all(np.isfinite(r[["Dx", "Dx_err", "Dy", "Dy_err"]].astype(float)))
    assert abs(r["Dx"] - 0.3) < 1e-3 and r["Dy"] == 0


def _chain(spots, mats, sd):
    """The evaluation steps as a script or the GUI chains them."""
    moments = subtract_dispersion(nominal_moments(spots, [0]), fit_dispersion(spots), sd)
    fit = fit_sigma0(moments, mats)
    return fit, emittances(fit.sigma0)


def test_evaluation_chain_and_uncertainties():
    """Synthetic shots at 4 screens and 3 energies -> emittances within their errors;
    Monte Carlo errors (from the shot spread) about √n times the bootstrap errors (of the means)."""
    rng = np.random.default_rng(5)
    S0, mats = sigma0_true(), beamline()
    D = {s: (0.2 * (i - 1.5), 0.01 * i) for i, s in enumerate(SCREENS)}
    sd = 7.5e-4
    rows = []
    for c, delta in enumerate([0.0, 2.67e-3, -2.67e-3]):
        for s, M in mats.items():
            S = M @ S0 @ M.T
            Dx, Dy = D[s]
            m = np.array([S[0, 0] + sd ** 2 * Dx * Dx, S[0, 2] + sd ** 2 * Dx * Dy, S[2, 2] + sd ** 2 * Dy * Dy])
            for k in range(20):
                noise = m * rng.normal(0, 0.005, 3)
                noise[1] = rng.normal(0, 0.005) * np.sqrt(m[0] * m[2])
                rows.append(dict(screen=s, condition=c, delta=delta, x=Dx * delta + rng.normal(0, 2e-6),
                                 y=Dy * delta + rng.normal(0, 2e-6), sxx=m[0] + noise[0], sxy=m[1] + noise[1],
                                 syy=m[2] + noise[2]))
    spots = pd.DataFrame(rows)
    fit, eps = _chain(spots, mats, sd)
    mc = monte_carlo(fit, n=4000, rng=1)
    assert mc.loc["eps_1", "frac_invalid"] < 0.01
    for q, true in (("eps_1", EX), ("eps_x", emittances(S0)["eps_x"])):
        assert abs(eps[q] - true) < 4 * mc.loc[q, "err"] / np.sqrt(20), (q, eps[q], true)
    boot = bootstrap(spots, lambda sp: _chain(sp, mats, sd)[1], n=60, rng=2)
    assert 0.3 < boot.loc["eps_1", "err"] * np.sqrt(20) / mc.loc["eps_1", "err"] < 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
