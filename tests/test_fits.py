"""Spot fits on synthetic images: recovery of the covariance, orientation, failures; shot selection."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from multi_otr_emittance.acquisition.adapter import orient
from multi_otr_emittance.data import Frame, Insertion, Measurement, RunInfo
from multi_otr_emittance.imaging import correct_rotation, fit_spots, gauss2d, profile1d, select_shots, shot_table
from multi_otr_emittance.imaging.analyse import _saturated_in_spot

H, V = 1.7e-6, 1.6e-6          # m per pixel
SHAPE = (240, 320)
C = np.array([[400.0, 60.0], [60.0, 49.0]])          # [px²]: σx = 20, σy = 7, ρ = 0.43
TRUE = np.array([C[0, 0] * H * H, C[0, 1] * H * V, C[1, 1] * V * V])


def spot(amp=1500.0, noise=10.0, seed=0, hot=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(float)
    d = np.stack([xx - 160.0, yy - 110.0], -1)
    img = amp * np.exp(-np.einsum("...i,ij,...j->...", d, np.linalg.inv(C), d) / 2) + 100 + rng.normal(0, noise, SHAPE)
    for _ in range(hot):
        img[rng.integers(SHAPE[0]), rng.integers(SHAPE[1])] = 4095
    return img


def moments(r):
    return np.array([r["sxx"], r["sxy"], r["syy"]])


def test_gauss2d_recovers_covariance_with_hot_pixels():
    for seed in range(4):
        r = gauss2d(spot(seed=seed, hot=20), H, V)
        assert r["success"], r["message"]
        np.testing.assert_allclose(moments(r), TRUE, rtol=0.01)
        assert abs(r["x"] / H - 160) < 0.2 and abs(r["y"] / V - 110) < 0.2


def test_profile1d():
    r = profile1d(spot(noise=2.0), H, V)
    assert r["success"] and np.isnan(r["sxy"])
    np.testing.assert_allclose([r["sxx"], r["syy"]], TRUE[[0, 2]], rtol=0.02)


def test_orientation_flips_only_sxy():
    img = spot(noise=2.0)
    a = moments(gauss2d(img, H, V))
    # flipping moves the integer fit box by up to one pixel, hence rtol 1e-4
    for signs, sign in (((-1, 1), -1), ((1, -1), -1), ((-1, -1), 1)):
        np.testing.assert_allclose(moments(gauss2d(orient(img, signs), H, V)), a * [1, sign, 1], rtol=1e-4)


def test_failure_gives_nan():
    for img in (np.zeros(SHAPE), np.random.default_rng(5).normal(100, 10, SHAPE)):
        for est in (gauss2d, profile1d):
            r = est(img, H, V)
            assert not r["success"] and np.isnan(r["sxx"]), (est.__name__, r)


def test_saturation_fraction_within_one_sigma():
    raw = np.zeros(SHAPE)
    res = dict(success=True, x=160 * H, y=110 * V, sxx=(20 * H) ** 2, syy=(7 * V) ** 2)
    raw[0, 0] = 4095                                   # hot pixel far away: ignored
    assert _saturated_in_spot(raw, res, H, V) == 0
    raw[108:113, 150:171] = 4095                       # 105 of 41·15 pixels in ±1σ
    assert np.isclose(_saturated_in_spot(raw, res, H, V), 105 / (41 * 15))


def test_select_shots():
    spots = pd.DataFrame(dict(shot=["a", "b", "c", "d"], success=[True, False, True, True],
                              use=[True, True, False, True], frac_saturated=[0.05, 0, 0, 0.2]))
    sel = select_shots(spots)
    assert list(sel["reason"]) == ["", "fit failed", "not used", "saturated"]
    assert list(sel["selected"]) == [True, False, False, False]


def test_shot_table_and_incremental_fits():
    """Fits are stored and extended by new insertions; unused background frames are left out;
    use flags come fresh from the file."""
    with tempfile.TemporaryDirectory() as tmp:
        m = Measurement.create(Path(tmp) / "run.h5", RunInfo("test", True, {}, ["ICT1X"]))
        c = m.add_condition(0.0)
        bg = [Frame(0.0, np.full(SHAPE, 100, np.uint16), [0.0]), Frame(1.0, np.full(SHAPE, 4000, np.uint16), [0.0], use=False)]
        beam = [Frame(2.0 + k, np.clip(spot(seed=k), 0, 4095).astype(np.uint16), [0.4 + k]) for k in range(2)]
        m.add_insertion(c, Insertion("OTR0X", H * 1e6, V * 1e6, bg, beam))
        first = fit_spots(m, "gauss2d")
        assert len(first) == 2 and first["success"].all()
        np.testing.assert_allclose(first["sxx"], TRUE[0], rtol=0.03)       # bad background frame not used
        m.add_insertion(m.add_condition(4.0), Insertion("OTR1X", H * 1e6, V * 1e6, [], beam[:1]))
        both = fit_spots(m, "gauss2d")
        assert len(both) == 3 and both["shot"].iloc[:2].tolist() == first["shot"].tolist()
        m.set_use("000_OTR0X_00", "beam", [1], False)
        spots = shot_table(m).merge(both, on="shot")
        assert spots["use"].tolist() == [True, False, True] and spots["charge_ICT1X"].tolist() == [0.4, 1.4, 0.4]
        assert spots["delta_f_khz"].tolist() == [0.0, 0.0, 4.0]
        assert select_shots(spots)["selected"].tolist() == [True, False, True]


def test_correct_rotation():
    th = 0.035
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])      # image = R·beam
    S, r = np.array([[900.0, 20.0], [20.0, 60.0]]), np.array([300.0, 100.0])
    T, q = R @ S @ R.T, R @ r
    spots = pd.DataFrame(dict(screen=["OTR3X", "OTR0X", "OTR3X"], x=q[0], y=q[1], sxx=T[0, 0],
                              sxy=[T[0, 1], T[0, 1], np.nan], syy=T[1, 1]))
    out = correct_rotation(spots, {"OTR3X": th, "OTR0X": 0.0})
    cols = ["x", "y", "sxx", "sxy", "syy"]
    np.testing.assert_allclose(out.loc[0, cols].to_numpy(float), [*r, S[0, 0], S[0, 1], S[1, 1]])
    pd.testing.assert_series_equal(out.loc[1], spots.loc[1])
    np.testing.assert_allclose(out.loc[2, ["x", "y"]].to_numpy(float), r)    # profile1d: centroids only
    assert out.loc[2, ["sxx", "sxy", "syy"]].isna().all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
