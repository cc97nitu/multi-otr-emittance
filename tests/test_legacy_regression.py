"""Regression on the notebook data of 2026-06-26 (/tmp/Emittance_ATF2).

- legacy import: binary frames equal the CSV copies, the same frames per
  (intensity, Δf, OTR) as the notebook's all_OTR_20260626.csv
- profile1d gives the notebook's 1D fit results frame by frame
- gauss2d gives the notebook's Σxy sign (orientation convention)
- "2x2d" mode with profile1d reproduces the notebook's 2D emittances at
  0.4e10 (2.08 nm, 98.1 pm) with the v5.3 lattice and the day's settings,
  i.e. with the optics the converter stores (MAD-X via cpymad)

Skipped when the data is missing. Takes about a minute (conversion
of 557 frames). Set MULTI_OTR_LEGACY to another copy of the notebook folder.
"""

import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from multi_otr_emittance.data.legacy import CALIBRATION_UM, convert, read_atf_img
from multi_otr_emittance.emittance import emittances, fit_sigma0, nominal_moments
from multi_otr_emittance.imaging import fit_spots, shot_table
from multi_otr_emittance.optics import transfer_matrices

DATA = Path(os.environ.get("MULTI_OTR_LEGACY", "/tmp/Emittance_ATF2"))
DAY = DATA / "OTR_Measurement_20260626"
WORKERS = os.cpu_count()
_TMP = tempfile.TemporaryDirectory()
_cache = {}


class Skip(Exception):
    pass


def _measurements():
    """{EXT intensity: Measurement}, one converted file per intensity."""
    if not DAY.is_dir():
        raise Skip(f"{DAY} not found")
    if "m" not in _cache:
        files = convert(DAY, _TMP.name, log=lambda *a: None)
        _cache["m"] = {m.conditions()[0].beam_settings["legacy"]["ext_intensity_1e10"]: m for m in files}
    return _cache["m"]


def _notebook():
    """all_OTR_20260626.csv with the intensity, insertion key and frame number of the converted files."""
    nb = pd.read_csv(DATA / "all_OTR_20260626.csv",
                     usecols=["target", "filename", "intensity", "delta_f", "hor_fit", "ver_fit", "cov_xy"])
    for c in ("hor_fit", "ver_fit"):
        nb[c] = nb[c].apply(lambda s: np.array(s.strip("[]").split(), float))
    where = {}                                   # source file -> (insertion key, k)
    for m in _measurements().values():
        for _, text in m.log():
            hit = re.match(r"(\S+) source files: (.*)", text)
            if hit:
                for k, name in enumerate(hit.group(2).split()):
                    where[name] = (hit.group(1), k)
    nb["key"], nb["k"] = zip(*(where[f[:-4]] for f in nb["filename"]))
    return nb


def _spots(estimator):
    """Spot tables of all files with the intensity as a column."""
    if estimator not in _cache:
        _cache[estimator] = pd.concat([shot_table(m).merge(fit_spots(m, estimator, WORKERS), on="shot")
                                       .assign(intensity=i) for i, m in _measurements().items()], ignore_index=True)
    return _cache[estimator]


def _matched(estimator):
    return _notebook().merge(_spots(estimator), on=["intensity", "key", "k"], validate="one_to_one")


# ---------------------------------------------------------------------- tests

def test_binary_frames_equal_csv():
    for day in ("20260312", "20260313", "20260626"):
        folder = DATA / f"OTR_Measurement_{day}" / "mOTR2"
        if not folder.is_dir():
            raise Skip(f"{folder} not found")
        path = sorted(p for p in folder.iterdir() if p.suffix == "")[0]
        a, _ = read_atf_img(path)
        csv = np.loadtxt(path.with_name(path.name + ".csv"), skiprows=8, delimiter=",").reshape(a.shape)
        np.testing.assert_array_equal(a, csv)


def test_import_matches_notebook_selection():
    nb, rows = _notebook(), []
    for intensity, m in _measurements().items():
        cond = {c.index: c for c in m.conditions()}
        rows += [(intensity, cond[i.condition].delta_f_khz, i.screen, sum(f.use for f in i.beam))
                 for i in m.insertions()]
    ours = pd.DataFrame(rows, columns=["I", "df", "screen", "n"]).groupby(["I", "df", "screen"])["n"].sum()
    theirs = nb.assign(screen=nb["target"].str.replace("mOTR", "OTR") + "X").groupby(
        ["intensity", "delta_f", "screen"]).size()
    assert ours.to_dict() == theirs.to_dict()


def test_profile1d_matches_notebook():
    t = _matched("profile1d")
    t = t[t["success"]]
    h = t["screen"].map(lambda s: CALIBRATION_UM[s][0]) * 1e-6
    v = t["screen"].map(lambda s: CALIBRATION_UM[s][1]) * 1e-6
    sx = np.sqrt(t["sxx"]) / h
    sy = np.sqrt(t["syy"]) / v
    nsx = t["hor_fit"].map(lambda f: abs(f[2]))
    nsy = t["ver_fit"].map(lambda f: abs(f[2]))
    same = np.isclose(sx, nsx, rtol=1e-6) & np.isclose(sy, nsy, rtol=1e-6) & \
        np.isclose(t["x"] / h, t["hor_fit"].map(lambda f: f[1]), rtol=1e-6)
    # the notebook re-used the previous frame's fit when one failed; those differ
    assert same.mean() > 0.97, same.mean()


def test_gauss2d_sxy_sign_matches_notebook():
    t = _matched("gauss2d")
    t = t[t["success"] & (t["cov_xy"] != -1)]
    agree = np.sign(t["sxy"]) == np.sign(t["cov_xy"])
    assert agree.mean() > 0.97, agree.mean()


def test_2d_emittance_reproduces_notebook():
    """With the notebook's conventions the library gives the notebook's numbers.

    Notebook conventions: one calibration averaged over the OTRs, (mean σ)² per
    OTR, unweighted least squares, no dispersion subtraction. The library differs
    only in the calibration (one per OTR).
    """
    m = _measurements()[0.4]
    nominal = [m.condition(0.0).index]
    mats = transfer_matrices(m.optics(nominal[0])[1], list(CALIBRATION_UM))
    sp = _spots("profile1d")
    sp = sp[sp["success"] & sp["use"] & (sp["intensity"] == 0.4)]
    nom = sp[sp["condition"].isin(nominal)]
    ch = np.mean([c[0] for c in CALIBRATION_UM.values()]) * 1e-6
    cv = np.mean([c[1] for c in CALIBRATION_UM.values()]) * 1e-6
    rows = []
    for screen, g in nom.groupby("screen"):
        h, v = (c * 1e-6 for c in CALIBRATION_UM[screen])
        row = dict(screen=screen, sxx=(np.sqrt(g["sxx"]) / h * ch).mean() ** 2, sxy=np.nan,
                   syy=(np.sqrt(g["syy"]) / v * cv).mean() ** 2)
        row.update(e_sxx=0.0, e_sxy=np.nan, e_syy=0.0)
        rows.append(row)
    inv = emittances(fit_sigma0(pd.DataFrame(rows), mats, "2x2d").sigma0)
    print(f"    notebook conventions: eps_x = {inv['eps_x'] * 1e9:.3f} nm, eps_y = {inv['eps_y'] * 1e12:.1f} pm "
          f"(notebook 2.08 nm, 98.1 pm)")
    np.testing.assert_allclose(inv["eps_x"], 2.08e-9, rtol=0.015)
    np.testing.assert_allclose(inv["eps_y"], 98.1e-12, rtol=0.015)

    # the library chain: per-OTR calibration
    fit = fit_sigma0(nominal_moments(nom, nominal), mats, "2x2d")
    inv = emittances(fit.sigma0)
    print(f"    library 2x2d:         eps_x = {inv['eps_x'] * 1e9:.3f} nm, eps_y = {inv['eps_y'] * 1e12:.1f} pm")
    assert 0.8 < inv["eps_x"] / 2.08e-9 < 1.2 and 0.8 < inv["eps_y"] / 98.1e-12 < 1.2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok", name)
            except Skip as e:
                print("skipped", name, "-", e)
