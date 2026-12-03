"""Optics from quadrupole strengths: MAD-X v5.3 via cpymad, no files written."""

import re

import numpy as np

from multi_otr_emittance.optics import transfer_matrices, twiss
from multi_otr_emittance.optics.model import LATTICE

SCREENS = ["OTR0X", "OTR1X", "OTR2X", "OTR3X"]
J4 = np.kron(np.eye(2), [[0, 1], [-1, 0]])


def _design():
    """Design strengths of the lattice (base_k1l_<name> in variables.madx)."""
    text = (LATTICE / "variables.madx").read_text()
    return {n: float(v) for n, v in re.findall(r"^base_k1l_(\w+)\s*=\s*([-+\d.eE]+);", text, re.M)}


def _refuses(k1l, word):
    try:
        twiss(k1l)
    except ValueError as e:
        assert word in str(e)
        return
    raise AssertionError("not refused")


def test_refuses_unknown_names_and_missing_values():
    _refuses({"MQF1X": 1.0}, "not in the lattice")
    _refuses({"QF1X": np.nan}, "no valid strength")


def test_matrices_symplectic_and_propagate_twiss():
    t = twiss(_design())
    mats = transfer_matrices(t, SCREENS)
    ref = t[t["name"] == "mref1x:1"].iloc[0]
    for screen, M in mats.items():
        np.testing.assert_allclose(M.T @ J4 @ M, J4, atol=1e-9)
        row = t[t["name"] == f"{screen.lower()}:1"].iloc[0]
        for p, (i, j) in (("x", (0, 1)), ("y", (2, 3))):    # β(s) = (R11 √β0 − R12 α0/√β0)² + R12²/β0
            b0, a0 = ref[f"bet{p}"], ref[f"alf{p}"]
            r11, r12 = M[i, i], M[i, j]
            np.testing.assert_allclose((r11 * np.sqrt(b0) - r12 * a0 / np.sqrt(b0)) ** 2 + r12 ** 2 / b0,
                                       row[f"bet{p}"], rtol=1e-6)


def test_strengths_are_used_unscaled():
    """MAD-X uses the given k1l as the full magnet's strength; only quads after MREF1X change the matrices."""
    k1l = _design()
    base = transfer_matrices(twiss(k1l), SCREENS)
    up = transfer_matrices(twiss({**k1l, "QF1X": 0.75 * k1l["QF1X"]}), SCREENS)
    t = twiss({**k1l, "QF21X": 0.75 * k1l["QF21X"]})
    down = transfer_matrices(t, SCREENS)
    for s in SCREENS:
        np.testing.assert_allclose(up[s], base[s], atol=1e-12)
    for s in SCREENS[:3]:                                                   # QF21X: between OTR2X and OTR3X
        np.testing.assert_allclose(down[s], base[s], atol=1e-12)
    assert not np.allclose(down["OTR3X"], base["OTR3X"])
    halves = t[t["name"].str.match(r"qf21x_[12]:1")]
    np.testing.assert_allclose(halves["k1l"].sum(), 0.75 * k1l["QF21X"], rtol=1e-12)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
