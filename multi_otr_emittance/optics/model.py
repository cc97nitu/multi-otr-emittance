"""ATF2 extraction-line optics from quadrupole strengths, MAD-X (cpymad) with lattice v5.3.

The lattice files are read in the order variables, elements_patched, variables
(again, only to silence the warnings of elements_patched), field errors of the
final doublet. The magnet settings that used to come from a settings file are
the read-back quadrupole strengths, given to MAD-X with madx.input(). No file
is written.

Strengths are the full magnet's integrated k1l [1/m], the lattice's convention
(each half-quad K1 := k1l / 2 / L_half) and the interfaces' readback. They are
used as read back: the interfaces' quadrupole_scaling_factor belongs to their
QUADRUPOLE_SCALING energy-change method, which sets the magnets themselves, so
any scaling is already in the readback and never applied here.
"""

from pathlib import Path

import numpy as np
import pandas as pd

LATTICE = Path(__file__).resolve().parents[2] / "ATF2_Lattice_v5.3"
FILES = ("variables.madx", "elements_patched.madx", "variables.madx", "field_errors_new_final_doublet.madx")
SEQUENCE = "ATF2"
ENERGY_GEV = 1.282
INITIAL = dict(betx=6.848560987, alfx=1.108024744, bety=2.935758992, alfy=-1.907222942,
               dx=4.94e-08, dpx=-6.3e-09)          # at the start of the sequence (variables.madx)
REFERENCE = "MREF1X"

COLUMNS = (["name", "keyword", "s", "l", "k1l", "betx", "alfx", "mux", "bety", "alfy", "muy", "dx", "dpx", "dy", "dpy"]
           + [f"re{i}{j}" for i in range(1, 7) for j in range(1, 7)])


def twiss(k1l: dict) -> pd.DataFrame:
    """Twiss table (with the 6×6 R matrices from the start) of the sequence for the given strengths.

    k1l: {quadrupole name: integrated strength [1/m]}; names as the interfaces
    give them (QF1X, QM16FF, ...). Unknown names and non-finite values raise
    ValueError rather than leaving a design value in place.
    """
    from cpymad.madx import Madx

    bad = [n for n, v in k1l.items() if not np.isfinite(v)]
    if bad:
        raise ValueError(f"no valid strength for {bad}")
    mad = Madx(stdout=False)
    try:
        mad.option(echo=False, info=False, warn=False)
        for name in FILES:
            mad.call(str(LATTICE / name))
        unknown = [n for n in k1l if f"k1l_{n}".lower() not in mad.globals]
        if unknown:
            raise ValueError(f"quadrupoles not in the lattice: {unknown}")
        mad.input("".join(f"k1l_{n} = {float(v)!r};\n" for n, v in k1l.items()))
        mad.beam(particle="electron", energy=ENERGY_GEV)
        mad.use(sequence=SEQUENCE)
        t = mad.twiss(sequence=SEQUENCE, rmatrix=True, **INITIAL)
        return pd.DataFrame({c: (np.array(t[c], dtype=str) if c in ("name", "keyword") else np.array(t[c]))
                             for c in COLUMNS})
    finally:
        mad.quit()


def transfer_matrices(table: pd.DataFrame, screens, reference=REFERENCE) -> dict:
    """{screen: 4×4 transfer matrix from the reference point} from a twiss() table."""
    names = list(table["name"])

    def R(element):
        row = table.iloc[names.index(f"{element.lower()}:1")]
        return np.array([[row[f"re{i}{j}"] for j in range(1, 5)] for i in range(1, 5)])

    R0 = np.linalg.inv(R(reference))
    return {s: R(s) @ R0 for s in screens}
