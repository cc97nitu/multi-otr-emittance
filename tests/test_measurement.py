"""Measurement file: write/read round trip, appending, format version."""

import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from multi_otr_emittance.data import Frame, Insertion, Measurement, RunInfo, delta_from_delta_f

RNG = np.random.default_rng(1)


def _insertion(screen, n_bg=2, n_beam=3):
    image = lambda: RNG.integers(0, 4096, (12, 16), dtype=np.uint16)
    return Insertion(screen, 1.7, 1.6,
                     background=[Frame(1000.0 + k, image(), np.array([0.4, 0.38])) for k in range(n_bg)],
                     beam=[Frame(2000.0 + k, image(), np.array([0.4, 0.38]) + k, use=k != 1)
                           for k in range(n_beam)])


def _new(tmp):
    return Measurement.create(Path(tmp) / "run.h5", RunInfo("ATF2_Ext_RFT", True, {"OTR0X": (1, -1)},
                                                            ["ICT1X", "ICTDUMP"]))


def test_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        m = _new(tmp)
        c0 = m.add_condition(0.0, label="nominal", beam_settings={"energy": {"ramp_control": 0.0}})
        m.add_condition(4.0)
        twiss = pd.DataFrame({"name": ["mref1x:1", "otr0x:1"], "s": [1.0, 2.5], "re11": [1.0, -0.5]})
        m.add_optics(c0, {"QF1X": 1.07, "QD2X": -0.94}, twiss)
        ins = _insertion("OTR0X")
        assert m.add_insertion(c0, ins) == "000_OTR0X_00"
        m.add_log("hello")

        m = Measurement.open(m.path)
        info = m.run_info
        assert info.is_simulation and info.orientation == {"OTR0X": (1, -1)}
        assert info.ict_names == ["ICT1X", "ICTDUMP"] and info.app_version
        conds = m.conditions()
        assert [c.index for c in conds] == [0, 1] and conds[1].delta_f_khz == 4.0
        assert conds[0].beam_settings == {"energy": {"ramp_control": 0.0}}
        (back,) = m.insertions()
        assert len(back.beam) == 3 and len(back.background) == 2 and back.h_um_per_px == 1.7
        assert [f.use for f in back.beam] == [True, False, True] and back.beam[2].time == 2002.0
        assert all(f.use for f in back.background)
        np.testing.assert_array_equal(back.beam[2].charge, [2.4, 2.38])
        np.testing.assert_array_equal(m.images(back.key), np.stack([f.image for f in ins.beam]))
        np.testing.assert_array_equal(m.images(back.key, "background"), np.stack([f.image for f in ins.background]))
        k1l, tw = m.optics(c0)
        assert k1l == {"QF1X": 1.07, "QD2X": -0.94}
        pd.testing.assert_frame_equal(tw, twiss, check_dtype=False)
        assert m.log()[0][1] == "hello"


def test_use_flags_and_unique_delta_f():
    with tempfile.TemporaryDirectory() as tmp:
        m = _new(tmp)
        c = m.add_condition(4.0)
        key = m.add_insertion(c, _insertion("OTR0X"))
        m.set_use(key, "beam", [0, 2], False)
        m.set_use(key, "beam", [1], True)
        m.set_use(key, "background", [1], False)
        (ins,) = m.insertions()
        assert [f.use for f in ins.beam] == [False, True, False] and [f.use for f in ins.background] == [True, False]
        assert m.condition(4.0).index == 0 and m.condition(0.0) is None
        try:
            m.add_condition(4.0)
            raise AssertionError("duplicate Δf accepted")
        except ValueError:
            pass


def test_append_and_numbering():
    with tempfile.TemporaryDirectory() as tmp:
        m = _new(tmp)
        c = m.add_condition(0.0)
        m.add_insertion(c, _insertion("OTR0X"))
        m.add_insertion(c, _insertion("OTR0X", n_beam=1))
        m = Measurement.open(m.path)                 # later session
        c2 = m.add_condition(4.0)
        m.add_insertion(c2, _insertion("OTR1X", n_bg=0))
        assert [i.key for i in m.insertions()] == ["000_OTR0X_00", "000_OTR0X_01", "001_OTR1X_00"]
        assert m.images("001_OTR1X_00", "background").shape[0] == 0


def test_refuse_overwrite_and_newer_version():
    with tempfile.TemporaryDirectory() as tmp:
        m = _new(tmp)
        for action, error in ((lambda: _new(tmp), FileExistsError), (lambda: Measurement.open(m.path), ValueError)):
            with h5py.File(m.path, "a") as f:
                f.attrs["format_version"] = 99
            try:
                action()
                raise AssertionError("not refused")
            except error:
                pass


def test_analysis_tables():
    with tempfile.TemporaryDirectory() as tmp:
        m = _new(tmp)
        df = pd.DataFrame({"shot": ["a/0", "a/1"], "x": [1.0, 2.0], "success": [True, False]})
        m.write_analysis("spots_test", df, {"k": 4})
        m.write_analysis("spots_test", df, {"k": 5})       # replaced
        back, settings = m.read_analysis("spots_test")
        assert settings == {"k": 5} and list(back["shot"]) == ["a/0", "a/1"]
        assert back["success"].dtype == bool and m.analysis_names() == ["spots_test"]


def test_delta_from_delta_f():
    assert np.isclose(delta_from_delta_f(1.0), -1 / (714e3 * 2.1e-3))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
