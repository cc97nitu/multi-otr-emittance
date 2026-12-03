"""The measurement file: one HDF5 file per run, also the export format.

Layout (format_version 1)::

    /                                attrs: RunInfo fields
    /conditions/<cc>/                attrs: Condition fields
    /optics/<cc>/quadrupoles         read-back strengths with condition cc (name, k1l)
    /optics/<cc>/twiss               MAD-X twiss table for them (optics.twiss)
    /insertions/<cc>_<screen>_<nn>/  attrs: screen, calibration, condition
        background, beam             (n, ny, nx) uint16 images
        background_time, beam_time   (n,) readout times [Unix s]
        background_charge, beam_charge  (n, n_ict) charges (RunInfo.ict_names)
        background_use, beam_use     (n,) bool, Frame.use
    /log                             (time, text) rows
    /analysis/<name>/                one dataset per column, attrs: settings

Every call opens and closes the file, so a crash loses at most the insertion in
progress; a process-wide lock serialises the calls of different threads. Data
already written is never changed, except the use flags and /analysis.
"""

import json
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .. import __version__
from .model import FORMAT_VERSION, Condition, Frame, Insertion, RunInfo, now_iso

DATA_ROOT = Path.home() / "CERN-Flight_Simulator-Data" / "MultiOTR"

_STR = h5py.string_dtype()
_LOCK = threading.RLock()
_LOG = np.dtype([("time", _STR), ("text", _STR)])


def default_path(is_simulation, root=DATA_ROOT):
    """New file name MultiOTR_<real|sim>_<YYYYmmdd_HHMMSS>.h5 in root."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(root) / f"MultiOTR_{'sim' if is_simulation else 'real'}_{stamp}.h5"


def _json(obj):
    return json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def _str(v):
    return v.decode() if isinstance(v, bytes) else str(v)


class Measurement:
    """Access to one measurement file; use create() or open()."""

    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def create(cls, path, run_info: RunInfo):
        """Create a new file; refuses to overwrite an existing one."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        run_info.app_version = __version__
        with h5py.File(path, "x") as f:
            for name, value in vars(run_info).items():
                f.attrs[name] = _json(value) if isinstance(value, (dict, list)) else value
            for group in ("conditions", "optics", "insertions"):
                f.create_group(group)
            f.create_dataset("log", shape=(0,), maxshape=(None,), dtype=_LOG, chunks=True)
        return cls(path)

    @classmethod
    def open(cls, path):
        """Open an existing file for reading and appending."""
        with h5py.File(path, "r") as f:
            version = int(f.attrs.get("format_version", -1))
        if not 1 <= version <= FORMAT_VERSION:
            raise ValueError(f"{path}: format_version {version}, this code reads 1..{FORMAT_VERSION}")
        return cls(path)

    @contextmanager
    def _file(self, mode="r"):
        with _LOCK, h5py.File(self.path, mode) as f:
            yield f

    @property
    def run_info(self) -> RunInfo:
        with self._file() as f:
            a = dict(f.attrs)
        kwargs = {k: (a[k].item() if isinstance(a[k], np.generic) else a[k])
                  for k in RunInfo.__dataclass_fields__ if k in a}
        kwargs["orientation"] = {k: tuple(v) for k, v in json.loads(kwargs["orientation"]).items()}
        kwargs["ict_names"] = json.loads(kwargs["ict_names"])
        return RunInfo(**kwargs)

    # ---------------------------------------------------------------- conditions

    def add_condition(self, delta_f_khz, label="", beam_settings=None, time=None) -> Condition:
        """Append a condition; its index is the next free number. A run has one condition
        per Δf: an existing Δf raises ValueError (see condition())."""
        c = Condition(float(delta_f_khz), label, time or now_iso(), beam_settings or {})
        if self.condition(c.delta_f_khz) is not None:
            raise ValueError(f"condition with Δf = {c.delta_f_khz} kHz exists already")
        with self._file("a") as f:
            c.index = len(f["conditions"])
            g = f["conditions"].create_group(f"{c.index:03d}")
            g.attrs.update(index=c.index, delta_f_khz=c.delta_f_khz, label=c.label, time=c.time,
                           beam_settings=_json(c.beam_settings))
        return c

    def conditions(self) -> list[Condition]:
        with self._file() as f:
            return [Condition(float(a["delta_f_khz"]), str(a["label"]), str(a["time"]),
                              json.loads(a["beam_settings"]), int(a["index"]))
                    for a in (f["conditions"][n].attrs for n in sorted(f["conditions"]))]

    def condition(self, delta_f_khz) -> Condition | None:
        """The condition with this Δf (to 1 Hz), or None."""
        return next((c for c in self.conditions() if abs(c.delta_f_khz - float(delta_f_khz)) < 1e-6), None)

    # ---------------------------------------------------------------- optics

    def add_optics(self, condition, k1l: dict, twiss: pd.DataFrame):
        """Store the read-back quadrupole strengths {name: k1l [1/m]} and the twiss table with a condition."""
        with self._file("a") as f:
            g = f.require_group("optics").create_group(f"{_index(condition):03d}")
            _write_table(g.create_group("quadrupoles"), pd.DataFrame({"name": list(k1l), "k1l": list(k1l.values())}))
            _write_table(g.create_group("twiss"), twiss)

    def optics(self, condition):
        """(k1l dict, twiss table) stored with a condition; KeyError if there are none."""
        with self._file() as f:
            g = f["optics"][f"{_index(condition):03d}"]
            q = _read_table(g["quadrupoles"])
            return dict(zip(q["name"], q["k1l"])), _read_table(g["twiss"])

    # ---------------------------------------------------------------- insertions

    def add_insertion(self, condition, ins: Insertion) -> str:
        """Append an insertion with its frames to a condition; returns its key."""
        cc = _index(condition)
        with self._file("a") as f:
            if f"{cc:03d}" not in f["conditions"]:
                raise KeyError(f"no condition {cc}")
            prefix = f"{cc:03d}_{ins.screen}_"
            ins.key = f"{prefix}{sum(k.startswith(prefix) for k in f['insertions']):02d}"
            ins.condition = cc
            g = f["insertions"].create_group(ins.key)
            g.attrs.update(screen=ins.screen, h_um_per_px=ins.h_um_per_px,
                           v_um_per_px=ins.v_um_per_px, condition=cc)
            for kind in ("background", "beam"):
                frames = getattr(ins, kind)
                _write_images(g, kind, frames)
                g.create_dataset(f"{kind}_time", data=np.array([fr.time for fr in frames], float))
                charge = [np.asarray(fr.charge, float) for fr in frames]
                g.create_dataset(f"{kind}_charge", data=np.array(charge) if frames else np.zeros((0, 0)))
                g.create_dataset(f"{kind}_use", data=np.array([fr.use for fr in frames], bool))
        return ins.key

    def insertions(self) -> list[Insertion]:
        """All insertions with frame times, charges and use flags, without images (see images())."""
        out = []
        with self._file() as f:
            for key in sorted(f["insertions"]):
                g = f["insertions"][key]
                a = g.attrs
                ins = Insertion(str(a["screen"]), float(a["h_um_per_px"]), float(a["v_um_per_px"]),
                                condition=int(a["condition"]), key=key)
                for kind in ("background", "beam"):
                    setattr(ins, kind, [Frame(float(t), None, c, bool(u)) for t, c, u in
                                        zip(g[f"{kind}_time"][()], g[f"{kind}_charge"][()], g[f"{kind}_use"][()])])
                out.append(ins)
        return out

    def set_use(self, key, kind, indices, use: bool):
        """Set Frame.use of frames indices (list) of one insertion; kind "beam" or "background"."""
        with self._file("a") as f:
            ds = f["insertions"][key][f"{kind}_use"]
            flags = ds[()]
            flags[list(indices)] = bool(use)
            ds[...] = flags

    def images(self, key, kind="beam") -> np.ndarray:
        """Images of one insertion, (n, ny, nx)."""
        with self._file() as f:
            return f["insertions"][key][kind][()]

    # ---------------------------------------------------------------- log

    def add_log(self, text, time=None):
        with self._file("a") as f:
            ds = f["log"]
            ds.resize((ds.shape[0] + 1,))
            ds[-1] = (time or now_iso(), text)

    def log(self) -> list[tuple[str, str]]:
        with self._file() as f:
            return [(_str(r["time"]), _str(r["text"])) for r in f["log"][()]]

    # ---------------------------------------------------------------- analysis results

    def write_analysis(self, name, table: pd.DataFrame, settings=None):
        """Store a result table as /analysis/<name>, replacing an older one of that name."""
        with self._file("a") as f:
            root = f.require_group("analysis")
            if name in root:
                del root[name]
            g = root.create_group(name)
            g.attrs["settings"] = _json(settings or {})
            _write_table(g, table)

    def read_analysis(self, name):
        """(table, settings) stored by write_analysis."""
        with self._file() as f:
            g = f["analysis"][name]
            return _read_table(g), json.loads(g.attrs["settings"])

    def analysis_names(self):
        with self._file() as f:
            return sorted(f["analysis"]) if "analysis" in f else []


# -------------------------------------------------------------------- helpers

def _index(condition):
    return condition.index if isinstance(condition, Condition) else int(condition)


def _write_images(group, kind, frames):
    if not frames:
        group.create_dataset(kind, shape=(0, 0, 0), dtype="u2")
        return
    stack = np.stack([np.asarray(fr.image) for fr in frames])
    if stack.min() < 0 or stack.max() > np.iinfo(np.uint16).max:
        raise ValueError(f"{kind} images outside the uint16 range")
    group.create_dataset(kind, data=stack.astype(np.uint16), chunks=(1,) + stack.shape[1:],
                         compression="gzip", compression_opts=4, shuffle=True)


def _write_table(group, table):
    """DataFrame -> one dataset per column, column order in attrs."""
    group.attrs["columns"] = _json([str(c) for c in table.columns])
    for col in table.columns:
        v = table[col].to_numpy()
        group.create_dataset(str(col), data=v.astype(_STR) if v.dtype.kind in "OUS" else v)


def _read_table(group):
    cols = json.loads(group.attrs["columns"])
    return pd.DataFrame({c: group[c].asstr()[()] if group[c].dtype.kind == "O" else group[c][()] for c in cols},
                        columns=cols)
