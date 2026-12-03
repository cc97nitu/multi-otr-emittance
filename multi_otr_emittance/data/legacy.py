"""One-off converter: notebook OTR data (/tmp/Emittance_ATF2) -> measurement file.

Nothing else in the package knows the old format. Usage::

    python -m multi_otr_emittance.data.legacy OTR_Measurement_20260626 out_dir

Old layout: <day>/mOTR<n>/mOTR<n>-<YYYYmmdd>-<HHMMSS>[-<i>] (binary ATF-IMG: 128-byte
header + int32 [y][x]) with a .csv copy, hand-excluded frames in
<day>/Excluded_OTR_Profiles/, notes in <day>/Notes.txt.

- Conditions come from the time windows below, copied from augment() in the
  OTR_Profiles_*.ipynb notebooks; frames outside the windows are not imported.
  One file per EXT intensity (a different intensity is a new run), one
  condition per Δf in it (windows with the same intensity and Δf are merged).
- Insertions are rebuilt from gaps in the frame times within (condition, screen).
- Hand-excluded frames are imported with use=False.
- The source file names of each insertion (in frame order) are written to the log.
- No background frames and no charges exist for the old data.
- Quadrupole strengths come from <day>/settings_converted.madx (June only) and
  are stored with every condition together with their twiss table.
"""

import re
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..acquisition.adapter import ORIENTATION, orient
from .measurement import Measurement
from ..optics import twiss
from .model import Frame, Insertion, RunInfo

JST = timezone(timedelta(hours=9))

# Pixel calibration per OTR [µm/px], from OTR_Profiles_0626.ipynb (CONV_H_a, CONV_V_a).
# The March notebooks used one value for all OTRs (that of OTR2X).
CALIBRATION_UM = {
    "OTR0X": (1.7713, 1.7523),
    "OTR1X": (1.7020, 1.6653),
    "OTR2X": (1.7436, 1.7257),
    "OTR3X": (1.7360, 1.7371),
}

# Time windows per day: (start, end, EXT intensity [1e10], Δf [kHz]), local time (JST).
# Gaps between windows were discarded in the notebooks (comments give the reason).
WINDOWS = {
    "20260312": [
        ("18:47", "19:01", 0.4, 0),
        ("19:01", "19:04:25", 0.4, 4),
        ("19:04:25", "23:59:59", 0.4, -4),
    ],
    "20260313": [            # before 21:18: OTR gain setup
        ("21:18", "21:30", 0.62, 0),
        ("21:30", "21:38", 0.29, 0),
        ("21:38", "21:48", 0.1, 0),
        ("21:48", "21:56", 0.38, 0),
        ("21:56", "22:04", 0.45, 0),
        ("22:04", "22:11", 0.38, 0),
        ("22:11", "22:17", 0.38, 4),
        ("22:17", "22:26", 0.38, -4),
        ("22:26", "23:59:59", 0.38, -8),
    ],
    "20260626": [
        ("18:13", "18:22", 0.4, 0),
        # 18:22-18:37 ATF2 orbit feedback interfering -> discarded
        ("18:37", "18:40", 0.4, -6),
        ("18:40", "18:43", 0.4, 4),
        ("18:43", "18:45", 0.4, -4),
        ("18:45", "18:50", 0.4, 2),
        # 18:50-19:27 no record in logbook -> discarded
        ("19:27", "19:44", 0.5, 0),
        ("19:44", "19:47", 0.5, 4),
        ("19:47", "19:50", 0.5, -6),
        ("19:50", "23:59:59", 0.5, -3),
    ],
}

INSERTION_GAP_S = 60.0       # a larger gap between frames of one screen starts a new insertion

_NAME = re.compile(r"^mOTR(\d)-(\d{8})-(\d{6})(?:-(\d+))?$")


def read_atf_img(path):
    """(image int32 [y, x], unix time) of one old frame; the .csv copy if the binary is missing."""
    path = Path(path)
    if path.exists():
        raw = path.read_bytes()
        magic, _, width, height = struct.unpack_from("<8s3i", raw, 0)
        if not magic.startswith(b"ATF-IMG"):
            raise ValueError(f"{path}: not an ATF-IMG file")
        image = np.frombuffer(raw, dtype="<i4", offset=128, count=width * height)
        return image.reshape(height, width), float(struct.unpack_from("<q", raw, 56)[0])
    csv = path.with_name(path.name + ".csv")
    with open(csv) as f:
        f.readline()
        fields = f.readline().strip().split(",")
    image = np.loadtxt(csv, skiprows=8, delimiter=",", dtype=np.int64)
    return image.reshape(int(fields[3]), int(fields[2])), float(fields[10])


def _scan(day_dir):
    """All frames of a day: dicts with screen, path, local time, index, excluded."""
    folders = [(p, False) for p in sorted(day_dir.glob("mOTR?"))] + [(day_dir / "Excluded_OTR_Profiles", True)]
    frames = []
    for folder, excluded in folders:
        if not folder.is_dir():
            continue
        for name in sorted({p.name.removesuffix(".csv") for p in folder.iterdir()}):
            m = _NAME.match(name)
            if m:
                frames.append(dict(screen=f"OTR{m.group(1)}X", path=folder / name, excluded=excluded,
                                   local=datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S"),
                                   index=int(m.group(4) or 0)))
    return frames


def _clock(date, hms):
    return date + timedelta(**dict(zip(("hours", "minutes", "seconds"), map(int, hms.split(":")))))


def _settings_k1l(path):
    """{name: k1l} from a MAD-X settings file of k1l_<name> = value; lines.

    QM6R and QM7R are damping-ring magnets with fixed K1 in the v5.3 lattice
    (QM6RX, QM7RX) and are dropped.
    """
    pairs = re.findall(r"^k1l_(\w+)\s*=\s*([-+\d.eE]+)\s*;", Path(path).read_text(), re.M)
    return {n: float(v) for n, v in pairs if n not in ("QM6R", "QM7R")}


def convert(day_dir, out_dir, log=print):
    """Convert one measurement day into new files <day>_I<intensity>e10.h5 in out_dir,
    one per EXT intensity; returns the Measurements."""
    day_dir = Path(day_dir)
    day = re.search(r"(\d{8})", day_dir.name).group(1)
    date = datetime.strptime(day, "%Y%m%d")
    windows = [(_clock(date, a), _clock(date, b), i, df, f"{a}-{b}") for a, b, i, df in WINDOWS[day]]
    frames = _scan(day_dir)
    for fr in frames:
        fr["window"] = next((n for n, w in enumerate(windows) if w[0] <= fr["local"] < w[1]), None)
    used = sorted((fr for fr in frames if fr["window"] is not None), key=lambda fr: (fr["local"], fr["index"]))
    log(f"{day}: {len(frames)} frames found, {len(used)} inside the measurement windows")

    jst = lambda t: t.replace(tzinfo=JST).isoformat()
    notes = (day_dir / "Notes.txt").read_text() if (day_dir / "Notes.txt").exists() else None
    settings = day_dir / "settings_converted.madx"
    k1l = _settings_k1l(settings) if settings.exists() else None
    table = twiss(k1l) if k1l else None

    out = []
    for intensity in dict.fromkeys(w[2] for w in windows):
        frames_i = [fr for fr in used if windows[fr["window"]][2] == intensity]
        if not frames_i:
            continue
        path = Path(out_dir) / f"{day}_I{intensity}e10.h5"
        m = Measurement.create(path, RunInfo(
            interface="legacy ATF-IMG", is_simulation=False, start_time=jst(frames_i[0]["local"]),
            orientation={s: ORIENTATION[s] for s in CALIBRATION_UM}, ict_names=[],
            comment=f"converted from {day_dir} (EXT intensity {intensity}e10) by multi_otr_emittance.data.legacy"))
        if notes:
            m.add_log(notes, time=jst(frames_i[0]["local"]))
        log(f"{path.name}:")
        for delta_f in dict.fromkeys(windows[fr["window"]][3] for fr in frames_i):
            frames_c = [fr for fr in frames_i if windows[fr["window"]][3] == delta_f]
            spans = ", ".join(dict.fromkeys(windows[fr["window"]][4] for fr in frames_c))
            cond = m.add_condition(delta_f, label=spans, time=jst(frames_c[0]["local"]),
                                   beam_settings={"legacy": {"ext_intensity_1e10": intensity}})
            if k1l:
                m.add_optics(cond, k1l, table)
            for screen in sorted({fr["screen"] for fr in frames_c}):
                groups, last = [], None
                for fr in (fr for fr in frames_c if fr["screen"] == screen):
                    if last is None or (fr["local"] - last).total_seconds() > INSERTION_GAP_S:
                        groups.append([])
                    groups[-1].append(fr)
                    last = fr["local"]
                for group in groups:
                    ins = Insertion(screen, *CALIBRATION_UM[screen])
                    for fr in group:
                        image, t = read_atf_img(fr["path"])
                        ins.beam.append(Frame(t, orient(image, ORIENTATION[screen]), use=not fr["excluded"]))
                    key = m.add_insertion(cond, ins)
                    m.add_log(f"{key} source files: " + " ".join(fr["path"].name for fr in group),
                              time=jst(group[0]["local"]))
                    log(f"  {key}: {len(group)} frames ({sum(fr['excluded'] for fr in group)} not used)")
        out.append(m)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m multi_otr_emittance.data.legacy <OTR_Measurement_YYYYmmdd> <out_dir>")
    convert(sys.argv[1], sys.argv[2])
