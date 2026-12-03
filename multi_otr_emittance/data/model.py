"""Entities of a measurement and the constants used with them.

Run -> Conditions -> Insertions -> Frames. Every frame belongs to one insertion
(one screen inserted once) and every insertion to one condition, so the analysis
never infers conditions from times. A condition is set by Δf alone: a run has
one condition per Δf, and a different beam intensity is a new run.
"""

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

FORMAT_VERSION = 1

F_RF_KHZ = 714e3            # damping-ring RF frequency [kHz]
ALPHA_C = 2.1e-3            # damping-ring momentum compaction


def delta_from_delta_f(delta_f_khz):
    """Momentum offset δ = −Δf / (f_RF · α_c), i.e. −6.67e-4 per kHz; the only place δ is computed."""
    return -np.asarray(delta_f_khz, dtype=float) / (F_RF_KHZ * ALPHA_C)


def now_iso():
    """Current local time, ISO 8601 with time-zone offset."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


@dataclass
class RunInfo:
    """One per measurement file."""
    interface: str                      # interface name, e.g. "ATF2_Ext" or "ATF2_Ext_RFT"
    is_simulation: bool
    orientation: dict                   # screen -> (x_sign, y_sign) applied to the stored images
    ict_names: list                     # names of the charges stored with every frame
    comment: str = ""
    start_time: str = field(default_factory=now_iso)
    app_version: str = ""               # set by Measurement.create
    format_version: int = FORMAT_VERSION


@dataclass
class Condition:
    """One energy setting, unique Δf within a run. On the real machine Δf is the value
    the operator entered."""
    delta_f_khz: float
    label: str = ""
    time: str = field(default_factory=now_iso)
    beam_settings: dict = field(default_factory=dict)   # interface.get_beam_settings()
    index: int = -1                     # assigned by Measurement.add_condition


@dataclass
class Frame:
    """One camera frame, image[y, x] after orientation (None when read without images)."""
    time: float                         # readout time, Unix seconds
    image: np.ndarray | None = None     # uint16
    charge: np.ndarray = field(default_factory=lambda: np.zeros(0))   # one per RunInfo.ict_names
    use: bool = True                    # False: ignored by the evaluation (set by hand)


@dataclass
class Insertion:
    """One screen inserted once: background frames (screen out), then beam frames."""
    screen: str
    h_um_per_px: float
    v_um_per_px: float
    background: list = field(default_factory=list)   # list[Frame]
    beam: list = field(default_factory=list)         # list[Frame]
    condition: int = -1                 # assigned by Measurement.add_insertion
    key: str = ""                       # assigned by Measurement.add_insertion
