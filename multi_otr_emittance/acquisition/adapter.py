"""The only module that talks to a machine interface.

ATF2ExtAdapter wraps InterfaceATF2_Ext (real machine) or InterfaceATF2_Ext_RFTrack
(simulation) with the same conventions for both. record_insertion() is the single
data-collection routine; which Δf and which OTRs belong to the GUI or a script.

Importing this module needs neither EPICS nor RF-Track.
"""

import time
import warnings

import numpy as np

from ..data.model import Frame, Insertion, RunInfo, delta_from_delta_f

# Convention of every stored image[y, x]: column index ↑ = x ↑ (to the right),
# row index ↑ = y ↑ (to the top). A sign −1 flips that axis of the raw camera array.
# Working assumption until confirmed by the ATF2 local staff: no flips, which is
# also the notebooks' convention (x = column, y = row).
ORIENTATION = {            # (x_sign, y_sign)
    "OTR0X": (+1, +1),
    "OTR1X": (+1, +1),
    "OTR2X": (+1, +1),
    "OTR3X": (+1, +1),
}


class RecordingStopped(Exception):
    """record_insertion() was stopped; the screen is extracted and nothing is returned."""


def orient(image, signs):
    """Apply (x_sign, y_sign) to a raw camera array [row, column]."""
    image = np.asarray(image)
    if signs[0] < 0:
        image = image[:, ::-1]
    if signs[1] < 0:
        image = image[::-1, :]
    return np.ascontiguousarray(image)


class ATF2ExtAdapter:
    """Uniform access to the real or simulated ATF2 extraction line.

    frame_wait_s: wait between camera trigger and readout (real machine).
    settle_s: wait after insertion before the first frame (real machine).
    sim_pixel_um, sim_shape: camera grid on which simulated spots are drawn.
    """

    def __init__(self, interface, frame_wait_s=2.0, settle_s=2.0, sim_pixel_um=1.7, sim_shape=(960, 1280)):
        name = interface.get_name()
        if name not in ("ATF2_Ext", "ATF2_Ext_RFT"):
            raise ValueError(f"unsupported interface {name!r}: only ATF2_Ext and ATF2_Ext_RFT")
        self.interface = interface
        self.is_simulation = name == "ATF2_Ext_RFT"
        self.frame_wait_s = frame_wait_s
        self.settle_s = settle_s
        self.sim_pixel_um = sim_pixel_um
        self.sim_shape = sim_shape
        if self.is_simulation:
            self.ict_names = [interface.bpms[0]]       # sim: charge at the first BPM
            self._sim_centre = {}                       # screen -> camera centre [m]
            if not getattr(interface, "jitter", 0):
                warnings.warn("simulation with jitter = 0: all frames of a condition are identical")
        else:
            from epics import PV
            self._PV = PV
            self.ict_names = list(interface.ict_names)

    # ------------------------------------------------------------------ machine state

    def screens(self):
        return list(self.interface.screens)

    def run_info(self, comment="") -> RunInfo:
        signs = {s: (1, 1) if self.is_simulation else ORIENTATION[s] for s in self.screens()}
        return RunInfo(interface=self.interface.get_name(), is_simulation=self.is_simulation,
                       orientation=signs, ict_names=self.ict_names, comment=comment)

    def beam_settings(self) -> dict:
        """The interface's beam settings; the simulation adds jitter, macro-particles and
        (SimulatedATF2Ext) its normalised emittances, bunch cut and misalignment switch."""
        settings = self.interface.get_beam_settings()
        if self.is_simulation:
            i = self.interface
            sim = settings.setdefault("simulation", {})
            sim.update(jitter_sigma=float(i.jitter), nparticles=int(i.nparticles))
            if hasattr(i, "emitt_x"):
                sim.update(emitt_x_mm_mrad=i.emitt_x, emitt_y_mm_mrad=i.emitt_y, sigma_cut=i.sigma_cut,
                           misaligned=i.misaligned)
        return settings

    def quadrupoles(self) -> dict:
        """Read-back integrated strengths {name: k1l [1/m]} of all quadrupoles (bact), unscaled.

        Any quadrupole scaling the interface applied is already in the magnets and
        hence in the readback; its quadrupole_scaling_factor is not applied again.
        """
        q = self.interface.get_quadrupoles()
        return dict(zip(q["names"], np.asarray(q["bact"], float).tolist()))

    def set_energy_offset(self, delta_f_khz):
        """Simulation only: beam momentum for a ramp offset Δf [kHz]; returns δ.

        On the real machine the ramp is set in a separate ATF2 application and the
        operator enters the applied Δf instead.
        """
        if not self.is_simulation:
            raise RuntimeError("the real-machine RF ramp is set in the ATF2 ramp application")
        delta = float(delta_from_delta_f(delta_f_khz))
        if delta == 0.0:
            self.interface.reset_energy()
        else:
            self.interface.dfs_test_energy = 1.0 + delta
            self.interface.change_energy()
        return delta

    def reset_energy(self):
        """Simulation: back to nominal momentum. Real machine: nothing (operator)."""
        if self.is_simulation:
            self.interface.reset_energy()

    # ------------------------------------------------------------------ data collection

    def record_insertion(self, screen, n_shots, n_background, should_stop=None, on_frame=None) -> Insertion:
        """n_background frames with the screen out, insert, n_shots single beam frames, extract.

        should_stop() is polled before every frame; if it returns True, RecordingStopped
        is raised. on_frame(kind, i, n) is called after every frame ("background" or
        "beam"). The screen is extracted in all cases.
        """
        def frames(kind, n, grab):
            out = []
            for i in range(n):
                if should_stop and should_stop():
                    raise RecordingStopped(screen)
                out.append(grab())
                if on_frame:
                    on_frame(kind, i + 1, n)
            return out

        if self.is_simulation:
            ins = Insertion(screen, self.sim_pixel_um, self.sim_pixel_um)
            ins.background = frames("background", n_background,
                                    lambda: self._frame(np.zeros(self.sim_shape, np.uint16)))
            count = iter(range(1, n_shots + 1))
            ins.beam = frames("beam", n_shots, lambda: self._frame(self._sim_image(screen, f"{next(count)}/{n_shots}")))
            return ins
        pv = self.interface.screen_pv_names[screen]
        ins = Insertion(screen, *map(float, self.interface.get_pixel_calibrations(pv)))
        grabber = self._real_frames(screen)
        try:
            self.interface.extract_screen(screen)
            ins.background = frames("background", n_background, lambda: next(grabber))
            self.interface.insert_screen(screen)
            time.sleep(self.settle_s)
            ins.beam = frames("beam", n_shots, lambda: next(grabber))
        finally:
            self.interface.extract_screen(screen)
        return ins

    def _frame(self, image):
        charge = np.asarray(self.interface.get_icts(names=self.ict_names)["charge"], dtype=float)
        return Frame(time.time(), image, charge)

    def _real_frames(self, screen):
        """Generator of single camera frames: Acquire 1 -> wait -> ArrayData -> Acquire 0 (as
        the interface does, without its averaging). A frame identical to the previous one is
        a repeated readout of the same shot and is read again."""
        pv = self.interface.screen_pv_names[screen]
        acquire, data = self._PV(f"{pv}:CAMERA:Acquire"), self._PV(f"{pv}:IMAGE:ArrayData")
        previous = None
        while True:
            for _ in range(4):
                acquire.put(1)
                time.sleep(self.frame_wait_s)
                raw = data.get()
                acquire.put(0)
                if raw is None:
                    raise RuntimeError(f"{screen}: no image data")
                image = orient(np.asarray(raw).reshape(self.interface.screen_image_shape), ORIENTATION[screen])
                if previous is None or not np.array_equal(image, previous):
                    break
            else:
                raise RuntimeError(f"{screen}: camera returned the same frame 4 times")
            yield self._frame(image)
            previous = image

    def _sim_image(self, screen, progress=""):
        # get_screens() does not re-track; get_bpms() does when jitter > 0 (result unused)
        self.interface.get_bpms(names=self.ict_names)
        self.interface.log_messages(lambda message: print(f"{screen} {progress}: {message}"))   # "Reading screens..."
        try:
            s = self.interface.get_screens([screen])
        finally:
            self.interface.log_messages(print)
        counts = np.asarray(s["images"][0], dtype=float)                 # [x, y]
        xe, ye = (np.asarray(s[e][0], dtype=float) * 1e-3 for e in ("hedges", "vedges"))   # mm -> m
        # the simulated orbit is not corrected (centroids of mm to cm): each screen's
        # camera is centred on the first simulated beam position and then kept fixed
        cx, cy = self._sim_centre.setdefault(screen, (s["x"][0] * 1e-3, s["y"][0] * 1e-3))
        ny, nx = self.sim_shape
        p = self.sim_pixel_um * 1e-6
        X, Y = np.meshgrid(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), indexing="ij")
        image, _, _ = np.histogram2d(X.ravel(), Y.ravel(), weights=counts.ravel(),
                                     bins=(cx + (np.arange(nx + 1) - nx / 2) * p, cy + (np.arange(ny + 1) - ny / 2) * p))
        return np.rint(image.T).astype(np.uint16)                       # [y, x]
