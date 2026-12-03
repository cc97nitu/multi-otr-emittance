"""Tab 1: record insertions, one OTR button each or all four in turn; a condition per Δf."""

from PyQt6.QtWidgets import (QDoubleSpinBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                             QSpinBox, QVBoxLayout, QWidget)

from ..acquisition import RecordingStopped
from ..optics import twiss
from .widgets import RunTree

SCREENS = ("OTR0X", "OTR1X", "OTR2X", "OTR3X")


class RecordTab(QWidget):
    def __init__(self, mw):
        super().__init__()
        self.mw = mw
        self._energy = None                          # simulation: Δf the beam is set to
        self._recording = False

        self.delta_f = QDoubleSpinBox(minimum=-100, maximum=100, decimals=2, singleStep=0.5, suffix=" kHz")
        self.n_beam = QSpinBox(minimum=1, maximum=1000, value=10)
        self.n_background = QSpinBox(minimum=0, maximum=100, value=2)
        form = QFormLayout()
        form.addRow("Δf", self.delta_f)
        form.addRow("Frames with beam", self.n_beam)
        form.addRow("Frames without beam", self.n_background)

        self.buttons = []
        grid = QGridLayout()
        for n, screen in enumerate(SCREENS):
            b = QPushButton(screen)
            b.setMinimumHeight(40)
            b.clicked.connect(lambda _, s=screen: self.record(s))
            grid.addWidget(b, 0, n)
            self.buttons.append(b)
        b = QPushButton("All")
        b.setMinimumHeight(40)
        b.setToolTip("Record " + ", ".join(SCREENS) + " one after the other")
        b.clicked.connect(lambda: self.record(*SCREENS))
        grid.addWidget(b, 0, len(SCREENS))
        self.buttons.append(b)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self.request_stop)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.hint = QLabel()
        self.hint.setWordWrap(True)

        left = QVBoxLayout()
        left.addLayout(form)
        left.addLayout(grid)
        left.addWidget(self.stop)
        left.addWidget(self.status)
        left.addWidget(self.hint)
        left.addStretch()
        self.tree = RunTree(frames=False)
        layout = QHBoxLayout(self)
        layout.addLayout(left, 1)
        layout.addWidget(self.tree, 1)

    def refresh(self):
        a, m = self.mw.adapter, self.mw.m
        self.hint.setText(
            "No machine: choose one with Machine…" if a is None else
            "Create or open a file with New… / Open…" if m is None else
            "Recording disabled: the file was recorded on the other machine kind." if not self.mw.can_record() else
            "Real machine: set the ramp in the ATF2 application first, then enter its Δf here."
            if not a.is_simulation else "Simulation: the beam energy follows Δf.")
        self.tree.populate(m)

    def set_busy(self, busy):
        ok = self.mw.can_record() and not busy
        for w in self.buttons + [self.delta_f, self.n_beam, self.n_background]:
            w.setEnabled(ok)
        self.stop.setEnabled(busy and self._recording)

    def request_stop(self):
        if self.mw.job is not None:
            self.mw.job.stop_requested = True
            self.status.setText("Stopping after the current frame …")

    def record(self, *screens):
        """One insertion per screen, in turn, in one job; each is stored as soon as it is recorded."""
        m, a = self.mw.m, self.mw.adapter
        delta_f, n_beam, n_background = self.delta_f.value(), self.n_beam.value(), self.n_background.value()
        name = screens[0] if len(screens) == 1 else "all OTRs"
        stored = []

        def work(job):
            if a.is_simulation and self._energy != delta_f:
                job.progress.emit(f"Setting the beam energy for Δf = {delta_f} kHz …")
                a.set_energy_offset(delta_f)
                self._energy = delta_f
            cond = m.condition(delta_f)
            if cond is None:
                job.progress.emit("New condition: reading back the quadrupoles, computing the optics …")
                cond = m.add_condition(delta_f, beam_settings=a.beam_settings())
                k1l = a.quadrupoles()
                m.add_optics(cond, k1l, twiss(k1l))
            for screen in screens:
                ins = a.record_insertion(screen, n_beam, n_background, should_stop=lambda: job.stop_requested,
                                         on_frame=lambda kind, i, n, s=screen: job.progress.emit(
                                             f"Recording {s}: {kind} frame {i}/{n}"))
                stored.append(m.add_insertion(cond, ins))

        def finish():
            self._recording = False
            self.mw.refresh()
            if stored:
                self.mw.update_fits()

        def done(_):
            self.status.setText(f"Recorded {', '.join(stored)}.")
            finish()

        def failed(error):
            finish()
            kept = f"stored: {', '.join(stored)}." if stored else "nothing stored."
            if isinstance(error, RecordingStopped):
                self.status.setText(f"{error}: stopped, screen extracted; {kept}")
            else:
                self.status.setText(f"{name}: failed; {kept}")
                QMessageBox.critical(self, f"Recording {name}", f"{type(error).__name__}: {error}")

        self._recording = True
        if self.mw.run_job(f"Recording {name}", work, done, failed):
            self.status.setText(f"Recording {name} at Δf = {delta_f} kHz …")
        else:
            self._recording = False
