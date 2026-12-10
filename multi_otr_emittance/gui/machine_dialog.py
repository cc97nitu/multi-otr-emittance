"""Choice of the machine: ATF2 extraction line simulated (RF-Track), real (EPICS), or none.

The interfaces are imported directly, so the GUI does not depend on the
Flight Simulator's interface registry. The simulation gets jitter, macro-particles,
normalised emittances, bunch cut and the misalignment switch from this dialog; each new simulation is created with
the values shown (defaults below; the interface's own jitter 0 gives identical
frames, its emittances are EMITT_X/EMITT_Y, its misalignments on; the cut is 4σ here, the interface's own is 2σ).
"""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
                             QMessageBox, QRadioButton, QSpinBox, QVBoxLayout)

from ..acquisition import ATF2ExtAdapter

EMITT_X, EMITT_Y = 5.2, 0.03                     # mm·mrad, normalised
BETA_GAMMA = 1.282e3 / 0.51099895                # p/mc at 1.282 GeV/c: ε = εn / βγ


def geometric(emitt_n):
    """Geometric emittance [m·rad] from a normalised one [mm·mrad]."""
    return emitt_n * 1e-6 / BETA_GAMMA


class MachineDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Machine")
        self.adapter = None
        self.sim = QRadioButton("Simulation: ATF2 extraction line, RF-Track")
        self.real = QRadioButton("Real machine: ATF2 extraction line, EPICS")
        self.none = QRadioButton("No machine: browse and evaluate files only")
        self.sim.setChecked(True)
        self.jitter = QDoubleSpinBox(minimum=0, maximum=5, decimals=2, singleStep=0.1, value=0.3, suffix=" σ")
        self.nparticles = QSpinBox(minimum=100, maximum=2**31 - 1, singleStep=1000, value=5000)   # Qt int limit
        self.nparticles.setGroupSeparatorShown(True)
        self.emitt_x = QDoubleSpinBox(minimum=0.01, maximum=100, decimals=2, singleStep=0.1, value=EMITT_X,
                                      suffix=" mm·mrad")
        self.emitt_y = QDoubleSpinBox(minimum=0.001, maximum=10, decimals=3, singleStep=0.005, value=EMITT_Y,
                                      suffix=" mm·mrad")
        self.sigma_cut = QDoubleSpinBox(minimum=0, maximum=10, decimals=1, singleStep=0.5, value=4.0, suffix=" σ")
        self.sigma_cut.setSpecialValueText("none")    # 0: no cut
        self.misaligned = QCheckBox("random misalignments of quadrupoles and BPMs (100 µm)")
        self.misaligned.setChecked(True)
        sim_inputs = (self.jitter, self.nparticles, self.emitt_x, self.emitt_y, self.sigma_cut, self.misaligned)
        self.sim.toggled.connect(lambda on: [w.setEnabled(on) for w in sim_inputs])
        form = QFormLayout()
        form.addRow("    Beam jitter", self.jitter)
        form.addRow("    Macro-particles", self.nparticles)
        for label, box, unit, scale, digits in (("εx", self.emitt_x, "nm", 1e9, 3), ("εy", self.emitt_y, "pm", 1e12, 2)):
            label_g = QLabel()
            show = lambda v, g=label_g, u=unit, f=scale, d=digits: g.setText(f"= {geometric(v) * f:.{d}f} {u} geometric")
            box.valueChanged.connect(show)
            show(box.value())
            row = QHBoxLayout()
            row.addWidget(box)
            row.addWidget(label_g)
            form.addRow(f"    {label} normalised", row)
        form.addRow("    Bunch cut", self.sigma_cut)
        form.addRow("    Lattice", self.misaligned)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.sim)
        layout.addLayout(form)
        layout.addWidget(self.real)
        layout.addWidget(self.none)
        layout.addWidget(buttons)

    def accept(self):
        """Connect to the chosen machine; on failure the dialog stays open."""
        if self.none.isChecked():
            self.adapter = None
            return super().accept()
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if self.sim.isChecked():
                from ..acquisition.simulation import SimulatedATF2Ext
                interface = SimulatedATF2Ext(self.emitt_x.value(), self.emitt_y.value(),
                                             sigma_cut=self.sigma_cut.value(), misaligned=self.misaligned.isChecked(),
                                             jitter=self.jitter.value(), nparticles=self.nparticles.value())
            else:
                from machine_interfaces_atf2.InterfaceATF2_Ext import InterfaceATF2_Ext
                interface = InterfaceATF2_Ext()
            self.adapter = ATF2ExtAdapter(interface)
        except Exception as e:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Machine", f"Could not connect:\n{type(e).__name__}: {e}")
            return
        QGuiApplication.restoreOverrideCursor()
        super().accept()
