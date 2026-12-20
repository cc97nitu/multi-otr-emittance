"""Manual entry of the camera rotation angles (until the calibration publishes them as PVs)."""

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QVBoxLayout


class RotationDialog(QDialog):
    def __init__(self, angles, parent=None):
        """angles: {screen: mrad}, the values to start with."""
        super().__init__(parent)
        self.setWindowTitle("Camera rotation")
        self.boxes = {screen: QDoubleSpinBox(minimum=-500, maximum=500, decimals=1, singleStep=1, value=angle,
                                             suffix=" mrad") for screen, angle in angles.items()}
        form = QFormLayout()
        for screen, box in self.boxes.items():
            form.addRow(screen, box)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        zero = buttons.addButton("Set all to zero", QDialogButtonBox.ButtonRole.ResetRole)
        zero.clicked.connect(lambda: [box.setValue(0) for box in self.boxes.values()])
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Tilt as given by atf2-otr-calibration:\n"
                                "positive = image rotated counterclockwise."))
        layout.addLayout(form)
        layout.addWidget(buttons)

    def angles(self):
        return {screen: box.value() for screen, box in self.boxes.items()}
