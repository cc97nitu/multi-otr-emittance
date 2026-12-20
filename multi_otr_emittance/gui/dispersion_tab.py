"""Tab 3: data selection, dispersion at the OTRs (zero unless computed) and at the reference point.

The emittance tab uses the selection, σδ, the camera rotation and the dispersion shown here.
"""

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QMessageBox, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget)

from ..emittance import dispersion_at_reference, fit_dispersion, zero_dispersion
from ..imaging import correct_rotation, select_shots
from ..optics import transfer_matrices
from ..optics.model import REFERENCE
from .rotation_dialog import RotationDialog
from .widgets import COLOURS, Canvas, fit_table

ESTIMATORS = ("gauss2d", "profile1d")


def _checkbox(checked):
    it = QTableWidgetItem()
    it.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
    it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
    return it


def _cell(text):
    it = QTableWidgetItem(text)
    it.setFlags(Qt.ItemFlag.ItemIsEnabled)
    return it


class DispersionTab(QWidget):
    def __init__(self, mw):
        super().__init__()
        self.mw = mw
        self.dispersion = zero_dispersion([])
        self.source = "default (D = 0)"
        self.shots = None                             # shots of the last dispersion fit, for the plot

        # conditions
        self.estimator = QComboBox()
        self.estimator.addItems(ESTIMATORS)
        self.estimator.currentIndexChanged.connect(self.refresh)
        self.conditions = QTableWidget(0, 4)
        self.conditions.setHorizontalHeaderLabels(["Condition", "Δf [kHz]", "Shots selected", "Used"])
        self.conditions.setToolTip("Used conditions enter the dispersion fit; those at Δf = 0 also "
                                   "give the beam moments of the emittance reconstruction")
        self.conditions.itemChanged.connect(self._update_buttons)
        self.selection = QLabel()
        cond_box = QGroupBox("Data")
        cl = QVBoxLayout(cond_box)
        row = QHBoxLayout()
        row.addWidget(QLabel("Spot fit"))
        row.addWidget(self.estimator)
        row.addWidget(self.selection)
        row.addStretch()
        cl.addLayout(row)
        cl.addWidget(self.conditions)

        # dispersion
        self.compute = QPushButton("Compute dispersion")
        self.compute.clicked.connect(self.compute_dispersion)
        self.discard = QPushButton("Discard")
        self.discard.clicked.connect(self.discard_dispersion)
        self.compute_why = QLabel()
        self.sigma_delta = QLineEdit("7.5e-4")
        self.sigma_delta.textChanged.connect(lambda: self.mw.emittance_tab.refresh())
        self.rotation = dict.fromkeys(COLOURS, 0.0)        # camera rotation per OTR [mrad]
        self.rotation_label = QLabel()
        self.change_rotation = QPushButton("Change…")
        self.change_rotation.clicked.connect(self.ask_rotation)
        self._show_rotation()
        self.disp_table = QTableWidget(2, 0)               # one column per OTR
        self.disp_table.setVerticalHeaderLabels(["Dx [mm]", "Dy [mm]"])
        fit_table(self.disp_table)
        self.disp_source = QLabel()
        self.disp_plot = Canvas(6, 3)
        disp_box = QGroupBox("Dispersion")
        dl = QHBoxLayout(disp_box)
        dleft = QVBoxLayout()
        buttons = QHBoxLayout()
        buttons.addWidget(self.compute)
        buttons.addWidget(self.discard)
        dleft.addLayout(buttons)
        dleft.addWidget(self.compute_why)
        dleft.addWidget(self.disp_source)
        dleft.addWidget(self.disp_table)
        dleft.addStretch()
        form = QFormLayout()
        form.addRow("σδ", self.sigma_delta)
        rotation_row = QHBoxLayout()
        rotation_row.addWidget(self.rotation_label, 1)
        rotation_row.addWidget(self.change_rotation)
        form.addRow("Rotation\n[mrad]", rotation_row)
        dleft.addLayout(form)
        dl.addLayout(dleft, 1)
        dl.addWidget(self.disp_plot, 2)

        # dispersion at the reference point
        self.reference = None                         # DispersionFit of the last computation
        self.reference_note = ""
        self.ref_text = QPlainTextEdit(readOnly=True)
        self.ref_text.setFont(QFont("monospace"))
        self.ref_plot = Canvas(6, 3)
        ref_box = QGroupBox(f"Dispersion at {REFERENCE} (fitted to the dispersion at the OTRs)")
        rl = QHBoxLayout(ref_box)
        rl.addWidget(self.ref_text, 1)
        rl.addWidget(self.ref_plot, 2)

        layout = QVBoxLayout(self)
        layout.addWidget(cond_box, 5)
        layout.addWidget(disp_box, 9)
        layout.addWidget(ref_box, 7)

    # ------------------------------------------------------------------ state

    def refresh(self):
        m = self.mw.m
        used = {self.conditions.item(r, 0).text(): self._checked(r, 3) for r in range(self.conditions.rowCount())}
        spots = self.mw.spots(self.estimator.currentText())
        counts = {}
        if spots is not None and not spots.empty:
            sel = select_shots(spots)
            counts = spots[sel["selected"].to_numpy()].groupby("condition").size().to_dict()
            reasons = sel["reason"][sel["reason"] != ""].value_counts()
            self.selection.setText(f"{int(sel['selected'].sum())} of {len(sel)} shots selected"
                                   + "".join(f", {n} {r}" for r, n in reasons.items()))
        else:
            self.selection.setText("no spot fits yet")
        self.conditions.blockSignals(True)
        self.conditions.setRowCount(0)
        for c in (m.conditions() if m else []):
            r = self.conditions.rowCount()
            self.conditions.insertRow(r)
            name = f"{c.index:03d}"
            for col, it in enumerate((_cell(name), _cell(f"{c.delta_f_khz:+.2f}"), _cell(str(counts.get(c.index, 0))),
                                      _checkbox(used.get(name, True)))):
                self.conditions.setItem(r, col, it)
        self.conditions.blockSignals(False)
        screens = sorted(spots["screen"].unique()) if spots is not None and not spots.empty else []
        if self.source.startswith("default"):
            self.dispersion = zero_dispersion(screens)
        self._show_dispersion()
        self._update_buttons()

    def set_busy(self, busy):
        self._update_buttons()

    def _checked(self, row, col):
        return self.conditions.item(row, col).checkState() == Qt.CheckState.Checked

    def _used(self, nominal=False):
        """Indices of the used conditions; nominal=True: only those at Δf = 0."""
        used = [int(self.conditions.item(r, 0).text()) for r in range(self.conditions.rowCount()) if self._checked(r, 3)]
        if nominal:
            delta_f = {c.index: c.delta_f_khz for c in self.mw.m.conditions()}
            used = [c for c in used if delta_f[c] == 0]
        return used

    def _spots(self):
        """Selected shots of the used conditions, corrected for the camera rotation, or None."""
        spots = self.mw.spots(self.estimator.currentText())
        if spots is None or spots.empty:
            return None
        sel = select_shots(spots)["selected"].to_numpy()
        spots = spots[sel & spots["condition"].isin(self._used()).to_numpy()].reset_index(drop=True)
        return correct_rotation(spots, {s: a * 1e-3 for s, a in self.rotation.items()})

    def _update_buttons(self):
        idle = not self.mw.busy and self.mw.m is not None
        sp = self._spots() if idle else None
        n_df = sp["delta_f_khz"].nunique() if sp is not None else 0
        self.compute.setEnabled(idle and n_df >= 2)
        self.change_rotation.setEnabled(not self.mw.busy)
        self.compute_why.setText("" if n_df >= 2 else "Needs data at two or more Δf (used conditions).")
        self.discard.setEnabled(idle and not self.source.startswith("default"))
        self.mw.emittance_tab.refresh()               # it uses the selection and the dispersion shown here

    # ------------------------------------------------------------------ camera rotation

    def ask_rotation(self):
        dialog = RotationDialog(self.rotation, self)
        if dialog.exec():
            self.set_rotation(dialog.angles())

    def set_rotation(self, angles):
        """New angles {screen: mrad}; a computed dispersion is computed again with them."""
        if angles == self.rotation:
            return
        self.rotation = angles
        self._show_rotation()
        if not self.source.startswith("default"):
            self.discard_dispersion()
            if self.compute.isEnabled():
                self.compute_dispersion()

    def _show_rotation(self):
        self.rotation_label.setText("  ".join(f"{s[:4]} {a:g}" for s, a in self.rotation.items()))

    # ------------------------------------------------------------------ dispersion

    def compute_dispersion(self):
        sp = self._spots()
        try:
            if sp is None:
                raise ValueError("no spot fits yet")
            self.dispersion = fit_dispersion(sp)
            self.shots = sp
        except ValueError as e:
            QMessageBox.warning(self, "Dispersion", str(e))
            return
        conds = ", ".join(f"{c:03d}" for c in sorted(sp["condition"].unique()))
        self.source = f"computed from conditions {conds} ({self.estimator.currentText()})"
        self.reference, self.reference_note = None, ""
        nominal = self._used(nominal=True)
        try:
            if not nominal:
                raise ValueError("needs a used condition at Δf = 0 for the optics")
            matrices = transfer_matrices(self.mw.m.optics(nominal[0])[1], list(self.dispersion["screen"]))
            self.reference = dispersion_at_reference(self.dispersion, matrices)
            self.reference_note = f"optics of condition {nominal[0]:03d}"
        except (ValueError, KeyError, np.linalg.LinAlgError) as e:
            self.reference_note = f"Not reconstructed: {e}."
        self._show_dispersion()
        self._update_buttons()

    def discard_dispersion(self):
        self.source = "default (D = 0)"
        self.shots = self.reference = None
        self.reference_note = ""
        self.refresh()

    def _show_dispersion(self):
        d = self.dispersion
        self.disp_source.setText("Source: " + self.source)
        self.disp_table.setColumnCount(len(d))
        self.disp_table.setHorizontalHeaderLabels(list(d["screen"]))
        for col, row in enumerate(d.itertuples()):
            self.disp_table.setItem(0, col, _cell(f"{row.Dx * 1e3:+.1f} ± {row.Dx_err * 1e3:.1f}"))
            self.disp_table.setItem(1, col, _cell(f"{row.Dy * 1e3:+.1f} ± {row.Dy_err * 1e3:.1f}"))
        fit_table(self.disp_table)
        fig = self.disp_plot.figure
        fig.clear()
        if self.shots is not None and not self.source.startswith("default"):
            axes = fig.subplots(1, 2)
            fitted = d.set_index("screen")
            for ax, c in zip(axes, ("x", "y")):
                for screen, g in self.shots.groupby("screen"):
                    col = COLOURS.get(screen, "k")
                    slope, u0 = fitted.loc[screen, [f"D{c}", f"{c}0"]]
                    ax.plot(g["delta"] * 1e3, (g[c] - u0) * 1e6, "o", color=col, ms=3, alpha=0.6, label=screen)
                    dd = np.linspace(g["delta"].min(), g["delta"].max(), 2)
                    ax.plot(dd * 1e3, slope * dd * 1e6, color=col)
                ax.set_xlabel("δ [10⁻³]")
                ax.set_ylabel(f"{c} − {c}(δ=0) [µm]")
            axes[0].legend(fontsize="small")
        self.disp_plot.draw_idle()
        self._show_reference()

    def _show_reference(self):
        """D at the reference point, and measured and predicted D at the OTRs."""
        f = self.reference
        if f is None:
            self.ref_text.setPlainText(self.reference_note or "Compute dispersion to reconstruct it.")
        else:
            err = np.sqrt(np.diag(f.cov))
            lines = [f"{n:4s} {v * 1e3:+8.2f} ± {e * 1e3:.2f} {u}"
                     for n, v, e, u in zip(("Dx", "Dx'", "Dy", "Dy'"), f.d0, err, ("mm", "mrad", "mm", "mrad"))]
            lines += ["", (f"weighted, χ²/dof {f.chi2_dof:.2f}" + ("  (errors scaled)" if f.chi2_dof > 1 else "")
                           if f.weighted else "unweighted (no errors)"),
                      f"condition number {f.condition_number:.3g}", self.reference_note]
            self.ref_text.setPlainText("\n".join(lines))
        fig = self.ref_plot.figure
        fig.clear()
        if f is not None:
            measured = self.dispersion.set_index("screen")
            for ax, c in zip(fig.subplots(1, 2), ("x", "y")):
                for n, row in enumerate(f.predicted.itertuples(index=False)):
                    col = COLOURS.get(row.screen, "k")
                    ax.errorbar(n, measured.loc[row.screen, f"D{c}"] * 1e3, measured.loc[row.screen, f"D{c}_err"] * 1e3,
                                fmt="o", ms=4, capsize=3, color=col)
                    ax.plot(n, getattr(row, f"D{c}") * 1e3, "x", color="k", ms=8)
                ax.set_xticks(range(len(f.predicted)), [s[:4] for s in f.predicted["screen"]])
                ax.set_title(f"D{c} [mm]: o measured, x from D at {REFERENCE}", fontsize="small")
        self.ref_plot.draw_idle()
