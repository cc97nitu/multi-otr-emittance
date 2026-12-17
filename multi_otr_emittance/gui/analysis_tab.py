"""Tab 3: dispersion (zero unless computed) and the emittance reconstruction that uses it."""

import warnings

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (QAbstractScrollArea, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QMessageBox, QPlainTextEdit, QPushButton, QRadioButton, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from ..emittance import (emittances, fit_dispersion, fit_sigma0, fit_sigma0_constrained, monte_carlo,
                         nominal_moments, subtract_dispersion, twiss, zero_dispersion)
from ..emittance.dispersion import M3
from ..imaging import select_shots
from ..optics import transfer_matrices
from ..optics.model import REFERENCE
from .widgets import COLOURS, Canvas

ESTIMATORS = ("gauss2d", "profile1d")
TWISS_COLUMNS = ("11", "12", "21", "22")             # plane, mode (MAD-NG)


def _checkbox(checked):
    it = QTableWidgetItem()
    it.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
    it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
    return it


def _cell(text):
    it = QTableWidgetItem(text)
    it.setFlags(Qt.ItemFlag.ItemIsEnabled)
    return it


class AnalysisTab(QWidget):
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
        self.disp_table = QTableWidget(2, 0)               # one column per OTR
        self.disp_table.setVerticalHeaderLabels(["Dx [mm]", "Dy [mm]"])
        self.disp_table.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.disp_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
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
        dleft.addLayout(form)
        dl.addLayout(dleft, 1)
        dl.addWidget(self.disp_plot, 2)

        # emittance
        self.mode_1d = QRadioButton("1D: x and y separately (no coupling)")
        self.mode_2d = QRadioButton("2D: full 4×4 with coupling (needs gauss2d)")
        self.mode_1d.setChecked(True)
        self.constrained = QCheckBox("constrained (Σ0 positive definite)")
        self.reconstruct_button = QPushButton("Reconstruct")
        self.reconstruct_button.clicked.connect(self.reconstruct)
        self.results = QPlainTextEdit(readOnly=True)
        self.results.setFont(QFont("monospace"))
        self.results.setMinimumHeight(150)
        self.sigma0_text = QPlainTextEdit(readOnly=True)
        self.sigma0_text.setFont(QFont("monospace"))
        self.sigma0_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.sigma0_text.setFixedHeight(self.sigma0_text.fontMetrics().lineSpacing() * 5 + 12)
        sigma0_box = QGroupBox(f"Σ0 at {REFERENCE} [m², m·rad, rad²]")
        QVBoxLayout(sigma0_box).addWidget(self.sigma0_text)
        self.twiss_table = QTableWidget(2, len(TWISS_COLUMNS))
        self.twiss_table.setHorizontalHeaderLabels(list(TWISS_COLUMNS))
        self.twiss_table.setVerticalHeaderLabels(["β [m]", "α"])
        self.twiss_table.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.twiss_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.twiss_note = QLabel("Reconstruct to compute them.")
        self.twiss_note.setWordWrap(True)
        twiss_box = QGroupBox(f"Twiss functions at {REFERENCE}")
        twiss_box.setToolTip("βij, αij: plane i (1 = x, 2 = y), mode j. Without coupling β12 = β21 = 0.")
        tl = QVBoxLayout(twiss_box)
        tl.addWidget(self.twiss_table)
        tl.addWidget(self.twiss_note)
        self.fit_plot = Canvas(6, 3)
        emit_box = QGroupBox("Emittance (uses the dispersion above)")
        el = QVBoxLayout(emit_box)
        etop = QHBoxLayout()
        eleft = QVBoxLayout()
        for w in (self.mode_1d, self.mode_2d, self.constrained, self.reconstruct_button, self.results):
            eleft.addWidget(w)
        etop.addLayout(eleft, 1)
        etop.addWidget(self.fit_plot, 2)
        el.addLayout(etop, 1)
        ebottom = QHBoxLayout()                       # Σ0 left, its Twiss functions right
        ebottom.addWidget(sigma0_box, 1)
        ebottom.addWidget(twiss_box, 1)
        el.addLayout(ebottom)

        layout = QVBoxLayout(self)
        layout.addWidget(cond_box, 2)
        layout.addWidget(disp_box, 3)
        layout.addWidget(emit_box, 4)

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
        """Selected shots of the used conditions, or None."""
        spots = self.mw.spots(self.estimator.currentText())
        if spots is None or spots.empty:
            return None
        sel = select_shots(spots)["selected"].to_numpy()
        return spots[sel & spots["condition"].isin(self._used()).to_numpy()].reset_index(drop=True)

    def _update_buttons(self):
        idle = not self.mw.busy and self.mw.m is not None
        sp = self._spots() if idle else None
        n_df = sp["delta_f_khz"].nunique() if sp is not None else 0
        self.compute.setEnabled(idle and n_df >= 2)
        self.compute_why.setText("" if n_df >= 2 else "Needs data at two or more Δf (used conditions).")
        self.discard.setEnabled(idle and not self.source.startswith("default"))
        self.reconstruct_button.setEnabled(idle and sp is not None)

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
        self._show_dispersion()
        self._update_buttons()

    def discard_dispersion(self):
        self.source = "default (D = 0)"
        self.shots = None
        self.refresh()

    def _show_dispersion(self):
        d = self.dispersion
        self.disp_source.setText("Source: " + self.source)
        self.disp_table.setColumnCount(len(d))
        self.disp_table.setHorizontalHeaderLabels(list(d["screen"]))
        for col, row in enumerate(d.itertuples()):
            self.disp_table.setItem(0, col, _cell(f"{row.Dx * 1e3:+.1f} ± {row.Dx_err * 1e3:.1f}"))
            self.disp_table.setItem(1, col, _cell(f"{row.Dy * 1e3:+.1f} ± {row.Dy_err * 1e3:.1f}"))
        self.disp_table.resizeColumnsToContents()
        self.disp_table.setFixedHeight(self.disp_table.sizeHint().height())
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

    # ------------------------------------------------------------------ emittance

    def _float(self, edit, name):
        try:
            return float(edit.text())
        except ValueError:
            raise ValueError(f"{name}: not a number") from None

    def reconstruct(self):
        m, est = self.mw.m, self.estimator.currentText()
        mode = "2x2d" if self.mode_1d.isChecked() else "4d"
        nominal = self._used(nominal=True)
        try:
            if not nominal:
                raise ValueError("no used condition at Δf = 0 for the beam moments")
            if mode == "4d" and est != "gauss2d":
                raise ValueError("the 2D reconstruction needs Σxy, i.e. the gauss2d fit")
            sd = self._float(self.sigma_delta, "σδ")
            sp = self._spots()
            if sp is None:
                raise ValueError("no spot fits yet")
            moments = nominal_moments(sp, nominal)
            missing = set(moments["screen"]) - set(self.dispersion["screen"])
            if missing:
                raise ValueError(f"no dispersion for {sorted(missing)}: compute or discard it again")
            moments = subtract_dispersion(moments, self.dispersion, sd)
            matrices = transfer_matrices(m.optics(nominal[0])[1], list(moments["screen"]))
            fit = (fit_sigma0_constrained if self.constrained.isChecked() else fit_sigma0)(moments, matrices, mode)
        except (ValueError, KeyError, np.linalg.LinAlgError) as e:
            QMessageBox.warning(self, "Reconstruction", str(e))
            return
        mc = monte_carlo(fit, rng=0)
        direct = emittances(fit.sigma0)                    # from the fitted Σ0, no errors needed
        names = ("eps_x", "eps_y") + (("eps_1", "eps_2") if mode == "4d" else ())
        lines = [f"{'1D' if mode == '2x2d' else '2D'}{' constrained' if fit.constrained else ''}, {est}, "
                 f"nominal {', '.join(f'{c:03d}' for c in nominal)}, optics of {nominal[0]:03d}"]
        units = {"eps_y": (1e12, "pm", 2)}                 # the others in nm
        lines.append(f"{'':6s} {'reconstructed':>13s}    {'Monte Carlo':>9s}")
        for n in names:
            f, u, d = units.get(n, (1e9, "nm", 4))
            lines.append(f"{n:6s} {direct[n] * f:13.{d}f}    {mc.loc[n, 'value'] * f:9.{d}f} ± {mc.loc[n, 'err'] * f:.{d}f} {u}")
        lines += [f"condition number {fit.condition_number:.3g}",
                  f"Σ0 positive definite: {fit.positive_definite}"
                  + ("" if fit.positive_definite else "  (ε1, ε2 undefined)" if mode == "4d" else "")]
        self.results.setPlainText("\n".join(lines))
        self.sigma0_text.setPlainText(np.array2string(fit.sigma0, precision=3, max_line_width=100))
        self._show_twiss(fit.sigma0)
        self._plot_fit(moments, matrices, fit)
        settings = dict(estimator=est, mode=mode, constrained=fit.constrained, conditions=self._used(),
                        nominal=nominal, optics_condition=nominal[0], dispersion_source=self.source,
                        dispersion=self.dispersion.to_dict("list"), sigma_delta=sd,
                        sigma0=fit.sigma0.tolist())
        m.write_analysis(f"emittance_{est}_{mode}", pd.concat({"monte carlo": mc}, names=["method", "quantity"])
                         .reset_index(), settings)

    def _show_twiss(self, sigma0):
        """β and α of the fitted Σ0 (no errors yet); empty with the reason if twiss() refuses."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                tw, note = twiss(sigma0), ""
            except ValueError as e:
                tw, note = None, f"Not computed: {e}."
        note = note or " ".join(str(w.message) for w in caught)
        for col, c in enumerate(TWISS_COLUMNS):
            self.twiss_table.setItem(0, col, _cell("" if tw is None else f"{tw['beta' + c]:.4g}"))
            self.twiss_table.setItem(1, col, _cell("" if tw is None else f"{tw['alfa' + c]:+.4g}"))
        self.twiss_table.resizeColumnsToContents()
        self.twiss_table.setFixedHeight(self.twiss_table.sizeHint().height())
        self.twiss_note.setText(note)                 # always shown: the layout keeps its size

    def _plot_fit(self, moments, matrices, fit):
        fig = self.fit_plot.figure
        fig.clear()
        axes = fig.subplots(1, 3)
        for ax, (i, j), name, k in zip(axes, ((0, 0), (0, 2), (2, 2)), ("Σxx", "Σxy", "Σyy"), range(3)):
            for n, row in enumerate(moments.itertuples(index=False)):
                r = row._asdict()
                S = matrices[r["screen"]] @ fit.sigma0 @ matrices[r["screen"]].T
                meas = (r["sxx"], r["sxy"], r["syy"])[k] * 1e12
                err = r[f"e_{M3[k]}"] * 1e12
                col = COLOURS.get(r["screen"], "k")
                ax.errorbar(n, meas, err, fmt="o", ms=4, capsize=3, color=col)
                ax.plot(n, S[i, j] * 1e12, "x", color="k", ms=8)
            ax.set_xticks(range(len(moments)), [s[:4] for s in moments["screen"]])
            ax.set_title(f"{name} [µm²]: o measured, x fit", fontsize="small")
        self.fit_plot.draw_idle()
