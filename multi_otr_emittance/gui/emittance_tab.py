"""Tab 4: emittance reconstruction from the selection, σδ and dispersion of the dispersion tab."""

import warnings

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (QAbstractScrollArea, QCheckBox, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
                             QPlainTextEdit, QPushButton, QRadioButton, QTableWidget, QVBoxLayout, QWidget)

from ..emittance import (emittances, fit_sigma0, fit_sigma0_constrained, monte_carlo, nominal_moments,
                         subtract_dispersion, twiss)
from ..emittance.dispersion import M3
from ..optics import transfer_matrices
from ..optics.model import REFERENCE
from .dispersion_tab import _cell
from .widgets import COLOURS, Canvas

TWISS_COLUMNS = ("11", "12", "21", "22")             # plane, mode (MAD-NG)
DISPERSION_COLUMNS = ("dx [m]", "dpx", "dy [m]", "dpy")   # MAD-NG names, D0 of the dispersion fit


def _number(x):
    """At most three decimals; scientific notation below 0.1 in magnitude."""
    return "0" if x == 0 else f"{x:.3e}" if abs(x) < 0.1 else f"{x:.3f}"


class EmittanceTab(QWidget):
    def __init__(self, mw):
        super().__init__()
        self.mw = mw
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
        self.disp_table = QTableWidget(1, len(DISPERSION_COLUMNS))
        self.disp_table.setHorizontalHeaderLabels(list(DISPERSION_COLUMNS))
        self.disp_table.setVerticalHeaderLabels(["D"])
        self.disp_table.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.disp_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.disp_table.setToolTip("Dispersion at the reference point from tab 3, as used in the last reconstruction")
        self.twiss_note = QLabel("Reconstruct to compute them.")
        self.twiss_note.setWordWrap(True)
        twiss_box = QGroupBox(f"Twiss functions at {REFERENCE}")
        twiss_box.setToolTip("βij, αij: plane i (1 = x, 2 = y), mode j. Without coupling β12 = β21 = 0.")
        tl = QVBoxLayout(twiss_box)
        tables = QHBoxLayout()
        tables.addWidget(self.twiss_table, 0, Qt.AlignmentFlag.AlignTop)
        tables.addSpacing(40)
        tables.addWidget(self.disp_table, 0, Qt.AlignmentFlag.AlignTop)
        tables.addStretch(1)
        tl.addLayout(tables)
        tl.addWidget(self.twiss_note)
        self.fit_plot = Canvas(6, 3)
        self.inputs = QLabel()
        self.inputs.setWordWrap(True)
        emit_box = QGroupBox("Emittance")
        el = QVBoxLayout(emit_box)
        etop = QHBoxLayout()
        eleft = QVBoxLayout()
        for w in (self.inputs, self.mode_1d, self.mode_2d, self.constrained, self.reconstruct_button, self.results):
            eleft.addWidget(w)
        etop.addLayout(eleft, 1)
        etop.addWidget(self.fit_plot, 2)
        el.addLayout(etop, 1)
        ebottom = QHBoxLayout()                       # Σ0 left, its Twiss functions right
        ebottom.addWidget(sigma0_box, 1)
        ebottom.addWidget(twiss_box, 1)
        el.addLayout(ebottom)

        layout = QVBoxLayout(self)
        layout.addWidget(emit_box)
        layout.addStretch(1)                          # the plots keep their natural height

    @property
    def d(self):
        """The dispersion tab: data selection, σδ and dispersion."""
        return self.mw.dispersion_tab

    def refresh(self):
        d = self.d
        self.inputs.setText(f"From tab 3: spot fit {d.estimator.currentText()}, σδ {d.sigma_delta.text()}, "
                            f"dispersion {d.source}.")
        self.set_busy(self.mw.busy)

    def set_busy(self, busy):
        self.reconstruct_button.setEnabled(not busy and self.mw.m is not None and self.d._spots() is not None)

    def _float(self, edit, name):
        try:
            return float(edit.text())
        except ValueError:
            raise ValueError(f"{name}: not a number") from None

    def reconstruct(self):
        m, dt = self.mw.m, self.d
        est = dt.estimator.currentText()
        mode = "2x2d" if self.mode_1d.isChecked() else "4d"
        nominal = dt._used(nominal=True)
        try:
            if not nominal:
                raise ValueError("no used condition at Δf = 0 for the beam moments")
            if mode == "4d" and est != "gauss2d":
                raise ValueError("the 2D reconstruction needs Σxy, i.e. the gauss2d fit")
            sd = self._float(dt.sigma_delta, "σδ")
            sp = dt._spots()
            if sp is None:
                raise ValueError("no spot fits yet")
            moments = nominal_moments(sp, nominal)
            missing = set(moments["screen"]) - set(dt.dispersion["screen"])
            if missing:
                raise ValueError(f"no dispersion for {sorted(missing)}: compute or discard it again")
            moments = subtract_dispersion(moments, dt.dispersion, sd)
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
        self._show_twiss(fit.sigma0, dt.reference if not dt.source.startswith("default") else None)
        self._plot_fit(moments, matrices, fit)
        settings = dict(estimator=est, mode=mode, constrained=fit.constrained, conditions=dt._used(),
                        nominal=nominal, optics_condition=nominal[0], dispersion_source=dt.source,
                        dispersion=dt.dispersion.to_dict("list"), sigma_delta=sd,
                        sigma0=fit.sigma0.tolist())
        m.write_analysis(f"emittance_{est}_{mode}", pd.concat({"monte carlo": mc}, names=["method", "quantity"])
                         .reset_index(), settings)

    def _show_twiss(self, sigma0, reference=None):
        """β and α of the fitted Σ0 (no errors yet), empty with the reason if twiss() refuses;
        the dispersion at the reference point used for it, empty if none was fitted."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                tw, note = twiss(sigma0), ""
            except ValueError as e:
                tw, note = None, f"Not computed: {e}."
        note = note or " ".join(str(w.message) for w in caught)
        if reference is None:
            note = (note + " " if note else "") + "No dispersion at the reference point (tab 3)."
        for col, c in enumerate(TWISS_COLUMNS):
            self.twiss_table.setItem(0, col, _cell("" if tw is None else _number(tw["beta" + c])))
            self.twiss_table.setItem(1, col, _cell("" if tw is None else _number(tw["alfa" + c])))
        for col in range(len(DISPERSION_COLUMNS)):                 # D0 [m, rad]; empty without a fit
            self.disp_table.setItem(0, col, _cell("" if reference is None else _number(reference.d0[col])))
        for table in (self.twiss_table, self.disp_table):
            table.resizeColumnsToContents()
            table.setFixedHeight(table.sizeHint().height())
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
