"""Tab 2: browse frames, set their use flags, plot per-shot quantities against each other."""

from collections import defaultdict

import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                             QSplitter, QVBoxLayout, QWidget)

from ..imaging import select_shots, subtract_background
from .widgets import COLOURS, ROLE, Canvas, RunTree

ESTIMATORS = ("gauss2d", "profile1d")
QUANTITIES = {                                   # label -> spots table -> values
    "Δf [kHz]": lambda s: s["delta_f_khz"],
    "δ": lambda s: s["delta"],
    "time [s]": lambda s: s["time"] - s["time"].min(),
    "x [µm]": lambda s: s["x"] * 1e6,
    "y [µm]": lambda s: s["y"] * 1e6,
    "σx [µm]": lambda s: np.sqrt(s["sxx"]) * 1e6,
    "σy [µm]": lambda s: np.sqrt(s["syy"]) * 1e6,
    "Σxy [µm²]": lambda s: s["sxy"] * 1e12,
    "saturated fraction": lambda s: s["frac_saturated"],
}
NOT_MEASURED = {"profile1d": {"Σxy [µm²]"}}       # estimator -> quantities it does not fit


class BrowseTab(QWidget):
    def __init__(self, mw):
        super().__init__()
        self.mw = mw
        self.insertions = {}
        self._stack = (None, None)                   # ((key, kind), images) of the last insertion shown

        self.tree = RunTree(frames=True)
        self.tree.currentItemChanged.connect(lambda *_: self.show_frame())
        self.tree.itemSelectionChanged.connect(self.update_scatter)
        self.unuse = QPushButton("Do not use")
        self.use = QPushButton("Use")
        self.unuse.setToolTip("Selected frames (or all frames of selected insertions/conditions) are "
                              "ignored by the dispersion and emittance evaluation")
        self.unuse.clicked.connect(lambda: self.set_use(False))
        self.use.clicked.connect(lambda: self.set_use(True))
        flags = QHBoxLayout()
        flags.addWidget(self.unuse)
        flags.addWidget(self.use)
        tree_box = QWidget()
        left = QVBoxLayout(tree_box)
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(self.tree)
        left.addLayout(flags)

        self.image = Canvas(6, 4)
        self.subtract = QCheckBox("background subtracted")
        self.subtract.toggled.connect(self.show_frame)
        self.overlay = {est: QCheckBox(f"{est} 1σ ellipse") for est in ESTIMATORS}
        self.overlay["gauss2d"].setChecked(True)
        options = QVBoxLayout()
        options.addWidget(self.subtract)
        for box in self.overlay.values():
            box.toggled.connect(self.show_frame)
            options.addWidget(box)
        options.addStretch()
        view = QHBoxLayout()
        view.addWidget(self.image, 1)
        view.addLayout(options)
        self.info = QLabel()
        self.info.setFont(QFont("monospace"))
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # the info lines change length with the frame (fit results, use flag); in a scroll area
        # their width never resizes the panes, and a fixed height (3 lines) keeps the image still
        info_area = QScrollArea()
        info_area.setWidget(self.info)
        info_area.setWidgetResizable(True)
        info_area.setFrameShape(QFrame.Shape.NoFrame)
        info_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        info_area.setFixedHeight(3 * self.info.fontMetrics().lineSpacing()
                                 + info_area.horizontalScrollBar().sizeHint().height() + 4)
        image_box = QGroupBox("Camera image")
        right = QVBoxLayout(image_box)
        right.addLayout(view, 1)
        right.addWidget(info_area)
        top = QSplitter(Qt.Orientation.Horizontal)  # pane widths change only by dragging the handle
        top.setHandleWidth(8)
        top.addWidget(tree_box)
        top.addWidget(image_box)
        top.setStretchFactor(0, 1)
        top.setStretchFactor(1, 1)
        top.setSizes([1, 1])                         # tree and image half each to start with

        self.estimator = QComboBox()
        self.estimator.addItems(ESTIMATORS)
        self.xq, self.yq = QComboBox(), QComboBox()
        self.estimator.currentIndexChanged.connect(self._fill_quantities)
        for box in (self.estimator, self.xq, self.yq):
            box.currentIndexChanged.connect(self.update_scatter)
        controls = QHBoxLayout()
        for label, w in (("Fit", self.estimator), ("x axis", self.xq), ("y axis", self.yq)):
            controls.addWidget(QLabel(label))
            controls.addWidget(w)
        controls.addWidget(QLabel("points: shots below the selected tree items (all if none); hollow: not selected"))
        controls.addStretch()
        self.scatter = Canvas(8, 3)
        bottom = QGroupBox("Per-shot quantities")
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.addLayout(controls)
        bottom_layout.addWidget(self.scatter)

        split = QSplitter(Qt.Orientation.Vertical)
        split.setHandleWidth(8)
        split.addWidget(top)
        split.addWidget(bottom)
        QVBoxLayout(self).addWidget(split)

    # ------------------------------------------------------------------ state

    def refresh(self):
        m = self.mw.m
        self.insertions = {i.key: i for i in m.insertions()} if m else {}
        self._stack = (None, None)
        spots = self.mw.spots("gauss2d")
        # fit status regardless of the use flag (that has a column of its own)
        fit_status = (dict(zip(spots["shot"], select_shots(spots.assign(use=True))["reason"]))
                      if spots is not None else {})
        self.tree.populate(m, fit_status)
        self._fill_quantities()
        self.show_frame()
        self.update_scatter()

    def _fill_quantities(self):
        """Axis choices: the quantities the chosen estimator fits, plus the ICT charges."""
        m, skip = self.mw.m, NOT_MEASURED.get(self.estimator.currentText(), set())
        quantities = ([q for q in QUANTITIES if q not in skip]
                      + ([f"charge {n}" for n in m.run_info.ict_names] if m else []))
        for box, default in ((self.xq, "Δf [kHz]"), (self.yq, "x [µm]")):
            keep = box.currentText() or default
            box.blockSignals(True)
            box.clear()
            box.addItems(quantities)
            box.setCurrentText(keep if keep in quantities else default)
            box.blockSignals(False)

    def set_busy(self, busy):
        for b in (self.use, self.unuse):
            b.setEnabled(self.mw.m is not None and not busy)

    def set_use(self, use):
        groups = defaultdict(list)
        for key, kind, k in self.tree.selected_frames():
            groups[key, kind].append(k)
        for (key, kind), ks in groups.items():
            self.mw.m.set_use(key, kind, ks, use)
        self.mw.refresh()

    # ------------------------------------------------------------------ image

    def _images(self, key, kind):
        if self._stack[0] != (key, kind):
            self._stack = ((key, kind), self.mw.m.images(key, kind))
        return self._stack[1]

    def show_frame(self):
        item = self.tree.currentItem()
        data = item.data(0, ROLE) if item else None
        fig = self.image.figure
        fig.clear()
        if not data or data[0] != "frame":
            self.info.setText("Select a frame in the tree.")
            self.image.draw_idle()
            return
        _, key, kind, k = data
        ins = self.insertions[key]
        h, v = ins.h_um_per_px, ins.v_um_per_px
        raw = self._images(key, kind)[k]
        img = raw.astype(float)
        if self.subtract.isChecked():
            bg = self.mw.m.images(key, "background")[[f.use for f in ins.background]]
            img = subtract_background(raw, bg)
        ax = fig.add_subplot()
        ny, nx = img.shape
        im = ax.imshow(img, origin="lower", extent=(-0.5 * h, (nx - 0.5) * h, -0.5 * v, (ny - 0.5) * v),
                       cmap="viridis", interpolation="nearest")
        fig.colorbar(im, ax=ax, label="counts", ticks=MaxNLocator(integer=True), format="%d")
        ax.set_xlabel("x [µm]")
        ax.set_ylabel("y [µm]")
        frame = getattr(ins, kind)[k]
        lines = [f"{key} {kind} {k}   {'used' if frame.use else 'NOT USED'}   "
                 + "  ".join(f"{n} {q:.3g}" for n, q in zip(self.mw.m.run_info.ict_names, frame.charge))]
        shown = False
        if kind == "beam":
            for est, style in zip(ESTIMATORS, ("-", "--")):
                spots = self.mw.fits.get(est)
                row = spots[spots["shot"] == f"{key}/{k}"] if spots is not None else []
                if len(row) == 0:
                    lines.append(f"{est:9s} not fitted yet")
                    continue
                r = row.iloc[0]
                if not r["success"]:
                    lines.append(f"{est:9s} failed: {r['message']}")
                    continue
                sxy = (f"Σxy {r['sxy'] * 1e12:7.1f} µm²" if np.isfinite(r["sxy"]) else " " * 15)
                lines.append(f"{est:9s} x {r['x'] * 1e6:7.1f} µm  y {r['y'] * 1e6:7.1f} µm  "
                             f"σx {np.sqrt(r['sxx']) * 1e6:6.1f} µm  σy {np.sqrt(r['syy']) * 1e6:6.1f} µm  "
                             f"{sxy}  saturated {r['frac_saturated']:.1%}")
                if not self.overlay[est].isChecked():
                    continue
                shown = True
                cov = np.array([[r["sxx"], np.nan_to_num(r["sxy"])], [np.nan_to_num(r["sxy"]), r["syy"]]]) * 1e12
                w, vec = np.linalg.eigh(cov)
                ax.add_patch(Ellipse((r["x"] * 1e6, r["y"] * 1e6), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]),
                                     angle=np.degrees(np.arctan2(vec[1, 1], vec[0, 1])), fill=False,
                                     ls=style, color="w", label=f"{est} 1σ"))
            if shown:
                ax.legend(loc="upper right", fontsize="small")
        self.info.setText("\n".join(lines))
        self.image.draw_idle()

    # ------------------------------------------------------------------ scatter

    def _quantity(self, name, spots):
        return spots[f"charge_{name[7:]}"] if name.startswith("charge ") else QUANTITIES[name](spots)

    def update_scatter(self):
        fig = self.scatter.figure
        fig.clear()
        spots = self.mw.spots(self.estimator.currentText())
        if spots is None or spots.empty or not self.xq.currentText():
            self.scatter.draw_idle()
            return
        chosen = {f"{key}/{k}" for key, _, k in self.tree.selected_frames(kinds=("beam",))}
        selected = select_shots(spots)["selected"].to_numpy()
        keep = spots["shot"].isin(chosen).to_numpy() if chosen else np.ones(len(spots), bool)
        ax = fig.add_subplot()
        xs, ys = self._quantity(self.xq.currentText(), spots), self._quantity(self.yq.currentText(), spots)
        for screen in sorted(spots["screen"].unique()):
            on = keep & (spots["screen"] == screen).to_numpy()
            if not on.any():
                continue
            c = COLOURS.get(screen, "k")
            ax.plot(xs[on & selected], ys[on & selected], "o", color=c, ms=4, label=screen)
            ax.plot(xs[on & ~selected], ys[on & ~selected], "o", mfc="none", color=c, ms=4)
        ax.set_xlabel(self.xq.currentText())
        ax.set_ylabel(self.yq.currentText())
        ax.legend(fontsize="small")
        self.scatter.draw_idle()
