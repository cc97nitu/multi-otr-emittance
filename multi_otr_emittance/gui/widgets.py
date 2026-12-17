"""Widgets shared by the tabs: the run tree, a matplotlib canvas and the OTR colours."""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QBrush, QColor
from PyQt6.QtWidgets import QAbstractItemView, QTreeWidget, QTreeWidgetItem

ROLE = Qt.ItemDataRole.UserRole
GREY = QBrush(QColor("grey"))
# Paul Tol's colour-blind-safe "bright" scheme, ordered so that OTR2X/OTR3X differ most
COLOURS = {"OTR0X": "#4477AA", "OTR1X": "#EE6677", "OTR2X": "#CCBB44", "OTR3X": "#66CCEE"}


def fit_table(table):
    """Fix a small table to the size of its contents, without scroll bars: from the
    header and row sizes, which unlike sizeHint() hold for any style and font."""
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.resizeColumnsToContents()
    table.resizeRowsToContents()
    h, v, frame = table.horizontalHeader(), table.verticalHeader(), 2 * table.frameWidth()
    table.setFixedSize(v.sizeHint().width() + h.length() + frame, h.sizeHint().height() + v.length() + frame)


class Canvas(FigureCanvasQTAgg):
    def __init__(self, width=5, height=4):
        super().__init__(Figure(figsize=(width, height), layout="constrained"))


class RunTree(QTreeWidget):
    """Conditions (Δf) -> insertions -> (frames=True) single frames.

    Item data: ("condition", index), ("insertion", key) or ("frame", key, kind, k).
    With frames, the columns Use ("not used") and Fit (fit status of beam frames) come
    before the last column (time of a condition, frame counts of an insertion).
    """

    def __init__(self, frames=False):
        super().__init__()
        self.frames = frames
        self.info_column = 3 if frames else 1
        self.setHeaderLabels(["Run", "Use", "Fit", ""] if frames else ["Run", ""])
        self.setColumnWidth(0, 190)
        if frames:
            for column, longest in ((1, "not used"), (2, "fit failed")):
                self.setColumnWidth(column, self.fontMetrics().horizontalAdvance(longest) + 16)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection if frames
                              else QAbstractItemView.SelectionMode.NoSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        for text, slot in (("Expand all", self.expandAll), ("Collapse all", self.collapseAll)):
            action = QAction(text, self)
            action.triggered.connect(slot)
            self.addAction(action)

    def populate(self, m, fit_status=None):
        """Rebuild from the file; keeps expansion, selection and current item.
        fit_status: {shot: "fit failed", "saturated" or ""} shown in the Fit column of beam frames."""
        expanded = {it.data(0, ROLE) for it in self._items() if it.isExpanded()}
        selected = {it.data(0, ROLE) for it in self.selectedItems()}
        current = self.currentItem().data(0, ROLE) if self.currentItem() else None
        self.blockSignals(True)
        self.clear()
        if m is not None:
            insertions = m.insertions()
            for c in m.conditions():
                ci = QTreeWidgetItem(self)
                ci.setText(0, f"{c.index:03d}  Δf = {c.delta_f_khz:+.2f} kHz")
                ci.setText(self.info_column, c.time[11:19])
                ci.setData(0, ROLE, ("condition", c.index))
                ci.setExpanded(("condition", c.index) in expanded or not expanded)
                for ins in (i for i in insertions if i.condition == c.index):
                    unused = sum(not f.use for f in ins.beam)
                    info = f"{len(ins.beam)} beam, {len(ins.background)} bg" + (f", {unused} not used" if unused else "")
                    ii = QTreeWidgetItem(ci)
                    ii.setText(0, ins.key[4:])
                    ii.setText(self.info_column, info)
                    ii.setData(0, ROLE, ("insertion", ins.key))
                    if self.frames:
                        ii.setExpanded(("insertion", ins.key) in expanded)
                        for kind in ("beam", "background"):
                            for k, fr in enumerate(getattr(ins, kind)):
                                fit = (fit_status or {}).get(f"{ins.key}/{k}", "") if kind == "beam" else ""
                                fi = QTreeWidgetItem(ii, [f"{kind} {k}", "" if fr.use else "not used", fit])
                                fi.setData(0, ROLE, ("frame", ins.key, kind, k))
                                if not fr.use:
                                    for column in range(3):
                                        fi.setForeground(column, GREY)
        for it in self._items():
            data = it.data(0, ROLE)
            it.setSelected(data in selected)
            if data == current:
                self.setCurrentItem(it, 0, self.selectionModel().SelectionFlag.NoUpdate)
        self.blockSignals(False)

    def _items(self):
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        while stack:
            it = stack.pop()
            yield it
            stack.extend(it.child(i) for i in range(it.childCount()))

    def selected_frames(self, kinds=("beam", "background")):
        """(key, kind, k) of every frame below the selected items, in tree order."""
        out = []
        for top in self.selectedItems():
            stack = [top]
            while stack:
                it = stack.pop()
                data = it.data(0, ROLE)
                if data[0] == "frame" and data[2] in kinds:
                    out.append(data[1:])
                stack.extend(it.child(i) for i in range(it.childCount()))
        return list(dict.fromkeys(out))
