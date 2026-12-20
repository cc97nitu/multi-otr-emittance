"""Main window: one measurement file, three tabs, at most one background job.

Jobs (recording, spot fits) run in a QThread. While one runs, everything that
writes to the file is disabled; reading (browsing) stays possible, and the
Measurement lock serialises the file access of the two threads.
"""

import os
import traceback

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QTabWidget,
                             QVBoxLayout, QWidget)

from ..acquisition import RecordingStopped
from ..data import Measurement
from ..data.measurement import DATA_ROOT, default_path
from ..imaging import fit_spots, shot_table
from .browse_tab import BrowseTab
from .dispersion_tab import DispersionTab
from .emittance_tab import EmittanceTab
from .machine_dialog import MachineDialog, geometric
from .record_tab import RecordTab

ESTIMATORS = ("gauss2d", "profile1d")


class Job(QThread):
    """Runs fn(job) in a thread; fn may emit job.progress and poll job.stop_requested."""
    progress = pyqtSignal(str)

    def __init__(self, fn, parent):
        super().__init__(parent)
        self.fn = fn
        self.stop_requested = False
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.fn(self)
        except Exception as e:                       # reported in the main thread
            if not isinstance(e, RecordingStopped):
                traceback.print_exc()
            self.error = e


class MainWindow(QMainWindow):
    def __init__(self, adapter=None):
        super().__init__()
        self.adapter = adapter
        self.m = None
        self.fits = {}                               # estimator -> fit_spots table
        self.job = None
        self.setWindowTitle("Multi-OTR Emittance")

        self.machine_button = QPushButton("Machine…")
        self.machine_button.clicked.connect(self.choose_machine)
        self.machine_label = QLabel()
        self.new_button = QPushButton("New…")
        self.new_button.clicked.connect(self.new_file)
        self.open_button = QPushButton("Open…")
        self.open_button.clicked.connect(self.ask_open)
        self.path_label = QLabel("no file")
        bar = QHBoxLayout()
        bar.addWidget(self.machine_button)
        bar.addWidget(self.machine_label)
        bar.addStretch()
        bar.addWidget(self.path_label)
        bar.addWidget(self.new_button)
        bar.addWidget(self.open_button)

        self.record_tab, self.browse_tab = RecordTab(self), BrowseTab(self)
        self.dispersion_tab, self.emittance_tab = DispersionTab(self), EmittanceTab(self)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.record_tab, "1  Record")
        self.tabs.addTab(self.browse_tab, "2  Browse")
        self.tabs.addTab(self.dispersion_tab, "3  Dispersion")
        self.tabs.addTab(self.emittance_tab, "4  Emittance")
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(bar)
        layout.addWidget(self.tabs)
        self.setCentralWidget(central)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1300, screen.width()), min(900, screen.height()))
        self.refresh()

    # ------------------------------------------------------------------ machine and file

    def choose_machine(self):
        """Machine dialog; keeps the current machine if cancelled."""
        if self.busy:
            return
        dialog = MachineDialog(self)
        if not dialog.exec():
            return
        self.adapter = dialog.adapter
        if self.m is not None and self.adapter is not None and not self.can_record():
            QMessageBox.information(self, "Machine", "The open file was recorded on the other machine kind "
                                    "(real/simulation): recording is disabled until a new file is created.")
        self.refresh()

    def new_file(self):
        """New measurement file for the connected machine; the name is chosen in a dialog."""
        if self.busy or self.adapter is None:
            return
        proposal = default_path(self.adapter.is_simulation)
        proposal.parent.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "New measurement", str(proposal), "HDF5 (*.h5)",
                                              options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        path = path if path.endswith(".h5") else path + ".h5"
        try:
            m = Measurement.create(path, self.adapter.run_info())
        except FileExistsError:
            QMessageBox.warning(self, "New", f"{path} exists already; use Open… to add to it.")
            return
        self.set_measurement(m)

    def ask_open(self):
        if self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open measurement", str(DATA_ROOT), "HDF5 (*.h5)")
        if path:
            self.open_file(path)

    def open_file(self, path):
        try:
            self.set_measurement(Measurement.open(path))
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Open", f"{path}:\n{e}")

    def set_measurement(self, m):
        self.m, self.fits = m, {}
        self.path_label.setText(str(m.path))
        if self.adapter and not self.can_record():
            QMessageBox.information(self, "Open", "The file was recorded on another machine kind "
                                    "(real/simulation): recording is disabled.")
        self.dispersion_tab.discard_dispersion()     # it belongs to the previous file
        self.refresh()
        if m.insertions():
            self.update_fits()

    def can_record(self):
        return (self.adapter is not None and self.m is not None
                and self.m.run_info.is_simulation == self.adapter.is_simulation)

    # ------------------------------------------------------------------ jobs

    @property
    def busy(self):
        return self.job is not None

    def run_job(self, label, fn, on_success=None, on_failure=None):
        """Start fn(job) in the background; callbacks run in the GUI thread afterwards."""
        if self.busy:
            self.statusBar().showMessage(f"busy, {label} not started")
            return False
        job = Job(fn, self)
        job.progress.connect(self.statusBar().showMessage)
        job.finished.connect(lambda: self._finished(job, label, on_success, on_failure))
        self.job = job
        self.statusBar().showMessage(label + " …")
        self._set_busy()
        job.start()
        return True

    def _finished(self, job, label, on_success, on_failure):
        self.job = None
        self._set_busy()
        if job.error is None:
            self.statusBar().showMessage(f"{label}: done", 5000)
            if on_success:
                on_success(job.result)
        else:
            stopped = isinstance(job.error, RecordingStopped)
            self.statusBar().showMessage(f"{label}: {'stopped' if stopped else 'failed'}", 5000)
            if on_failure:
                on_failure(job.error)
            else:
                QMessageBox.critical(self, label, f"{type(job.error).__name__}: {job.error}")

    def _set_busy(self):
        self.machine_button.setEnabled(not self.busy)
        self.new_button.setEnabled(self.adapter is not None and not self.busy)
        self.open_button.setEnabled(not self.busy)
        for tab in (self.record_tab, self.browse_tab, self.dispersion_tab, self.emittance_tab):
            tab.set_busy(self.busy)

    def update_fits(self):
        """Fit the insertions without stored fits, with both estimators, in the background.
        In insertions fitted for the first time, beam frames whose gauss2d fit failed are
        set to not used (a default only: flags set later by hand are never changed here)."""
        m, workers = self.m, os.cpu_count() or 1

        def work(job):
            stored = (set(m.read_analysis("spots_gauss2d")[0]["shot"].str.rsplit("/", n=1).str[0])
                      if "spots_gauss2d" in m.analysis_names() else set())
            out = {}
            for est in ESTIMATORS:
                job.progress.emit(f"Fitting spots ({est}) …")
                out[est] = fit_spots(m, est, workers)
            fits = out["gauss2d"]
            failed = fits[~fits["success"].astype(bool)]["shot"].str.rsplit("/", n=1)
            for key, ks in failed.groupby(failed.str[0]):
                if key not in stored:
                    m.set_use(key, "beam", [int(k) for k in ks.str[1]], False)
            return out

        def done(fits):
            if m is self.m:
                self.fits = fits
                self.refresh()
        return self.run_job("Spot fits", work, done)

    def spots(self, estimator):
        """shot_table merged with the fits of one estimator (fitted shots only), or None."""
        if self.m is None or estimator not in self.fits:
            return None
        return shot_table(self.m).merge(self.fits[estimator], on="shot")

    def refresh(self):
        a = self.adapter
        self.machine_label.setText("no machine (browse and evaluate only)" if a is None else
                                   f"{a.interface.get_name()}" + (
                                       f", jitter {a.interface.jitter} σ, εx {geometric(a.interface.emitt_x) * 1e9:.3f} nm, "
                                       f"εy {geometric(a.interface.emitt_y) * 1e12:.2f} pm, σδ {a.interface.SIGMA_DELTA:.1e}"
                                       if a.is_simulation else ""))
        for tab in (self.record_tab, self.browse_tab, self.dispersion_tab, self.emittance_tab):
            tab.refresh()
        self._set_busy()

    def closeEvent(self, event):
        if self.busy:
            QMessageBox.information(self, "Close", "Wait until the running job has finished (or stop it).")
            event.ignore()
            return
        event.accept()
