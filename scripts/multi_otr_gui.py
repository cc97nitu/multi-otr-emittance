"""Multi-OTR Emittance GUI, without command-line arguments.

The machine (ATF2 extraction line simulated or real, or none) is chosen in the
GUI at start and with Machine…; files with New… / Open…::

    /opt/FlightSimulator/.venv-tutorials/bin/python /opt/FlightSimulator/multi-otr-emittance/scripts/multi_otr_gui.py

Needs the Flight Simulator machine interfaces (machine_interfaces,
machine_interfaces_atf2) importable only for recording.
"""

import locale
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the multi_otr_emittance package

from PyQt6.QtCore import QTimer                                    # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox              # noqa: E402

from multi_otr_emittance.gui.main_window import MainWindow         # noqa: E402


def _report(kind, error, tb):
    """Unhandled errors in the GUI: show them instead of aborting (PyQt6's default)."""
    traceback.print_exception(kind, error, tb)
    QMessageBox.critical(None, "Error", f"{kind.__name__}: {error}")


def main():
    app = QApplication(sys.argv)
    # Qt sets the C library's number format to the system locale (decimal comma in e.g. de_DE);
    # RF-Track parses its lattice file with C functions and would read "0.5" as 0
    locale.setlocale(locale.LC_NUMERIC, "C")
    sys.excepthook = _report
    window = MainWindow()
    window.show()
    QTimer.singleShot(0, window.choose_machine)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
