"""Simulated ATF2 extraction line with chosen emittances.

InterfaceATF2_Ext_RFTrack builds its bunches in private methods with fixed
normalised emittances (5.2 and 0.03 mm·mrad) and rebuilds them on every energy
or intensity change. SimulatedATF2Ext overrides those methods (Python's name
mangling: _InterfaceATF2_Ext_RFTrack__setup_beam<n>), so every bunch uses the
emittances given to the constructor; everything else is the interface's own.
Imports RF-Track.
"""

import RF_Track as rft
from machine_interfaces_atf2.InterfaceATF2_Ext_RFTrack import InterfaceATF2_Ext_RFTrack


class SimulatedATF2Ext(InterfaceATF2_Ext_RFTrack):
    """emitt_x, emitt_y: normalised emittances [mm·mrad]; other arguments as the interface."""

    def __init__(self, emitt_x, emitt_y, **kwargs):
        self.emitt_x, self.emitt_y = float(emitt_x), float(emitt_y)
        super().__init__(**kwargs)                   # builds and tracks the first bunch

    def _bunch(self, pref, population):
        """The interface's bunch (same Twiss, length, energy spread, 2σ cut), own emittances."""
        T = rft.Bunch6d_twiss()
        T.emitt_x, T.emitt_y = self.emitt_x, self.emitt_y
        T.beta_x, T.beta_y = 6.848560987, 2.935758992   # m
        T.alpha_x, T.alpha_y = 1.108024744, -1.907222942
        T.sigma_t = 8                                   # mm/c
        T.sigma_pt = 0.8                                # permille
        self.B0 = rft.Bunch6d_QR(rft.electronmass, population, self.Q, pref, T, self.nparticles, self.sigmaCut)

    def _InterfaceATF2_Ext_RFTrack__setup_beam0(self):      # nominal
        self._bunch(self.Pref, self.population)

    def _InterfaceATF2_Ext_RFTrack__setup_beam1(self):      # energy changed (change_energy)
        self._bunch(self.dfs_test_energy * self.Pref, self.population)

    def _InterfaceATF2_Ext_RFTrack__setup_beam2(self):      # intensity changed (change_intensity)
        self._bunch(self.Pref, self.wfs_test_charge * self.population)
