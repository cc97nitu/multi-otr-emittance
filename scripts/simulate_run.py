"""Measurement on the simulated ATF2 extraction line: a plain loop over Δf.

For each Δf: set the energy; for a new Δf store the condition with the read-back
quadrupole strengths and their twiss table (a Δf seen before adds to its
condition); then record one insertion per OTR. Needs the machine interfaces,
RF-Track and cpymad::

    P=/opt/FlightSimulator
    PYTHONPATH=$P/multi-otr-emittance:$P/machine-interfaces:$P/machine-interfaces/backends/atf2 \\
        $P/.venv-tutorials/bin/python scripts/simulate_run.py --out sim.h5
"""

import argparse

from multi_otr_emittance.acquisition import ATF2ExtAdapter
from multi_otr_emittance.data import Measurement
from multi_otr_emittance.data.measurement import default_path
from multi_otr_emittance.optics import twiss


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="measurement file (default: new file in the data folder)")
    ap.add_argument("--delta-f", type=float, nargs="+", default=[0, 4, -4, 0], help="ramp offsets [kHz]")
    ap.add_argument("--shots", type=int, default=10, help="beam frames per insertion")
    ap.add_argument("--background", type=int, default=2, help="background frames per insertion")
    ap.add_argument("--jitter", type=float, default=0.3, help="beam jitter in units of σ")
    ap.add_argument("--nparticles", type=int, default=5000, help="macro-particles per bunch")
    args = ap.parse_args()

    from machine_interfaces_atf2.InterfaceATF2_Ext_RFTrack import InterfaceATF2_Ext_RFTrack
    adapter = ATF2ExtAdapter(InterfaceATF2_Ext_RFTrack(jitter=args.jitter, nparticles=args.nparticles))
    m = Measurement.create(args.out or default_path(True), adapter.run_info(
        comment=f"simulate_run.py, jitter={args.jitter}, nparticles={args.nparticles}"))
    try:
        for delta_f in args.delta_f:
            adapter.set_energy_offset(delta_f)
            cond = m.condition(delta_f)
            if cond is None:
                cond = m.add_condition(delta_f, beam_settings=adapter.beam_settings())
                k1l = adapter.quadrupoles()
                m.add_optics(cond, k1l, twiss(k1l))
            for screen in adapter.screens():
                key = m.add_insertion(cond, adapter.record_insertion(screen, args.shots, args.background))
                print(key)
    finally:
        adapter.interface.reset_energy()
    print(f"written: {m.path}")


if __name__ == "__main__":
    main()
