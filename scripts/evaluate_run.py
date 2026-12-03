"""Evaluate a measurement file: spot fits, shot selection, dispersion, Σ0, emittances.

The dispersion is zero unless --dispersion asks for a fit over the used
conditions, which needs at least two different Δf.

The beam moments for Σ0 come from the used conditions at Δf = 0 (nominal);
the transfer matrices from MREF1X to the OTRs from the twiss table stored with
the first of them. Results are printed and stored below
/analysis in the measurement file. Example::

    PYTHONPATH=/opt/FlightSimulator/multi-otr-emittance python scripts/evaluate_run.py run.h5 \\
        --conditions 0 1 2 3 4 --dispersion --bootstrap 200
"""

import argparse
import os

import pandas as pd

from multi_otr_emittance.data import Measurement
from multi_otr_emittance.emittance import (bootstrap, emittances, fit_dispersion, fit_sigma0,
                                           fit_sigma0_constrained, monte_carlo, nominal_moments,
                                           subtract_dispersion, zero_dispersion)
from multi_otr_emittance.imaging import fit_spots, select_shots, shot_table
from multi_otr_emittance.optics import transfer_matrices


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--estimator", default="gauss2d", choices=["gauss2d", "profile1d"])
    ap.add_argument("--conditions", type=int, nargs="+", help="condition indices to use (default all)")
    ap.add_argument("--mode", default="4d", choices=["4d", "2x2d"])
    ap.add_argument("--dispersion", action="store_true", help="fit the dispersion (default: zero)")
    ap.add_argument("--sigma-delta", type=float, default=7.5e-4)
    ap.add_argument("--constrained", action="store_true", help="Cholesky fit (Σ0 positive definite)")
    ap.add_argument("--bootstrap", type=int, default=0, help="number of bootstrap samples")
    ap.add_argument("--refit", action="store_true", help="redo the spot fits even if stored")
    args = ap.parse_args()

    m = Measurement.open(args.file)
    spots = shot_table(m).merge(fit_spots(m, args.estimator, os.cpu_count(), args.refit), on="shot")
    sel = select_shots(spots)
    m.write_analysis(f"selection_{args.estimator}", sel)

    delta_f = {c.index: c.delta_f_khz for c in m.conditions()}
    used = args.conditions or sorted(delta_f)
    nominal = [c for c in used if delta_f[c] == 0]
    if not nominal:
        raise SystemExit("no used condition at Δf = 0 for the beam moments")
    sp = spots[sel["selected"] & spots["condition"].isin(used)].reset_index(drop=True)
    matrices = transfer_matrices(m.optics(nominal[0])[1], sorted(sp["screen"].unique()))
    print(f"{m.path.name}: {len(spots)} shots, {len(sp)} used; conditions {used}, nominal {nominal}")
    print(sel["reason"][sel["reason"] != ""].value_counts().to_string())

    screens = sorted(matrices)

    def run(s):
        """The evaluation steps; returns dispersion, moments, fit and emittances."""
        disp = fit_dispersion(s) if args.dispersion else zero_dispersion(screens)
        moments = subtract_dispersion(nominal_moments(s, nominal), disp, args.sigma_delta)
        fit = (fit_sigma0_constrained if args.constrained else fit_sigma0)(moments, matrices, args.mode)
        return dict(dispersion=disp, moments=moments, fit=fit, emittances=emittances(fit.sigma0))

    res = run(sp)
    fit = res["fit"]
    pd.set_option("display.width", 160)
    print(f"\nDispersion [m] ({'fitted' if args.dispersion else 'zero'}):\n", res["dispersion"].to_string(index=False))
    print("\nDispersion-corrected moments [m²]:\n",
          res["moments"][["screen", "n", "sxx", "e_sxx", "sxy", "e_sxy", "syy", "e_syy"]].to_string(index=False))
    print(f"\nfit {fit.mode}{' constrained' if fit.constrained else ''}: "
          f"condition number {fit.condition_number:.3g}, positive definite: {fit.positive_definite}")
    print("Σ0 =\n", fit.sigma0)

    tables = {"monte carlo": monte_carlo(fit, rng=0)}
    if args.bootstrap:
        tables["bootstrap"] = bootstrap(sp, lambda s: run(s)["emittances"], n=args.bootstrap, rng=0)
    result = pd.concat(tables, names=["method", "quantity"]).reset_index()
    print("\n", result.to_string(index=False))
    m.write_analysis(f"emittance_{args.estimator}_{args.mode}", result, dict(
        conditions=used, nominal=nominal, dispersion=res["dispersion"].to_dict("list"),
        sigma_delta=args.sigma_delta,
        constrained=args.constrained, optics_condition=nominal[0],
        sigma0=fit.sigma0.tolist()))


if __name__ == "__main__":
    main()
