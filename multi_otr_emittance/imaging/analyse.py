"""Per-shot tables of a measurement and shot selection.

Three steps, joined on the column "shot" (<insertion key>/<frame index>):

- shot_table(m): what the file says about each beam frame (condition, Δf, time,
  charges, use flag); cheap, read fresh whenever the flags may have changed.
- fit_spots(m, estimator): spot fits of all beam frames, stored below /analysis
  and extended with the insertions recorded since.
- select_shots(spots): which shots enter the evaluation.

correct_rotation(spots, angles) then turns the fits from camera to beam axes.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..data.measurement import Measurement
from ..data.model import delta_from_delta_f
from .fits import ESTIMATORS, subtract_background

SATURATION = 4095            # 12-bit camera
FIT_COLUMNS = ["shot", "frac_saturated", "x", "y", "sxx", "sxy", "syy", "success", "message"]
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def shot_table(m: Measurement) -> pd.DataFrame:
    """One row per beam frame: shot, key, k, screen, condition, delta_f_khz, delta, time,
    use, and one charge column per ICT (charge_<name>)."""
    conditions = {c.index: c.delta_f_khz for c in m.conditions()}
    icts = m.run_info.ict_names
    rows = []
    for ins in m.insertions():
        df = conditions[ins.condition]
        for k, fr in enumerate(ins.beam):
            row = dict(shot=f"{ins.key}/{k}", key=ins.key, k=k, screen=ins.screen, condition=ins.condition,
                       delta_f_khz=df, delta=float(delta_from_delta_f(df)), time=fr.time, use=fr.use)
            row.update({f"charge_{n}": q for n, q in zip(icts, fr.charge)})
            rows.append(row)
    return pd.DataFrame(rows, columns=["shot", "key", "k", "screen", "condition", "delta_f_khz", "delta", "time",
                                       "use"] + [f"charge_{n}" for n in icts])


def fit_spots(m: Measurement, estimator="gauss2d", workers=1, refit=False) -> pd.DataFrame:
    """Spot fits of all beam frames: shot, frac_saturated, x, y, sxx, sxy, syy, success, message.

    Each beam frame minus the mean of its insertion's used background frames.
    Stored as /analysis/spots_<estimator>; only insertions without a stored fit
    are fitted, unless refit.
    """
    name = f"spots_{estimator}"
    done = m.read_analysis(name)[0] if name in m.analysis_names() and not refit else None
    fitted = set() if done is None else {s.rsplit("/", 1)[0] for s in done["shot"]}
    todo = [i for i in m.insertions() if i.key not in fitted]
    if not todo:
        return done if done is not None else pd.DataFrame(columns=FIT_COLUMNS)
    jobs = [(str(m.path), i.key, i.h_um_per_px * 1e-6, i.v_um_per_px * 1e-6, ESTIMATORS[estimator],
             np.array([f.use for f in i.background], bool)) for i in todo]
    results = _parallel(jobs, workers) if workers > 1 and len(jobs) > 1 else [_fit_insertion(j) for j in jobs]
    new = pd.DataFrame([dict(shot=f"{ins.key}/{k}", **res) for ins, fits in zip(todo, results)
                        for k, res in enumerate(fits)], columns=FIT_COLUMNS)
    table = new if done is None else pd.concat([done, new], ignore_index=True)
    m.write_analysis(name, table, {"estimator": estimator})
    return table


def _parallel(jobs, workers):
    """Fresh worker processes with one BLAS thread each (otherwise they oversubscribe)."""
    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    os.environ.update(dict.fromkeys(_THREAD_VARS, "1"))
    try:
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
            return list(pool.map(_fit_insertion, jobs))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _fit_insertion(job):
    path, key, h, v, fit, background_use = job
    m = Measurement(path)
    background = m.images(key, "background")[background_use]
    out = []
    for raw in m.images(key, "beam"):
        res = fit(subtract_background(raw, background), h, v)
        out.append(dict(frac_saturated=_saturated_in_spot(raw, res, h, v), **res))
    return out


def _saturated_in_spot(raw, res, h, v):
    """Fraction of saturated pixels within ±1σ of the fitted spot (whole image if the
    fit failed); isolated hot pixels elsewhere do not matter."""
    sat = raw >= SATURATION
    if res["success"]:
        mx, my, sx, sy = res["x"] / h, res["y"] / v, np.sqrt(res["sxx"]) / h, np.sqrt(res["syy"]) / v
        sat = sat[max(0, int(my - sy)):int(my + sy) + 1, max(0, int(mx - sx)):int(mx + sx) + 1]
    return float(sat.mean()) if sat.size else 0.0


def select_shots(spots: pd.DataFrame, max_saturated_frac=0.1) -> pd.DataFrame:
    """Shots entering the evaluation: columns shot, selected, reason (not used, fit failed,
    saturated). spots: shot_table merged with fit_spots."""
    reason = np.select([~spots["use"].astype(bool), ~spots["success"].astype(bool),
                        spots["frac_saturated"] > max_saturated_frac],
                       ["not used", "fit failed", "saturated"], "")
    return pd.DataFrame({"shot": spots["shot"], "selected": reason == "", "reason": reason})


def correct_rotation(spots: pd.DataFrame, angles) -> pd.DataFrame:
    """Centroids and second moments in beam axes, for cameras rotated by angles {screen: θ [rad]}.

    θ as from atf2-otr-calibration: the image is the beam turned counterclockwise by θ,
    so (x, y) and Σ are turned back by −θ. Without Σxy (profile1d) the moments of a
    rotated screen become NaN; the centroids are still corrected.
    """
    out = spots.copy()
    theta = spots["screen"].map(angles).fillna(0.0).to_numpy(float)
    on = theta != 0                                  # the other rows stay exactly as fitted
    c, s = np.cos(theta[on]), np.sin(theta[on])
    x, y, xx, xy, yy = (spots.loc[on, k].to_numpy(float) for k in ("x", "y", "sxx", "sxy", "syy"))
    out.loc[on, "x"], out.loc[on, "y"] = c * x + s * y, c * y - s * x
    out.loc[on, "sxx"] = c * c * xx + 2 * c * s * xy + s * s * yy
    out.loc[on, "sxy"] = (c * c - s * s) * xy + c * s * (yy - xx)
    out.loc[on, "syy"] = s * s * xx - 2 * c * s * xy + c * c * yy
    return out
