"""Reproduce the static glmax3 calibration and vasmed choice from the native samples."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

DONORS = ("Rajagopal2016", "RajagopalLaiUhlrich2023")
COORDS = ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle")
FLEX_TRAIN = (-15, 0, 15, 30, 45, 60)
GAIN = ("range_min", "range_max", "F0_N", "scale", "lmin", "lmax", "vmax", "fpmax", "fvmax")


def read_native(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in set(row) - {"sample", "muscle"}:
            row[key] = float(row[key])
        if row["sample"] == "hip":
            row["sample"] = "hip_" + "_".join(str(round(row[key + "_deg"])) for key in COORDS[:3])
        elif row["sample"] == "knee":
            row["sample"] = "knee_" + str(round(row["knee_deg"]))
    return {(r["sample"], r["muscle"]): r for r in rows}


def read_donors(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        rows = json.load(stream)["results"]
    return {d: {(r["sample"], r["muscle"]): r for r in rows if r["source"] == d} for d in DONORS}


def calibration(old, original, donors):
    # Six single-axis sagittal poses. No mixed-angle pose enters calibration.
    keys = [(f"hip_{f}_0_0", "glmax3_r") for f in FLEX_TRAIN]
    path = np.array([old[k]["path_m"] for k in keys])
    native = old[keys[0]]
    gain = np.array([native[k] for k in GAIN])
    ref = [[d[k] for k in keys] for d in donors.values()]
    norm = np.array([[r["static"]["1.0"]["normalized_fiber_length"] for r in rs] for rs in ref])
    active = np.array([[r["active_static_a1_N"] / r["max_isometric_force_N"] for r in rs] for rs in ref])
    passive = np.array([[r["static"]["0.0"]["passive_elastic_tendon_axis_N"] / r["max_isometric_force_N"]
                         for r in rs] for rs in ref])
    slope, intercept = np.polyfit(path, norm.mean(axis=0), 1)
    l0, lt = 1 / slope, -intercept / slope
    lengthrange = np.array([path.min(), path.max()])
    gain[:2] = (lengthrange - lt) / l0

    def residual(shape):
        gain[[4, 5, 7]] = shape
        a = np.array([-mj.mju_muscleGain(l, 0, lengthrange, 1, gain) / gain[2] for l in path])
        p = np.array([-mj.mju_muscleBias(l, lengthrange, 1, gain) / gain[2] for l in path])
        return np.concatenate(((a - active).ravel(), (p - passive).ravel()))

    # Both models and both force components carry equal weight. F0, velocity law and path stay fixed.
    fit = least_squares(residual, [0.5, 1.9, native["fpmax"]], bounds=([0.05, 1.1, 0.05], [0.95, 3.51, 2]))
    gain[[4, 5, 7]] = fit.x

    # Only select between the two pre-existing MFG shapes on the ascending limb.
    # 15-degree increments form the selection set. The interleaved angles are held out.
    knee_keys = [(f"knee_{angle}", "vasmed_r") for angle in range(0, 121, 15)]
    knee_row = old[knee_keys[0]]
    knee_gain = np.array([knee_row[k] for k in GAIN])
    knee_lr = np.array([knee_row["lengthrange_min_m"], knee_row["lengthrange_max_m"]])
    scores = {}
    for side in ("r", "l"):
        candidate_lmin = original[("knee_0", "vasmed_" + side)]["lmin"]
        knee_gain[4] = candidate_lmin
        errors = []
        for donor in donors.values():
            for k in knee_keys:
                actual = -mj.mju_muscleGain(old[k]["path_m"], 0, knee_lr, 1, knee_gain) / knee_gain[2]
                errors.append(actual - donor[k]["active_static_a1_N"] / donor[k]["max_isometric_force_N"])
        scores[side] = {"source_lmin": candidate_lmin, "normalized_active_rmse": float(np.sqrt(np.mean(np.square(errors))))}
    best = min(scores, key=lambda s: scores[s]["normalized_active_rmse"])
    return {"glmax3": {"sagittal_calibration_deg": list(FLEX_TRAIN), "L0_effective_m": l0, "LT_effective_m": lt,
                       "lengthrange_m": lengthrange.tolist(), "gainprm_and_biasprm": gain.tolist(),
                       "fit_independent_scalars": 5,
                       "normalization": "Mean of the two static a=1 donor normalized fiber lengths; linear regression versus MFG whole path. The path endpoints encode the fitted affine mapping.",
                       "shape": "Minimize equal-weight squared errors in active and passive tendon-axis forces, each divided by its own F0. Passive uses the elastic component at requested zero activation."},
            "vasmed": {"selection_knee_deg": list(range(0, 121, 15)), "candidates": scores, "selected_lmin": scores[best]["source_lmin"]}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--donors", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = calibration(read_native(a.previous), read_native(a.original), read_donors(a.donors))
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
