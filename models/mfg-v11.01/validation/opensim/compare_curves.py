"""Compare checked-in static mechanics measurements and draw the donor comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibrate_curves import COORDS, DONORS, FLEX_TRAIN, read_native, read_donors

NEW_HIP = ((-10, 8, -12), (10, -8, 12), (20, 8, 12), (40, -8, -12),
           (50, 8, -12), (65, -8, 12), (75, 8, -12))
FIRST_HELD = [(0, a, 0) for a in (-10, 10)] + [(0, 0, r) for r in (-15, 15)]
FIRST_HELD += [(30, a, r) for a in (-10, 10) for r in (-15, 15)]


def hip_label(triplet):
    return "hip_" + "_".join(map(str, triplet))


def metrics(row, donor=False):
    if donor:
        arm = np.array([row["dL_dq_m_rad"][k] for k in COORDS])
        fmax = row["max_isometric_force_N"]
        active = row["active_static_a1_N"]
        passive = row["static"]["0.0"]["passive_elastic_tendon_axis_N"]
        total035 = row["static"]["0.35"]["total_tendon_N"]
        norm = row["static"]["1.0"]["normalized_fiber_length"]
    else:
        arm = np.array([row["dL_d"+k+"_m_rad"] for k in COORDS])
        fmax = row["F0_N"]
        active, passive = row["active_a1_N"], row["passive_a0_N"]
        total035 = .35 * active + passive
        norm = row["Lnorm"]
    return {"path_m": row["path_m"], "normalized_fiber_length_a1": norm,
            "active_a1_N": active, "passive_elastic_N": passive, "total_a035_N": total035,
            "active_a1_over_F0": active / fmax, "passive_elastic_over_F0": passive / fmax,
            "total_a035_over_F0": total035 / fmax,
            **dict(zip(("dL_d"+k+"_m_rad" for k in COORDS), arm)),
            **dict(zip(("total_a035_"+k+"_Nm" for k in COORDS), -arm * total035)),
            **dict(zip(("active_a1_"+k+"_Nm" for k in COORDS), -arm * active))}


def difference_stats(samples, muscle, native, reference):
    m = [metrics(native[(s, muscle)]) for s in samples]
    o = [metrics(reference[(s, muscle)], donor=True) for s in samples]
    result = {}
    for key in m[0]:
        err = np.array([a[key] - b[key] for a, b in zip(m, o)])
        result[key] = {"rmse": float(np.sqrt(np.mean(err**2))), "max_abs": float(np.max(abs(err)))}
    return result


def wrap_delta(table, donor, lo, hi):
    right = "glmax1_r"
    a, b = [metrics(table[(s, right)], donor) for s in (lo, hi)]
    fields = ("path_m", "dL_dhip_flexion_m_rad", "dL_dhip_rotation_m_rad","total_a035_hip_flexion_Nm")
    return {f: float(b[f] - a[f]) for f in fields}


def make_summary(previous, release, original, donors):
    sections = {"vasmed": {
        "selection_9": [f"knee_{f}" for f in range(0, 121, 15)],
        "interleaved_16": [f"knee_{f}" for f in range(0, 121, 5) if f % 15],
        "near_extension_4": [f"knee_{f}" for f in (5, 10, 20, 25)],
        "interleaved_ge45_10": [f"knee_{f}" for f in range(45, 121, 5) if f % 15]},
        "glmax3": {"fit_sagittal_6": [hip_label([f, 0, 0]) for f in FLEX_TRAIN],
                   "heldout_8": [hip_label(h) for h in FIRST_HELD],
                   "additional_heldout_7": [hip_label(h) for h in NEW_HIP]}}
    out = {"conventions": "CPU native static states. Positive cable tension. dL/dq uses each model's coupled kinematics. Single-muscle signed torque = -tension * dL/dq; no net joint or servo torque. F0 normalization uses each model's own maximum isometric parameter.",
           "angle_sets": sections, "donor_error": {}, "selected_poses": {}, "right_left_abs_max_release": {},
           "glmax1_wrap_signed_plus_minus_minus": {}}
    all_tables = {"original": original, "previous": previous, "release": release, **donors}
    for name, table in all_tables.items():
        os = name in donors
        out["glmax1_wrap_signed_plus_minus_minus"][name] = {
            "deep_hip": wrap_delta(table, os, "deep_minus", "deep_plus"),
            "original_cylinder_endpoint": wrap_delta(table, os, "cylinder_minus", "cylinder_plus")}
        out["selected_poses"][name] = {
            sample+"_"+muscle: metrics(table[(sample, muscle)], os) for sample, muscle in
            (("deep_center", "glmax3_r"), ("deep_minus", "glmax1_r"), ("deep_plus", "glmax1_r"),
             ("knee_0", "vasmed_r"), ("knee_0", "vasmed_l"), ("hip_0_0_0", "glmax3_r"))}
    for muscle, sets in sections.items():
        out["donor_error"][muscle] = {}
        for side in ("r", "l"):
            label = muscle + "_" + side
            out["donor_error"][muscle][side] = {
                name: {refname: {model: difference_stats(poses, label, table, ref)
                                  for model, table in (("original", original), ("previous", previous), ("release", release))}
                       for refname, ref in donors.items()} for name, poses in sets.items()}
        keys = [k for k in release if k[1] == muscle + "_r"]
        out["right_left_abs_max_release"][muscle] = {
            f: max(abs(metrics(release[k])[f] - metrics(release[k[0], muscle+"_l"])[f]) for k in keys)
            for f in ("path_m", "active_a1_N", "passive_elastic_N", "total_a035_hip_flexion_Nm",
                      "total_a035_knee_angle_Nm")}
    return out


def plot(previous, release, donors, path):
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.5))
    series = [(previous, "Prior MFG", "#808080", "--"), (release, "MFG v11.01", "#00796a", "-"),
              (donors[DONORS[0]], "OpenSim 2016", "#375b9b", "-."), (donors[DONORS[1]], "OpenSim 2023", "#a9531a", ":")]
    for i, muscle in enumerate(("vasmed_r", "glmax3_r")):
        knee = i == 0
        deg = list(range(0, 121, 5)) if knee else list(FLEX_TRAIN)
        labels = [f"knee_{f}" if knee else hip_label((f, 0, 0)) for f in deg]
        joint = "knee_angle" if knee else "hip_flexion"
        for j, (field, unit) in enumerate((("active_a1_N", "Active tension at a=1 (N)"),
                                           ("passive_elastic_N", "Passive elastic tension (N)"),
                                           ("total_a035_"+joint+"_Nm", "Single-muscle torque at a=0.35 (N m)"))):
            ax = axes[i, j]
            for ix, (tab, name, color, style) in enumerate(series):
                y = [metrics(tab[(s, muscle)], ix >= 2)[field] for s in labels]
                ax.plot(deg, y, style, label=name, color=color, linewidth=2.0 if ix==1 else 1.6,
                        marker="o" if not knee else None, markersize=3)
            ax.set_title(unit, fontsize=10)
            ax.set_xlabel("Knee flexion (deg)" if knee else "Hip flexion (deg)")
            ax.grid(alpha=.18)
        axes[i, 0].set_ylabel("Vastus medialis" if knee else "Gluteus maximus 3")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .935), h_pad=2)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "release", "original", "donors", "output", "figure"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    previous, release, original = [read_native(f) for f in (a.previous, a.release, a.original)]
    donors = read_donors(a.donors)
    # The OpenSim sampler calls the seven later poses "holdout" in its native output.
    for reference in donors.values():
        for h in NEW_HIP:
            for muscle in ("glmax3", "glmax1"):
                for side in ("r", "l"):
                    label = hip_label(h)
                    m = muscle + "_" + side
                    reference[(label, m)] = reference[(label.replace("hip_", "holdout_"), m)]
    out = make_summary(previous, release, original, donors)
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    plot(previous, release, donors, a.figure)


if __name__ == "__main__":
    main()
