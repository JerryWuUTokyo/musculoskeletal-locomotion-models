"""Sample static muscle capacity and constrained moment arms in an MFG human MJCF."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from load_model import load_scene, project_patella

HIP = ("hip_flexion", "hip_adduction", "hip_rotation")
COORDS = (*HIP, "knee_angle")
DEEP_RAD = (1.5449624384640046, 0.20179570410544173, -0.4368813730957602)


def poses():
    for deg in range(0, 121, 5):
        yield "knee", deg, np.zeros(3), ("vasmed",)
    hip = [(f, 0, 0) for f in (-15, 0, 15, 30, 45, 60)]
    hip += [(0, a, 0) for a in (-10, 10)] + [(0, 0, r) for r in (-15, 15)]
    hip += [(30, a, r) for a in (-10, 10) for r in (-15, 15)]
    hip += [(-10, 8, -12), (10, -8, 12), (20, 8, 12), (40, -8, -12),
            (50, 8, -12), (65, -8, 12), (75, 8, -12)]
    for angles in hip:
        yield "hip", 0, np.radians(angles), ("glmax1","glmax3")
    for sign, name in ((-1, "deep_minus"), (0, "deep_center"), (1, "deep_plus")):
        angles = np.array(DEEP_RAD)
        angles[0] += sign * 1e-6
        yield name, 0, angles, ("glmax1","glmax3")
    # These two rotations bracket the original cylinder's endpoint crossing.
    for name, rotation in (("cylinder_minus", -.42037094), ("cylinder_plus", -.42037074)):
        yield name, 0, np.array([.2987754268561635,.09638322766168797,rotation]), ("glmax1",)


def effective_derivative(m, d, i, side):
    matrix = np.empty((m.nu, m.nv))
    mj.mju_sparse2dense(matrix, d.actuator_moment, d.moment_rownnz,
                        d.moment_rowadr, d.moment_colind)
    joints = [m.joint(n + "_" + side) for n in COORDS]
    derivative = matrix[i, [j.dofadr[0] for j in joints]].copy()
    knee = joints[-1]
    x = d.qpos[knee.qposadr[0]] - m.qpos0[knee.qposadr[0]]
    for suffix in ("translation1", "translation2", "rotation1"):
        pat = m.joint(f"{knee.name}_beta_{suffix}")
        eq = m.equality(pat.name + "_constraint")
        slope = np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyder(m.eq_data[eq.id, :5]))
        derivative[-1] += matrix[i, pat.dofadr[0]] * slope
    return derivative


def read_model(xml):
    m, d = load_scene(xml)
    rows = []
    for sample, knee, hip, muscles in poses():
        mj.mj_resetData(m, d)
        for side in ("r", "l"):
            for key, value in zip(COORDS, [*hip, np.radians(knee)]):
                d.qpos[m.joint(f"{key}_{side}").qposadr[0]] = value
        project_patella(m, d)
        mj.mj_forward(m, d)
        passive = d.actuator_force.copy()
        d.act[:] = 1.0
        mj.mj_fwdActuation(m, d)
        for muscle in muscles:
            for side in ("r", "l"):
                i = m.actuator(f"{muscle}_{side}").id
                length = d.actuator_length[i]
                lr = m.actuator_lengthrange[i]
                gain = m.actuator_gainprm[i]
                l0 = (lr[1] - lr[0]) / (gain[1] - gain[0])
                lt = lr[0] - l0 * gain[0]
                grad = effective_derivative(m, d, i, side)
                active_force = d.actuator_force[i] - passive[i]
                row = dict(sample=sample, muscle=m.actuator(i).name, knee_deg=knee,
                           **dict(zip((n+"_deg" for n in HIP), np.degrees(hip))),
                           path_m=length, L0_m=l0, LT_m=lt, Lnorm=(length-lt)/l0,
                           lengthrange_min_m=lr[0], lengthrange_max_m=lr[1],
                           range_min=gain[0], range_max=gain[1], F0_N=gain[2], scale=gain[3],
                           lmin=gain[4], lmax=gain[5], vmax=gain[6], fpmax=gain[7], fvmax=gain[8],
                           active_a1_N=-active_force,
                           passive_a0_N=-passive[i], total_a1_N=-d.actuator_force[i])
                for key, arm in zip(COORDS, grad):
                    row["dL_d"+key+"_m_rad"] = arm
                    row["active_"+key+"_a1_Nm"] = arm * active_force
                    row["total_"+key+"_a035_Nm"] = arm * (0.35 * active_force + passive[i])
                rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xml", type=Path, required=True, help="Human MJCF with its referenced assets")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = read_model(args.xml)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(model_file=args.xml.name,
                          model_sha256=hashlib.sha256(args.xml.read_bytes()).hexdigest(),
                          mujoco=mj.__version__, rows=len(rows))))


if __name__ == "__main__":
    main()
