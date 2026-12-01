"""Check held recordings against actual target coordinate limits after MFG remapping."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

ENTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENTRY))
from load_model import MODEL_XML
from references import remap_mfg_reference

TOL = 1e-10
CLIPS = ("Walk_Comfortable_005", "Run_Comfortable_099")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def report_group(model, coords, poses):
    rows = {}
    any_frame = np.zeros(len(poses), dtype=bool)
    for jid in coords:
        name = model.joint(jid).name
        if not model.jnt_limited[jid]:
            raise ValueError(f"Expected finite limits for {name}")
        lo, hi = model.jnt_range[jid]
        angles = poses[:, model.jnt_qposadr[jid]]
        below, above = lo - angles, angles - hi
        err = np.maximum(below, above)
        mask = err > TOL
        any_frame |= mask
        angular = model.jnt_type[jid] == mj.mjtJoint.mjJNT_HINGE
        scale, unit = (180 / np.pi, "deg") if angular else (1000, "mm")
        k = int(err.argmax())
        rows[name] = {
            "unit": unit,
            "allowed": [float(scale * lo), float(scale * hi)],
            "observed": [float(scale * angles.min()), float(scale * angles.max())],
            "frames_below": int((below > TOL).sum()),
            "frames_above": int((above > TOL).sum()),
            "frames_out_of_range": int(mask.sum()),
            "max_excess": float(scale * max(err[k], 0.0)),
            "max_frame_zero_based": k if mask.any() else None,
        }
    return {
        "joints": len(rows),
        "any_frame_count": int(any_frame.sum()),
        "joints_outside": [n for n, r in rows.items() if r["frames_out_of_range"]],
        "by_joint": rows,
    }, any_frame


def coupling_errors(target, poses, velocities):
    """Native joint-constraint position residual and constraint Jacobian times native speed."""
    result = {"angle_rad": 0.0, "distance_m": 0.0, "angular_speed_rad_s": 0.0, "linear_speed_m_s": 0.0}
    data = mj.MjData(target)
    for q, v in zip(poses, velocities):
        data.qpos[:], data.qvel[:] = q, v
        mj.mj_fwdPosition(target, data)
        residual_vel = np.zeros(data.nefc)
        mj.mj_mulJacVec(target, data, residual_vel, v)
        eqrows = np.flatnonzero(data.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY)
        if len(eqrows) != 14:
            raise ValueError("Missing joint coupling")
        is_hinge = target.jnt_type[target.eq_obj1id[data.efc_id[eqrows]]] == mj.mjtJoint.mjJNT_HINGE
        for mask, kpos, kvel in [
            (is_hinge, "angle_rad", "angular_speed_rad_s"),
            (~is_hinge, "distance_m", "linear_speed_m_s"),
        ]:
            rows = eqrows[mask]
            result[kpos] = max(result[kpos], float(abs(data.efc_pos[rows]).max()))
            result[kvel] = max(result[kvel], float(abs(residual_vel[rows]).max()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--workstation", type=Path, required=True, help="Directory containing walking.py and inputs/"
    )
    p.add_argument("--source-mfg", type=Path, help="Defaults to the workstation's original input MJCF")
    p.add_argument("--model", type=Path, default=MODEL_XML)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.workstation.resolve()))
    import walking

    if Path(walking.__file__).resolve().parent != a.workstation.resolve():
        raise RuntimeError("Unexpected source reference reader")
    orig = a.source_mfg or a.workstation / "inputs/MFG_Raj2015_V11.xml"
    source = mj.MjModel.from_xml_path(str(orig))
    target = mj.MjModel.from_xml_path(str(a.model))
    dependent = set(target.eq_obj1id[target.eq_type == mj.mjtEq.mjEQ_JOINT].tolist())
    independent = [
        i
        for i in range(target.njnt)
        if i not in dependent and target.jnt_type[i] != mj.mjtJoint.mjJNT_FREE
    ]
    assert len(independent) == 40 and len(dependent) == 14
    measurements = {}
    for name in CLIPS:
        clip = a.workstation / "inputs" / (name + ".npz")
        srcq, srcv = walking.reference(source, clip)
        q, v = remap_mfg_reference(source, target, srcq, srcv)
        for jid in independent:
            old = source.joint(target.joint(jid).name)
            np.testing.assert_allclose(
                q[:, target.jnt_qposadr[jid]] - target.qpos0[target.jnt_qposadr[jid]],
                srcq[:, old.qposadr[0]] - source.qpos0[old.qposadr[0]],
                atol=1e-12,
                rtol=0,
            )
        ix, ir = report_group(target, independent, q)
        dx, dr = report_group(target, sorted(dependent), q)
        errors = coupling_errors(target, q, v)
        if max(errors.values()) > 1e-11:
            raise ValueError(f"{name} failed kinematic coupling verification: {errors}")
        measurements[name] = {
            "clip_sha256": digest(clip),
            "frames": len(q),
            "any_frame_count": int((ir | dr).sum()),
            "first_to_last_span_s": (len(q) - 1) * 0.01,
            "independent": ix,
            "dependent": dx,
            "max_native_equality_residual": errors,
        }
        print(name, len(q), ix["any_frame_count"], dx["any_frame_count"], errors)
    out = {
        "mujoco": mj.__version__,
        "xml_sha256": digest(a.model),
        "source_mfg_sha256": digest(orig),
        "workstation_reference_reader_sha256": digest(Path(walking.__file__)),
        "remap_sha256": digest(ENTRY / "references.py"),
        "protocol": "All samples of each archived 100 Hz qpos recording, walking.reference then remap_mfg_reference; 40 independent coordinates retained, 14 dependent values projected. No clipping, no policy and no stepping. Native scalar limit count threshold is 1e-10 rad or m. Zero-based frame indices.",
        "clips": measurements,
    }
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
