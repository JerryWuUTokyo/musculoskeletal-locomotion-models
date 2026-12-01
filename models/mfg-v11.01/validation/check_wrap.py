"""Evaluate the bilateral glmax1 sphere-wrap guard using native MuJoCo states."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_DIR))
from load_model import load_muscle_model, project_patella


HIP_JOINTS = ("hip_flexion", "hip_adduction", "hip_rotation")
SIDES = ("r", "l")
# Full-precision independent coordinates of the predecessor's right-hip witness.
DEEP_RAD = np.array([1.5449624384640046, 0.20179570410544173, -0.4368813730957602])
GUARD_M = 0.003


def ray_geometry(p2, center, p3):
    """Distance of P3 from the ray starting at C and pointing away from P2."""
    ray = center - p2
    norm = np.linalg.norm(ray)
    if norm == 0:
        raise ValueError("P2 and wrap center coincide")
    direction = ray / norm
    offset = p3 - center
    projected = float(offset @ direction)
    transverse = float(np.linalg.norm(offset - projected * direction))
    gap = float(np.linalg.norm(offset - max(0., projected) * direction))
    return {
        "axial_projection_m": projected,
        "transverse_distance_to_line_m": transverse,
        "distance_to_antipodal_ray_m": gap,
        "on_opposite_side_of_center": projected > 0,
        "in_3mm_guard": projected > 0 and gap <= GUARD_M,
    }


def wrap_geometry(model, data, side):
    """Read the guard from an existing state after mj_forward, without advancing it."""
    geom = model.geom(f"Gmax1_at_pelvis_{side}_wrap")
    p2 = data.site_xpos[model.site(f"glmax1_{side}-P2").id]
    p3 = data.site_xpos[model.site(f"glmax1_{side}-P3").id]
    center = data.geom_xpos[geom.id]
    return {
        "P2_world_m": p2.tolist(),
        "C_world_m": center.tolist(),
        "P3_world_m": p3.tolist(),
        **ray_geometry(p2, center, p3),
        "sphere_radius_m": float(geom.size[0]),
        "P3_clearance_from_surface_m": float(np.linalg.norm(p3 - center) - geom.size[0]),
    }


def measure(model, angles, activation):
    """Reset to neutral and apply the three signed hip coordinates on both sides."""
    data = mj.MjData(model)
    for side in SIDES:
        for name, value in zip(HIP_JOINTS, angles):
            joint = model.joint(f"{name}_{side}")
            if joint.limited[0] and not joint.range[0] <= value <= joint.range[1]:
                raise ValueError(f"{joint.name}={value:g} rad is outside {joint.range} rad")
            data.qpos[joint.qposadr[0]] = value
    project_patella(model, data)
    data.act[:] = activation
    data.ctrl[:model.na] = activation
    servo_qpos = model.jnt_qposadr[model.actuator_trnid[model.na:, 0]]
    data.ctrl[model.na:] = data.qpos[servo_qpos]
    mj.mj_forward(model, data)

    moments = np.empty((model.nu, model.nv))
    mj.mju_sparse2dense(moments, data.actuator_moment, data.moment_rownnz,
                        data.moment_rowadr, data.moment_colind)
    sides = {}
    for side in SIDES:
        muscle = f"glmax1_{side}"
        aid = model.actuator(muscle).id
        dofs = [model.joint(f"{name}_{side}").dofadr[0] for name in HIP_JOINTS]
        force = float(data.actuator_force[aid])
        sides[side] = {
            **wrap_geometry(model, data, side),
            "actuator_length_m": float(data.actuator_length[aid]),
            "actuator_force_N": force,
            "dlength_dq_m_per_rad": moments[aid, dofs].tolist(),
            "single_muscle_torque_Nm": (moments[aid, dofs] * force).tolist(),
            "delivered_all_actuators_torque_Nm": data.qfrc_actuator[dofs].tolist(),
        }
    return {"hip_angles_rad": angles.tolist(), "hip_angles_deg": np.rad2deg(angles).tolist(),
            "sides": sides}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR / "build")
    parser.add_argument("--hip-deg", type=float, nargs=3, metavar=("FLEX", "ADD", "ROT"),
                        help="Test only this pose, using signed native joint coordinates on each side")
    parser.add_argument("--epsilon-rad", type=float, default=1e-6,
                        help="Flexion perturbation around the deep witness in the default suite")
    parser.add_argument("--activation", type=float, default=.35, help="Static act on all muscles")
    parser.add_argument("--output", type=Path, help="Write JSON to this file (default: stdout)")
    args = parser.parse_args()
    if not 0 <= args.activation <= 1:
        parser.error("activation must lie in [0, 1]")
    if not np.isfinite(args.epsilon_rad) or args.epsilon_rad <= 0:
        parser.error("epsilon-rad must be positive and finite")

    xml = args.model_dir / "mfg-v11.01.xml"
    model = load_muscle_model(xml)
    if args.hip_deg is None:
        delta = np.array([args.epsilon_rad, 0., 0.])
        poses = {"neutral": np.zeros(3), "deep_minus": DEEP_RAD - delta,
                 "deep_center": DEEP_RAD, "deep_plus": DEEP_RAD + delta}
    else:
        poses = {"requested": np.deg2rad(args.hip_deg)}
    try:
        cases = {name: measure(model, angles, args.activation) for name, angles in poses.items()}
    except ValueError as error:
        parser.error(str(error))
    report = {
        "model_xml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        "mujoco_version": mj.__version__,
        "number_of_controls": model.nu,
        "hip_coordinate_order": HIP_JOINTS,
        "state": {"activation": args.activation, "velocity": "all zero", "fresh_MjData_per_pose": True},
        "guard_m": GUARD_M,
        "guard_basis": "The predecessor local scan found a maximum flagged ray distance of 1.715 mm. "
                       "3 mm is an empirical warning for this sphere geometry.",
        "cases": cases,
    }
    if args.hip_deg is None:
        report["epsilon_rad"] = args.epsilon_rad
        report["deep_plus_minus_glmax1_flex_torque_difference_Nm"] = {
            side: cases["deep_plus"]["sides"][side]["single_muscle_torque_Nm"][0]
                  - cases["deep_minus"]["sides"][side]["single_muscle_torque_Nm"][0]
            for side in SIDES
        }
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
