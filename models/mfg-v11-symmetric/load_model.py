"""Load the prepared symmetric MFG model in the evaluated muscle-control mode."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np


def load_muscle_model(xml):
    """Apply the MFG muscle-mode filter before compiling the scene."""
    xml = Path(xml)
    spec = mj.MjSpec.from_file(str(xml.resolve()))
    lower = [act for act in spec.actuators if act.group == 1]
    if len(lower) != 14:
        raise ValueError(f"{xml.name}: expected 14 lower position servos, found {len(lower)}")
    for actuator in lower:
        spec.delete(actuator)
    return spec.compile()


def project_patella(model, data):
    """Initialize the six constrained knee coordinates and their tangent velocities."""
    for side in ("r", "l"):
        knee = model.joint("knee_angle_" + side)
        qadr = knee.qposadr[0]
        knee_angle = data.qpos[qadr] - model.qpos0[qadr]
        for suffix in ("translation1", "translation2", "rotation1"):
            joint = model.joint(f"{knee.name}_beta_{suffix}")
            eq = model.equality(joint.name + "_constraint")
            if (model.eq_type[eq.id] != mj.mjtEq.mjEQ_JOINT
                    or eq.obj1id[0] != joint.id or eq.obj2id[0] != knee.id):
                raise ValueError(f"Unexpected patellar constraint endpoints: {eq.name}")
            poly = model.eq_data[eq.id, :5]
            derivative = np.polynomial.polynomial.polyder(poly)
            offset = np.polynomial.polynomial.polyval(knee_angle, poly)
            slope = np.polynomial.polynomial.polyval(knee_angle, derivative)
            data.qpos[joint.qposadr[0]] = model.qpos0[joint.qposadr[0]] + offset
            data.qvel[joint.dofadr[0]] = data.qvel[knee.dofadr[0]] * slope


def load_scene(path):
    """Return the muscle-mode MjModel and initialized, forwarded MjData."""
    model = load_muscle_model(path)
    data = mj.MjData(model)
    project_patella(model, data)
    mj.mj_forward(model, data)
    return model, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "build",
                        help="Directory containing the prepared models and assets")
    parser.add_argument("--device", action="store_true", help="Load the bilateral ankle device scene")
    parser.add_argument("--viewer", action="store_true", help="Open the interactive MuJoCo viewer")
    args = parser.parse_args()
    filename = ("MFG_Raj2015_V11_randomterrainexo_symmetric.xml" if args.device
                else "MFG_Raj2015_V11_symmetric.xml")
    model, data = load_scene(args.model_dir / filename)
    print(f"{filename}: nq={model.nq}, nv={model.nv}, nu={model.nu}, na={model.na}")
    if args.viewer:
        from mujoco import viewer
        viewer.launch(model, data)


if __name__ == "__main__":
    main()
