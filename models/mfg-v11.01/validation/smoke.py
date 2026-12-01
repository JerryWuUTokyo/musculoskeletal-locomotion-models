"""Check the released mfg-v11.01 human with CPU MuJoCo."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

# The model entry is also usable directly from a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_model import load_scene


def check_scene(xml, expected, human):
    if hashlib.sha256(xml.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError(f"{xml.name}: XML SHA-256 differs from the evaluated revision")
    model, data = load_scene(xml)
    names = [model.actuator(i).name for i in range(model.nu)]
    digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    if digest != expected["ordered_actuator_names_sha256"]:
        raise ValueError(f"{xml.name}: compiled actuator names or order changed")

    muscle_end = expected["muscles"]
    upper_end = muscle_end + expected["upper_body_position_servos"]
    assert model.na == muscle_end
    assert names[upper_end:] == expected["device_motors"]
    assert np.all(model.actuator_gaintype[:muscle_end] == mj.mjtGain.mjGAIN_MUSCLE)
    assert np.all(model.actuator_dyntype[:muscle_end] == mj.mjtDyn.mjDYN_MUSCLE)
    assert np.all(model.actuator_trntype[:muscle_end] == mj.mjtTrn.mjTRN_TENDON)
    np.testing.assert_equal(model.actuator_ctrlrange[:muscle_end], np.tile([0, 1], (muscle_end, 1)))
    upper = slice(muscle_end, upper_end)
    assert np.all(model.actuator_trntype[upper] == mj.mjtTrn.mjTRN_JOINT)
    assert np.all(model.actuator_biastype[upper] == mj.mjtBias.mjBIAS_AFFINE)
    assert np.all(model.actuator_trntype[upper_end:] == mj.mjtTrn.mjTRN_TENDON)

    eq_rows = data.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
    joint_eq_rows = eq_rows.copy()
    joint_eq_rows[eq_rows] = model.eq_type[data.efc_id[eq_rows]] == mj.mjtEq.mjEQ_JOINT
    assert np.count_nonzero(joint_eq_rows) == 6
    np.testing.assert_allclose(data.efc_pos[joint_eq_rows], 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(mj.mj_getTotalmass(model), human["mass_kg"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(data.subtree_com[0], human["neutral_center_of_mass_world_m"],
                               atol=1e-7, rtol=0)
    assert model.nmesh == expected["inline_meshes"]
    used_meshes = model.geom_dataid[model.geom_type == mj.mjtGeom.mjGEOM_MESH]
    np.testing.assert_array_equal(np.unique(used_meshes), np.arange(model.nmesh))
    assert b"shanksleeve" not in model.names and b"exo_" not in model.names
    assert model.nu == upper_end and model.ntendon == muscle_end

    data.ctrl[:muscle_end] = 0.05
    data.ctrl[upper] = data.qpos[model.jnt_qposadr[model.actuator_trnid[upper, 0]]]
    for _ in range(20):
        mj.mj_step(model, data)
    for values in (data.qpos, data.qvel, data.qacc, data.act, data.actuator_force):
        if not np.isfinite(values).all():
            raise ValueError(f"{xml.name}: non-finite state or force during the smoke test")
    assert not np.any(data.warning.number)
    np.testing.assert_allclose(data.time, 0.020, rtol=0, atol=1e-12)
    print(f"PASS {xml.name} ({model.nu} actuators, six patellar equalities, {data.time:.3f} s)")


def main():
    validation_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", nargs="?", type=Path, default=validation_dir.parent / "build",
                        help="Directory containing the prepared human MJCF and mesh include")
    args = parser.parse_args()
    summary = json.loads((validation_dir / "summary.json").read_text(encoding="utf-8"))
    print(f"CPU MuJoCo {mj.__version__}")
    for filename, expected in summary["verified_models"].items():
        check_scene(args.model_dir / filename, expected, summary["human_muscle_mode"])


if __name__ == "__main__":
    main()
