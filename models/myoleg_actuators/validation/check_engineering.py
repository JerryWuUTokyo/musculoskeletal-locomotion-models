"""Run the real PPO action API and retarget three archived MFG walking poses."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch

ENTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENTRY))
from load_model import LEG_JOINTS, MODEL_XML, project_couplings
from references import remap_mfg_reference
from runtime import HumanRuntime, make_ppo_actor


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_reference(runtime, workstation, source_xml, clip):
    sys.path.insert(0, str(workstation.resolve()))
    import walking
    if Path(walking.__file__).resolve().parent != workstation.resolve():
        raise RuntimeError("Wrong workstation reference reader")
    source = mj.MjModel.from_xml_path(str(source_xml))
    poses, velocities = walking.reference(source, clip)
    if len(poses) < 4:
        raise ValueError("Expected a recording with at least four frames")
    frames = np.array([len(poses) // 4, len(poses) // 2, 3 * len(poses) // 4])
    model = runtime.model
    q, v = remap_mfg_reference(source, model, poses[frames], velocities[frames])
    coord = list(LEG_JOINTS) + [model.joint(j).name for j in model.actuator_trnid[80:106, 0]]
    old = np.array([source.joint(n).id for n in coord])
    new = np.array([model.joint(n).id for n in coord])
    src_qa, dst_qa = source.jnt_qposadr[old], model.jnt_qposadr[new]
    np.testing.assert_allclose(q[:, dst_qa] - model.qpos0[dst_qa],
                               poses[frames][:, src_qa] - source.qpos0[src_qa], atol=1e-12, rtol=0)
    np.testing.assert_allclose(v[:, model.jnt_dofadr[new]], velocities[frames][:, source.jnt_dofadr[old]])
    errors = []
    iq = np.flatnonzero(model.eq_type == mj.mjtEq.mjEQ_JOINT)
    dep = model.eq_obj1id[iq]
    eps = 1e-6
    for pose, velocity in zip(q, v):
        d = runtime.data
        d.qpos[:], d.qvel[:] = pose, velocity
        mj.mj_forward(model, d)
        mask = d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
        assert int(mask.sum()) == 14
        residual = float(abs(d.efc_pos[mask]).max())
        # Independent numerical slope along each driver's tangent.
        out = []
        for sign in (-1, 1):
            d.qpos[:] = pose
            mj.mj_integratePos(model, d.qpos, velocity, sign * eps)
            project_couplings(model, d)
            out.append(d.qpos[model.jnt_qposadr[dep]].copy())
        estimate = (out[1] - out[0]) / (2 * eps)
        dv = float(np.max(abs(estimate - velocity[model.jnt_dofadr[dep]])))
        assert residual < 1e-12 and dv < 1e-7
        errors.append(dict(max_polynomial_constraint_residual=residual,
                           max_coupled_velocity_difference_vs_finite_difference=dv))
    return q[0], v[0], dict(clip=clip.name, reference_sha256=digest(clip), frames=frames.tolist(),
                             source_xml_sha256=digest(source_xml),
                             source_nq=int(source.nq), target_nq=int(model.nq),
                             independent_joint_names=coord, exact_root_poses_and_velocities=bool(
                                 np.array_equal(q[:, :7], poses[frames, :7]) and
                                 np.array_equal(v[:, :6], velocities[frames, :6])),
                             equality_checks=errors, source_reader_sha256=digest(Path(walking.__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exo-checkout", type=Path, required=True)
    p.add_argument("--workstation", type=Path, required=True)
    p.add_argument("--source-mfg", type=Path, required=True,
                   help="Original MFG source XML with its relative mesh assets")
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--xml", type=Path, default=MODEL_XML)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261202)
    runtime = HumanRuntime(a.xml)
    q, v, refs = sample_reference(runtime, a.workstation, a.source_mfg, a.clip)
    activation = np.linspace(.03, .18, 80)
    runtime.reset_state(q, v, activation)
    # A real observation vector is supplied for this connectivity check. The
    # deployment task remains responsible for its sensor and delay pipeline.
    obs = torch.tensor(np.r_[q, v, activation], dtype=torch.float32)[None]
    with torch.no_grad():
        policy = make_ppo_actor(a.exo_checkout, obs.shape[-1], obs.shape[-1],
                                actor_hidden_dims=[32], critic_hidden_dims=[32])
        raw = policy.act(obs)
        assert raw.shape == (1, 106)
        log_prob = policy.get_actions_log_prob(raw)
        entropy = policy.entropy
        assert log_prob.shape == entropy.shape == (1,)
        torch.testing.assert_close(log_prob, policy.distribution.log_prob(raw).sum(-1))
        torch.testing.assert_close(entropy, policy.distribution.entropy().sum(-1))
    latent = raw[0].numpy()
    cmd = runtime.from_policy(latent)
    # Verify a sign flip maps to a direct signed torque in the same N·m scale,
    # not an upper-body position target.
    cmd_minus = runtime.from_policy(-latent)
    np.testing.assert_allclose(cmd[80:], -cmd_minus[80:], atol=1e-5)
    assert np.median(abs(cmd[80:])) > .1
    runtime.step_policy(latent, substeps=2)
    np.testing.assert_allclose(runtime.data.ctrl, cmd)
    np.testing.assert_allclose(runtime.data.actuator_force[80:106], cmd[80:106])
    assert np.isfinite(runtime.data.qacc).all()
    try:
        runtime.from_policy(np.zeros(80))
    except ValueError:
        pass
    else:
        raise AssertionError("An archived 80-excitation head was accepted")
    # An independent device motor in a temporary scene tests explicit routing
    # without publishing a fictitious device in the released physical model.
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        for asset in a.xml.parent.iterdir():
            if asset.name != a.xml.name:
                (tmp / asset.name).symlink_to(asset.resolve(), target_is_directory=asset.is_dir())
        tree = ET.parse(a.xml)
        ET.SubElement(tree.find("actuator"), "motor", name="test_device",
                      joint="ankle_angle_r", gear="1", ctrllimited="true", ctrlrange="-2 2")
        fixture = tmp / "device_test.xml"
        tree.write(fixture)
        options = dict(backups="disabled", exoskeleton_names=("test_device",))
        device = HumanRuntime(fixture, **options)
        device.reset_state(q, v, activation)
        latent_check = torch.from_numpy(latent)[None]
        torch.testing.assert_close(policy.get_actions_log_prob(latent_check), log_prob)
        torch.testing.assert_close(policy.entropy, entropy)
        ctrl = device.controls
        assert ctrl.backup.size == 20 and ctrl.exoskeleton.size == 1
        assert device.num_actions == runtime.num_actions == 106
        np.testing.assert_array_equal(device.from_policy(latent), cmd)
        nonzero_backup = np.ones(ctrl.backup.size) * .7
        device.step_policy(latent, backup=nonzero_backup, exoskeleton=[1.2], substeps=2)
        np.testing.assert_allclose(device.data.ctrl[ctrl.human], cmd)
        np.testing.assert_allclose(device.data.ctrl[ctrl.backup], nonzero_backup)
        np.testing.assert_array_equal(device.data.actuator_force[ctrl.backup], 0)
        np.testing.assert_allclose(device.data.actuator_force[ctrl.exoskeleton], [1.2])
        # Uncommanded device/backup channels must not retain prior motor inputs.
        device.step_policy(latent)
        np.testing.assert_array_equal(device.data.ctrl[np.r_[ctrl.backup, ctrl.exoskeleton]], 0)
        unused_motor_count = len(ctrl.backup)
    result = dict(xml_sha256=digest(a.xml), mujoco=mj.__version__, torch=torch.__version__, reference=refs,
                  stock_ppo_class="exo_terrain/RL/modules/actor_critic.py:ActorCritic",
                  actor_module_sha256=digest(a.exo_checkout / "RL/modules/actor_critic.py"),
                  policy_seed=20261202, stochastic_human_channels=106,
                  effective_muscles=80, effective_upper_Nm=26, legacy_80_action_rejected=True,
                  test_observation="archived retargeted qpos/qvel and fixed activation, used only for the interface check",
                  distribution="stock Gaussian on 106 latent coordinates; sigmoid for excitations, tanh times N·m limit for torques",
                  latent_log_prob=float(log_prob[0]), latent_entropy=float(entropy[0]),
                  pseudo_device_test=dict(physical_actuators=device.model.nu, separate_device_motor=1,
                                          isolated_device_force_Nm=1.2, disabled_backups=unused_motor_count,
                                          disabled_force_for_nonzero_command=0, backup_or_device_probability_terms=0),
                  optimizer_steps=0, passed=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"PASS 106 PPO terms, {unused_motor_count} disabled backup commands, one isolated device and 3 retargeted poses")


if __name__ == "__main__":
    main()
