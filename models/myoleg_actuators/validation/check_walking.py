"""Offline reset, observe, PPO inference and original walking task step. No optimization."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ENTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENTRY))
from runtime import make_ppo_actor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workstation", required=True, type=Path)
    p.add_argument("--exo-checkout", required=True, type=Path)
    p.add_argument("--source-mfg", required=True, type=Path)
    p.add_argument("--clip", required=True, type=Path)
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--backups", choices=("absent", "disabled"), default="disabled",
                   help="Use absent for the default release or disabled for the zero-output test")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.workstation.resolve()))
    import walking
    task = walking.make_model_task("myoleg_actuators", model_directory=ENTRY, clip=a.clip,
                                   source_mfg=a.source_mfg, backend=a.backend,
                                   backups=a.backups, seed=7281, horizon=3)
    torch.set_num_threads(1)
    torch.manual_seed(38)
    try:
        frame = 221
        obs = task.reset(frame=frame)
        assert np.isfinite(obs).all()
        actor = make_ppo_actor(a.exo_checkout, obs.shape[-1], obs.shape[-1],
                               actor_hidden_dims=[32], critic_hidden_dims=[32])
        trace = []
        with torch.no_grad():
            while True:
                raw = actor.act(torch.from_numpy(obs))
                assert raw.shape == (1, 106)
                logp = actor.get_actions_log_prob(raw)
                assert torch.isfinite(logp).all() and torch.isfinite(actor.entropy).all()
                obs, reward, terminated, truncated = task.step_policy(raw[0].numpy())
                d = task.worlds[0]
                controls = task.runtime.controls
                assert np.isfinite(reward) and np.isfinite(obs).all()
                assert not np.any(d.actuator_force[controls.backup])
                assert np.allclose(d.ctrl[controls.upper], task.runtime.from_policy(raw[0].numpy())[80:],
                                   rtol=2e-6, atol=1e-6)
                trace.append(dict(time_s=float(d.time), reward=reward, terminated=terminated, truncated=truncated,
                                  peak_abs_upper_command_Nm=float(np.max(abs(d.ctrl[controls.upper]))),
                                  native_solver_warning_count=int(d.warning.number.sum())))
                if truncated or terminated:
                    break
        assert truncated and not terminated and len(trace) == 3
        np.testing.assert_allclose(task.worlds[0].time, .06, atol=2e-7)
        # Exercise the physical failure branch without using an artificially
        # continued rollout. The normal archived height cutoff remains active.
        task.reset(frame=frame)
        d = task.worlds[0]
        q = d.qpos.copy()
        q[2] += .75
        task.runtime.reset_state(q, d.qvel.copy(), d.act.copy())
        _, fall_reward, height_terminated, time_truncated = task.step_physical(np.zeros(106))
        assert height_terminated and not time_truncated
        result = dict(task_factory="raj2015_walk.walking.make_model_task",
                      task="Walk.advance reward/termination and Walk.obs gait channels",
                      model="myoleg_actuators", xml_sha256=hashlib.sha256((ENTRY/"mjcf/myoleg_actuators.xml").read_bytes()).hexdigest(),
                      backend=a.backend, source_reference=a.clip.name, seed=7281, reset_frame=frame,
                      task_observation_width=obs.shape[-1], muscle_channels=80, upper_torque_channels=26,
                      installed_inactive_backups=len(task.runtime.controls.backup), stochastic_terms=106, horizon_control_steps=3,
                      physics_steps_per_control=task.substeps,
                      reward_control_cost="unchanged original mean squared 80 excitations",
                      policy="untrained stock exo_terrain PPO ActorCritic, fixed random seed 38",
                      update_steps=0, trace=trace,
                      overheight_negative_control=dict(terminated=height_terminated,
                                                       truncated=time_truncated, reward=fall_reward),
                      passed=True)
        if a.output:
            a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, allow_nan=False))
    finally:
        task.close()


if __name__ == "__main__":
    main()
