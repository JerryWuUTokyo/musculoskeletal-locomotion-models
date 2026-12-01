"""Compare two prepared bare-human MJCFs using the archived Raj2015 workstation policies.

Uses the licensed local references and frozen checkpoints from a sibling
raj2015_walk checkout, with its existing cgroup guard and 120-slot adapter.
The public muscle-mode model itself has 106 active inputs.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch


SEED = 180503
START = 221
CASES = (("walk", "Walk_Comfortable_024", 18.), ("run", "Run_Comfortable_099", 15.))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def runtime_model(walking, path):
    # model() resolves this global at call time, also for its imported aliases.
    # Both model variants use the archived symmetric reset projection.
    with patch.dict(os.environ, {"MFG_MODEL_VARIANT": "symmetric"}), patch.object(
            walking, "model_path", return_value=path):
        yield


def episode(study, actor, task, cfg, entry, floors, horizon):
    env = study.ObservedMotion(start=START, seed=SEED, split="test", references=entry,
        run_floors=floors, tasks=(task,), balanced=True, turn_command=actor.uses_turn_command,
        pace_command=actor.uses_pace_command, steering_preview=actor.steering_preview,
        level=0, case=(-1,), config=cfg)
    try:
        study.freeze_io(env, actor)
        model, data = env.m, env.worlds[0]
        if (model.nu, model.na) != (120, 80) or np.any(model.actuator_gainprm[80:94]) or np.any(model.actuator_biasprm[80:94]):
            raise ValueError("Expected frozen-workstation layout with all 14 lower servos disabled")
        initial = [value.copy() for value in (data.qpos, data.qvel, data.act, data.ctrl)]
        obs = env.obs()
        obs_shape = list(obs.shape)
        env.horizon = int(round(horizon / study.DT))
        if START + 2 * env.horizon + 90 >= len(entry[0][0][0]):
            raise ValueError("Reference is shorter than the requested window and preview")
        grf = [study.contacts(env, data)]
        squared_xy, squared_angles = [], []
        for _ in range(env.horizon):
            tensor = torch.from_numpy(obs)
            logits = actor(tensor, control_steps=torch.from_numpy(env.age)) if actor.uses_control_steps else actor(tensor)
            action = logits.sigmoid().flatten(1).numpy()
            if action.shape != (1, 80) or not np.isfinite(action).all():
                raise ValueError("Invalid frozen muscle excitation output")
            _, fail, limit = env.advance(action)
            target = env.target()[0][0]
            delta = data.qpos - target
            xy = float(delta[:2] @ delta[:2])
            squared_xy.append(xy)
            squared_angles.append(np.rad2deg(delta[env.qa[:, [0, 3, 4]]]) ** 2)
            grf.append(study.contacts(env, data))
            if fail[0] or limit[0]:
                break
            obs = env.obs()
        if np.any(data.qfrc_applied[env.va[:, 0]]):
            raise ValueError("Unexpected external hip assistance")
        reasons = []
        if not .67 <= data.qpos[2] <= 1.24:
            reasons.append("pelvis_height")
        if (data.qpos[3:7] @ target[3:7]) ** 2 < .76:
            reasons.append("reference_orientation")
        if np.sqrt(xy) > env.path_failure_radius:
            reasons.append("horizontal_tracking")
        if not np.isfinite(data.qpos).all() or abs(data.time - env.age[0] * study.DT) > .00001:
            reasons.append("numeric_or_clock")
        if bool(fail[0]) != bool(reasons):
            raise ValueError(f"Unexplained evaluation termination {reasons}")
        n = len(squared_xy)
        if env.steps_seen != n * env.substeps or abs(n * study.DT - data.time) > 1e-6:
            raise ValueError("Inconsistent clocks")
        out = dict(observation_shape=obs_shape, completed_horizon=not bool(fail[0]) and n == env.horizon,
            max_time_s=horizon, seconds=n * study.DT, termination=reasons or ["horizon"],
            physics_steps=env.steps_seen, control_steps=n, cycle_counts_R_L=study.stride_count(np.array(grf), task == "run"),
            control_dt_s=study.DT, physics_dt_s=model.opt.timestep, pelvis_xy_rmse_m=np.sqrt(np.mean(squared_xy)),
            hip_knee_ankle_rmse_deg=np.sqrt(np.mean(squared_angles, axis=(0, 1))).tolist(),
            solver_warnings=int(sum(w.number for w in data.warning)),
            peak_muscle_tension_N=study.peak_record(model, np.arange(80), env.peak_force, "actuator"),
            peak_lower_joint_drive_Nm=study.peak_record(model, env.monitor_joints[:14], env.peak_torque[:14], "joint"),
            peak_upper_servo_raw_Nm=study.peak_record(model, np.arange(94, 120), env.peak_servo, "actuator"))
        return out, initial, squared_xy
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exo-checkout", type=Path, required=True, help="Checkout containing tools/followup_policy.py and sibling raj2015_walk")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    checkout = args.exo_checkout.resolve()
    sys.path.insert(0, str(checkout))
    sys.path.insert(0, str(checkout / "Env/MFG_Musculoskelet_V11/tools"))
    study = importlib.import_module("followup_policy")
    walking = importlib.import_module("walking")
    study.require_job_budget()
    torch.set_num_threads(1)
    paths = {"prior_symmetric": args.baseline.resolve(), "mfg-v11.01": args.candidate.resolve()}
    results = dict(models={key: {"xml": path.name, "sha256": digest(path)} for key, path in paths.items()},
        mujoco=mj.__version__, torch=torch.__version__, seed=SEED, reference_start_frame=START,
        unassisted=True, reset="Identical six-coordinate patella projection for both models",
        adapter="Full 120-slot bare-human workstation MJCF, 80 excitations and 26 reference-driven upper servos; 14 lower servo gains and biases zero. No ankle devices, no externally applied hip assistance.",
        local_evaluation_sha256=digest(Path(study.__file__)), tasks={})
    with torch.inference_mode():
        for task, reference, horizon in CASES:
            policy, manifest, clock = study.provenance(task)
            actor = study.actor_from_checkpoint(policy, frozen=True)
            config = study.extend_frequency_course(study.load_config(), clock)
            ref_path = study.INPUT / (reference + ".npz")
            with runtime_model(walking, paths["prior_symmetric"]):
                ref = walking.reference(walking.model(), ref_path)
                entry = [ref], np.array([task]), [reference], [np.zeros(len(ref[0]))]
                floors = study.compute_run_floors(entry[0], entry[1]) if task == "run" else {}
            task_data = dict(reference=reference, reference_sha256=digest(ref_path), policy=policy.name,
                policy_sha256=digest(policy), clock_sha256=digest(clock), archive_sha256=digest(manifest), episodes={})
            results["tasks"][task] = task_data
            starts, errors = [], []
            for label, path in paths.items():
                with runtime_model(walking, path):
                    row, initial, xy = episode(study, actor, task, config, entry, floors, horizon)
                task_data["episodes"][label] = row
                starts.append(initial)
                errors.append(xy)
                print(task, label, row["seconds"], row["termination"], row["cycle_counts_R_L"], flush=True)
            diffs = {name: float(np.max(abs(a-b))) for name, a, b in
                zip(("qpos", "qvel", "activation", "control"), starts[0], starts[1])}
            if max(diffs.values()) > 1e-12:
                raise ValueError(f"Unmatched initial states: {diffs}")
            n = min(map(len, errors))
            task_data.update(max_initial_abs_differences=diffs, common_control_steps=n,
                common_pelvis_xy_rmse_m={k: np.sqrt(np.mean(x[:n])) for k, x in zip(paths, errors)})
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
