"""Paired, open-loop sagittal-reflection benchmark on the CPU MuJoCo model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from mfg_mirror import Mirror
MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
from load_model import load_scene, project_patella


# Absolute floor in named units, followed by dimensionless relative tolerance.
# Fixed before candidate evaluation. Constraints and friction make contact less smooth.
FREE = {
    "root_m": (1e-8, 0), "root_rad": (1e-8, 0),
    "joint_m": (1e-8, 0), "joint_rad": (1e-7, 0),
    "speed_m_s": (1e-6, 1e-6), "speed_rad_s": (1e-5, 1e-6),
    "accel_m_s2": (2e-4, 1e-6), "accel_rad_s2": (2e-3, 1e-6),
    "activation": (1e-11, 1e-9), "foot_force_N": (0.05, 1e-4),
    "foot_impulse_Ns": (1e-4, 1e-4),
}
CONTACT = dict(FREE, root_m=(2e-6, 0), root_rad=(2e-5, 0), joint_m=(2e-6, 0),
               joint_rad=(5e-5, 0), speed_m_s=(2e-4, 2e-4), speed_rad_s=(2e-3, 2e-4),
               accel_m_s2=(0.3, 2e-3), accel_rad_s2=(3., 2e-3),
               foot_force_N=(0.75, 2e-3), foot_impulse_Ns=(0.005, 2e-3))
CASES = ("flight", "right_stance", "left_stance", "double_stance", "touchdown")


def positions(m, a, b):
    delta = np.empty(m.nv)
    mj.mj_differentiatePos(m, delta, 1., a, b)
    return delta


def bounds_and_loads(m, d, feet, floor):
    bottom = []
    for ids in feet:
        vertical = d.geom_xmat[ids].reshape(-1, 3, 3)[:, 2]
        bottom.append(np.min(d.geom_xpos[ids, 2] - (abs(vertical)*m.geom_size[ids]).sum(axis=1)))
    loads = np.zeros((2, 3))
    local = np.empty(6)
    for i, c in enumerate(d.contact):
        if c.efc_address < 0 or floor not in c.geom:
            continue
        g1, g2 = map(int, c.geom)
        obj = g2 if g1 == floor else g1
        for side, ids in enumerate(feet):
            if obj in ids:
                mj.mj_contactForce(m, d, i, local)
                loads[side] += (1 if g1 == floor else -1) * (c.frame.reshape(3, 3).T @ local[:3])
    return np.array(bottom), loads


def setup(m, d, case, seed, feet, floor):
    rng = np.random.default_rng(seed)
    mj.mj_resetData(m, d)
    # A nontrivial world yaw and free-root rotation test the two reference frames.
    direction = np.zeros(m.nv)
    direction[3:6] = [0.004, 0.11, 0.003] if case != "double_stance" else [0., 0.11, 0.]
    mj.mj_integratePos(m, d.qpos, direction, 1.)
    d.qpos[:2] = [0.14, -0.07]
    for s in ("r", "l"):
        flexed = case == ("right_stance" if s == "r" else "left_stance")
        d.qpos[m.joint("hip_flexion_"+s).qposadr] = 0.33 if flexed else 0.09
        d.qpos[m.joint("knee_angle_"+s).qposadr] = 0.95 if flexed else 0.19
        d.qpos[m.joint("ankle_angle_"+s).qposadr] = -0.1 if flexed else 0.07
    d.qvel[:] = rng.uniform(-0.09, 0.09, m.nv)
    d.qvel[:3] = [0.24, -0.05, -0.85 if case == "touchdown" else -0.025]
    project_patella(m, d)
    d.act[:] = rng.uniform(0.04, 0.29, m.na)
    for i in range(m.nu):
        if m.actuator_gaintype[i] == mj.mjtGain.mjGAIN_MUSCLE:
            d.ctrl[i] = rng.uniform(0.025, 0.35)
        else:
            joint = m.actuator_trnid[i, 0]
            d.ctrl[i] = np.clip(d.qpos[m.jnt_qposadr[joint]] + rng.uniform(-0.04, 0.04),
                                *m.actuator_ctrlrange[i])
    mj.mj_forward(m, d)
    bottoms, _ = bounds_and_loads(m, d, feet, floor)
    gap = {"flight": .22, "touchdown": .007}.get(case, -.002)
    d.qpos[2] += d.geom_xpos[floor, 2] + gap - min(bottoms)
    mj.mj_forward(m, d)
    # An eccentric force, independent free moment and two non-equal hip torques.
    body = m.body("femur_r").id
    arm = d.xmat[body].reshape(3, 3) @ np.array([.03, -.07, .02])
    force = np.array([8., -3., 4.])
    d.xfrc_applied[body] = np.r_[force, np.cross(arm, force) + [0.1, 0.3, -0.2]]
    for side, torque in (("r", 3.6), ("l", -1.4)):
        d.qfrc_applied[m.joint("hip_flexion_" + side).dofadr] = torque
    mj.mj_forward(m, d)


def assess(m, d, e, mirror, case, seed, feet, floor):
    setup(m, d, case, seed, feet, floor)
    mj.mj_resetData(m, e)
    e.qpos[:] = mirror.pose(d.qpos)
    e.qvel[:] = mirror.velocity(d.qvel)
    e.act[:] = mirror.activation(d.act)
    e.ctrl[:] = mirror.control(d.ctrl)
    e.xfrc_applied[:] = mirror.wrench(d.xfrc_applied)
    e.qfrc_applied[:] = mirror.velocity(d.qfrc_applied)
    # No inherited solver state. Start both fresh with equivalent guesses.
    d.qacc_warmstart[:] = 0
    e.qacc_warmstart[:] = 0
    mj.mj_forward(m, d)
    mj.mj_forward(m, e)
    roundtrip = {"pose": max(abs(positions(m, d.qpos, mirror.pose(e.qpos)))),
                 "velocity": max(abs(d.qvel-mirror.velocity(e.qvel))),
                 "control": max(abs(d.ctrl-mirror.control(e.ctrl))),
                 "activation": max(abs(d.act-mirror.activation(e.act))),
                 "generalized_force": max(abs(d.qfrc_applied-mirror.velocity(e.qfrc_applied))),
                 "wrench": np.max(abs(d.xfrc_applied-mirror.wrench(e.xfrc_applied)))}
    q1, q2 = d.qpos.copy(), e.qpos.copy()
    mj.mj_integratePos(m, q1, d.qvel, .001)
    mj.mj_integratePos(m, q2, e.qvel, .001)
    roundtrip["integrated_tangent"] = max(abs(positions(m, q2, mirror.pose(q1))))
    dt = m.opt.timestep
    linear = (m.jnt_type[m.dof_jntid] == mj.mjtJoint.mjJNT_SLIDE)
    linear[:3] = True
    impulse = np.zeros((2, 2, 3))
    tolerance = FREE if case == "flight" else CONTACT
    peaks = {}
    single = {}
    starts = []
    events = [[], []]

    def compare(metric, predicted, observed, tick):
        if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(observed)):
            raise ValueError(f"Nonfinite {metric} in {case} seed {seed}, step {tick}")
        error = abs(predicted-observed)
        atol, rtol = tolerance[metric]
        ratio = error / (atol + rtol*np.maximum(abs(predicted), abs(observed)))
        idx = int(np.argmax(ratio))
        row = peaks.setdefault(metric, {"max_abs": 0., "max_ratio": 0., "step": 0})
        row["max_abs"] = max(row["max_abs"], float(error.max()))
        if ratio.flat[idx] > row["max_ratio"]:
            row.update(max_ratio=float(ratio.flat[idx]), step=tick, component=idx,
                       predicted=float(predicted.flat[idx]), observed=float(observed.flat[idx]))
        if tick == 1:
            single[metric] = float(error.max())

    for tick in range(21):
        if tick:
            for state in (d, e):
                mj.mj_step(m, state)
                mj.mj_forward(m, state)
        forces = np.stack([bounds_and_loads(m, data, feet, floor)[1] for data in (d, e)])
        for j, state_force in enumerate(forces):
            in_contact = tuple(bool(z > 0.1) for z in state_force[:, 2])
            if tick == 0:
                starts.append(in_contact)
            if not events[j] and any(in_contact):
                events[j].append(tick)
        symforce = forces[0, ::-1] @ mirror.reflect_world.T
        compare("foot_force_N", symforce, forces[1], tick)
        if tick < 20:
            impulse += forces * dt
        projected = mirror.pose(d.qpos)
        delta = positions(m, projected, e.qpos)
        for name, values in (("root_m", delta[:3]), ("root_rad", np.linalg.norm(delta[3:6], keepdims=True)),
                             ("joint_m", delta[6:][linear[6:]]), ("joint_rad", delta[6:][~linear[6:]])):
            compare(name, np.zeros_like(values), values, tick)
        for label, before, after in (("speed", d.qvel, e.qvel), ("accel", d.qacc, e.qacc)):
            speed = label == "speed"
            a = mirror.velocity(before)
            compare("speed_m_s" if speed else "accel_m_s2", a[linear], after[linear], tick)
            compare("speed_rad_s" if speed else "accel_rad_s2", a[~linear], after[~linear], tick)
        compare("activation", mirror.activation(d.act), e.act, tick)
    compare("foot_impulse_Ns", impulse[0, ::-1] @ mirror.reflect_world.T, impulse[1], 20)
    expected = {"flight": (False, False), "touchdown": (False, False), "right_stance": (True, False),
                "left_stance": (False, True), "double_stance": (True, True)}[case]
    coverage = starts[0] == expected and starts[1] == expected[::-1]
    if case == "touchdown":
        coverage = coverage and bool(events[0] and events[1]) and abs(events[0][0]-events[1][0]) <= 1
    if case == "flight":
        coverage = coverage and not any(events)
    passed = (coverage and max(roundtrip.values()) < 1e-10 and
              all(np.isfinite(row["max_ratio"]) and row["max_ratio"] <= 1 for row in peaks.values()))
    return dict(case=case, seed=seed, initial_contact=starts, first_contact_tick=events,
                coverage=coverage, roundtrip=roundtrip, one_step_abs=single, peaks=peaks, passed=bool(passed))


def run(path):
    m, d = load_scene(path)
    e = mj.MjData(m)
    mirror = Mirror(m)
    floor = m.geom("floor").id
    feet = [[m.geom(f"C_{s}_{g}").id for g in ("foot", "bofoot1", "bofoot2")] for s in ("r", "l")]
    return [assess(m, d, e, mirror, case, seed, feet, floor) for case in CASES for seed in (2354, 2015)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL / "build/mfg-v11.01.xml")
    parser.add_argument("--out", type=Path, help="Write detailed per-case errors and tolerances")
    args = parser.parse_args()
    rows = run(args.model)
    result = dict(mujoco=mj.__version__, solver="as compiled", steps_per_case=20,
                  xml_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  tolerances=dict(flight=FREE, contact=CONTACT), cases=rows,
                  passed=all(row["passed"] for row in rows))
    for row in rows:
        print(row["case"], row["seed"], "PASS" if row["passed"] else "FAIL")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
