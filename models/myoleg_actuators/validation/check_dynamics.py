"""Native CPU tests for the assembled MyoLeg human, with and without reserve channels."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ENTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENTRY))
from load_model import load_model, project_couplings

# Engineering error limits in native SI units, set before running the tests.
# Each pair is absolute floor, relative tolerance, applied per component.
AIR = dict(
    position_m=(1e-8, 0),
    angle_rad=(1e-7, 0),
    activation=(1e-11, 1e-9),
    muscle_N=(0.02, 1e-5),
    actuator_generalized=(0.01, 1e-5),
    linear_accel_m_s2=(2e-4, 1e-6),
    angular_accel_rad_s2=(0.002, 1e-6),
    foot_load_N=(0.05, 1e-4),
)
CONTACT = dict(
    AIR,
    position_m=(2e-6, 0),
    angle_rad=(5e-5, 0),
    linear_accel_m_s2=(0.3, 0.002),
    angular_accel_rad_s2=(3.0, 0.002),
    foot_load_N=(0.75, 0.002),
)
FOOT_GEOMS = ("foot_col1", "foot_col3", "foot_col4", "bofoot_col1", "bofoot_col2")


def paired(name):
    if name.endswith(("_r", "_l")):
        return name[:-1] + ("l" if name.endswith("_r") else "r")
    return name


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


class Reflection:
    def __init__(self, m):
        d = mj.MjData(m)
        mj.mj_kinematics(m, d)
        pelvis = m.body("pelvis").id
        assert m.body_parentid[pelvis] == 0 and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
        assert m.jnt_qposadr[0] == m.jnt_dofadr[0] == 0
        hips = m.body_pos[[m.body("femur_r").id, m.body("femur_l").id]]
        n = hips[0] - hips[1]
        self.local = np.eye(3) - 2 * np.outer(n, n) / (n @ n)
        pelvis_rotation = d.xmat[pelvis].reshape(3, 3)
        self.world = pelvis_rotation @ self.local @ pelvis_rotation.T
        self.origin = d.xpos[pelvis] + pelvis_rotation @ hips.mean(axis=0)
        np.testing.assert_allclose(self.world @ m.opt.gravity, m.opt.gravity, atol=1e-10)
        self.q0 = m.qpos0.copy()
        self.b = [m.body(paired(m.body(i).name)).id for i in range(m.nbody)]
        joints = np.arange(1, m.njnt)
        jpair = np.array([m.joint(paired(m.joint(i).name)).id for i in joints])
        axial = np.where(m.jnt_type[joints] == mj.mjtJoint.mjJNT_SLIDE, 1, -1)
        align = np.einsum("ij,ij->i", d.xaxis[joints], d.xaxis[jpair] @ self.world.T) * axial
        np.testing.assert_allclose(abs(align), 1.0, rtol=0, atol=1e-7)
        self.s = np.sign(align)
        self.q, self.qp = m.jnt_qposadr[joints], m.jnt_qposadr[jpair]
        self.v, self.vp = m.jnt_dofadr[joints], m.jnt_dofadr[jpair]
        self.u = np.array([m.actuator(paired(m.actuator(i).name)).id for i in range(m.nu)])
        self.us = np.ones(m.nu)
        self.us[80:106] = self.s[m.actuator_trnid[80:106, 0] - 1]
        self.act = np.empty(m.na, dtype=int)
        self.act[m.actuator_actadr[:80]] = m.actuator_actadr[self.u[:80]]

    def pose(self, q):
        t = q.copy()
        t[:3] = self.origin + self.world @ (q[:3] - self.origin)
        t[3:7] = np.roll(
            Rotation.from_matrix(self.world @ rotation(q[3:7]) @ self.local).as_quat(), 1
        )
        t[self.q] = self.q0[self.q] + self.s * (q[self.qp] - self.q0[self.qp])
        return t

    def tangent(self, x):
        t = x.copy()
        t[:3] = self.world @ x[:3]
        t[3:6] = -self.local @ x[3:6]
        t[self.v] = self.s * x[self.vp]
        return t

    def wrench(self, x):
        w = x[self.b].copy()
        w[:, :3] = w[:, :3] @ self.world.T
        w[:, 3:] = w[:, 3:] @ -self.world.T
        return w

    def control(self, u):
        return u[self.u] * self.us


def feet(m):
    return [[m.geom(name + "_" + side).id for name in FOOT_GEOMS] for side in ("r", "l")]


def bottom(m, d, ids):
    heights = []
    for i in ids:
        z = d.geom_xmat[i].reshape(3, 3)[2]
        size = m.geom_size[i]
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + abs(z[2]) * size[1]
        elif m.geom_type[i] == mj.mjtGeom.mjGEOM_ELLIPSOID:
            extent = np.linalg.norm(z * size)
        else:
            raise ValueError("Unexpected foot collision surface: " + m.geom(i).name)
        heights.append(d.geom_xpos[i, 2] - extent)
    return min(heights)


def floor_force(m, d, foot):
    floor = m.geom("floor").id
    f = np.zeros((2, 3))
    for i, c in enumerate(d.contact):
        if floor not in c.geom or c.efc_address < 0:
            continue
        for j, ids in enumerate(foot):
            if any(g in ids for g in c.geom):
                wrench = np.zeros(6)
                mj.mj_contactForce(m, d, i, wrench)
                sign = 1 if c.geom[0] == floor else -1
                f[j] += sign * c.frame.reshape(3, 3).T @ wrench[:3]
    return f


def configure(m, d, case, seed):
    rng = np.random.default_rng(seed)
    mj.mj_resetData(m, d)
    yaw = np.array([np.cos(0.17), 0.0, 0.0, np.sin(0.17)])
    d.qpos[3:7] = np.roll(Rotation.from_matrix(rotation(yaw) @ rotation(m.qpos0[3:7])).as_quat(), 1)
    d.qpos[:2] = [0.02, -0.04]
    for side in ("r", "l"):
        raised = case == ("left" if side == "r" else "right")
        for name, angle in [
            ("hip_flexion", 0.60 if raised else 0.15),
            ("knee_angle", 1.20 if raised else 0.28),
            ("ankle_angle", 0.05 if raised else 0.04),
        ]:
            d.qpos[m.joint(name + "_" + side).qposadr[0]] = angle
    d.qvel[:] = rng.uniform(-0.075, 0.075, m.nv)
    d.qvel[:3] = [0.31, -0.07, -0.9 if case == "touchdown" else -0.04]
    project_couplings(m, d)
    d.act[:] = rng.uniform(0.02, 0.38, m.na)
    d.ctrl[:80] = rng.uniform(0.01, 0.46, 80)
    d.ctrl[80:106] = rng.uniform(-0.12, 0.12, 26) * m.actuator_ctrlrange[80:106, 1]
    mj.mj_forward(m, d)
    low = min(bottom(m, d, ids) for ids in feet(m))
    gap = {"flight": 0.22, "touchdown": 0.008}.get(case, -0.003)
    d.qpos[2] += d.geom_xpos[m.geom("floor").id, 2] + gap - low
    body = m.body("femur_r").id
    d.xfrc_applied[body] = [7.0, -4.0, 2.0, 0.31, -0.19, 0.14]
    d.qfrc_applied[m.joint("hip_flexion_l").dofadr[0]] = 2.7
    d.qacc_warmstart[:] = 0
    mj.mj_forward(m, d)


def track(out, name, a, b, limits, tick, labels=None):
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Nonfinite {name} at step {tick}")
    delta = np.abs(a - b)
    atol, rtol = limits[name]
    ratio = delta / (atol + rtol * np.maximum(np.abs(a), np.abs(b)))
    rec = out.setdefault(name, dict(max_abs=0.0, max_tolerance_ratio=0.0))
    k = int(np.argmax(delta))
    if delta.flat[k] >= rec["max_abs"]:
        rec.update(max_abs=float(delta.flat[k]), step=tick)
        if labels is not None:
            rec["object"] = labels[k]
    rec["max_tolerance_ratio"] = max(rec["max_tolerance_ratio"], float(ratio.max()))


def mirror_case(m, mirror, case, seed):
    a, b = mj.MjData(m), mj.MjData(m)
    configure(m, a, case, seed)
    b.qpos[:] = mirror.pose(a.qpos)
    b.qvel[:] = mirror.tangent(a.qvel)
    b.act[:] = a.act[mirror.act]
    b.ctrl[:] = mirror.control(a.ctrl)
    b.qfrc_applied[:] = mirror.tangent(a.qfrc_applied)
    b.xfrc_applied[:] = mirror.wrench(a.xfrc_applied)
    mj.mj_forward(m, b)
    difference = np.zeros(m.nv)
    mj.mj_differentiatePos(m, difference, 1.0, a.qpos, mirror.pose(b.qpos))
    roundtrip = max(
        np.max(np.abs(x))
        for x in [
            difference,
            mirror.tangent(b.qvel) - a.qvel,
            b.act[mirror.act] - a.act,
            mirror.control(b.ctrl) - a.ctrl,
            mirror.wrench(b.xfrc_applied) - a.xfrc_applied,
            mirror.tangent(b.qfrc_applied) - a.qfrc_applied,
        ]
    )
    foot = feet(m)
    linear = m.jnt_type[m.dof_jntid] == mj.mjtJoint.mjJNT_SLIDE
    linear[:3] = True
    joint_names = [m.joint(i).name for i in m.dof_jntid]
    muscles = [m.actuator(i).name for i in range(80)]
    limits = AIR if case == "flight" else CONTACT
    errors, contacts = {}, []
    for k in range(21):
        fa, fb = floor_force(m, a, foot), floor_force(m, b, foot)
        contacts.append([(fa[:, 2] > 0.1).tolist(), (fb[:, 2] > 0.1).tolist()])
        mj.mj_differentiatePos(m, difference, 1.0, mirror.pose(a.qpos), b.qpos)
        for mask, pos, acc in [
            (linear, "position_m", "linear_accel_m_s2"),
            (~linear, "angle_rad", "angular_accel_rad_s2"),
        ]:
            labels = [n for i, n in enumerate(joint_names) if mask[i]]
            track(errors, pos, np.zeros(mask.sum()), difference[mask], limits, k, labels)
            track(errors, acc, mirror.tangent(a.qacc)[mask], b.qacc[mask], limits, k, labels)
        track(errors, "activation", a.act[mirror.act], b.act, limits, k)
        track(
            errors,
            "muscle_N",
            a.actuator_force[mirror.u[:80]],
            b.actuator_force[:80],
            limits,
            k,
            muscles,
        )
        track(
            errors,
            "actuator_generalized",
            mirror.tangent(a.qfrc_actuator),
            b.qfrc_actuator,
            limits,
            k,
            joint_names,
        )
        track(errors, "foot_load_N", fa[::-1] @ mirror.world.T, fb, limits, k)
        if k < 20:
            for d in (a, b):
                mj.mj_step(m, d)
                mj.mj_forward(m, d)
    expected = {
        "flight": [False, False],
        "touchdown": [False, False],
        "left": [False, True],
        "right": [True, False],
        "double": [True, True],
    }[case]
    cover = contacts[0] == [expected, expected[::-1]]
    onsets = [next((k for k, x in enumerate(contacts) if any(x[j])), None) for j in (0, 1)]
    if case == "touchdown":
        cover = cover and None not in onsets and abs(onsets[0] - onsets[1]) <= 1
    if case == "flight":
        cover = cover and onsets == [None, None]
    passed = (
        cover
        and roundtrip < 1e-10
        and max(row["max_tolerance_ratio"] for row in errors.values()) <= 1
    )
    return dict(
        case=case,
        seed=seed,
        initial_RL_contacts=contacts[0],
        first_contact_steps=onsets,
        coverage=cover,
        roundtrip_max=float(roundtrip),
        errors=errors,
        passed=bool(passed),
    )


def disabled_equivalence(plain, off):
    """Compare compiled mechanics first, then nonzero-input trajectories in both models."""
    fields = (
        "body_parentid",
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "body_pos",
        "body_quat",
        "body_gravcomp",
        "dof_armature",
        "dof_damping",
        "dof_frictionloss",
        "jnt_range",
        "jnt_stiffness",
        "jnt_actfrcrange",
        "jnt_actfrclimited",
        "eq_type",
        "eq_obj1id",
        "eq_obj2id",
        "eq_data",
        "eq_solimp",
        "eq_solref",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_friction",
        "qpos0",
        "tendon_stiffness",
        "tendon_damping",
    )
    differences = {
        name: float(
            np.max(np.abs(getattr(plain, name).astype(float) - getattr(off, name)), initial=0.0)
        )
        for name in fields
    }
    for field in (
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gaintype",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_dyntype",
        "actuator_dynprm",
        "actuator_gear",
        "actuator_lengthrange",
        "actuator_trnid",
    ):
        differences[field] = float(
            np.max(np.abs(getattr(plain, field) - getattr(off, field)[:106]))
        )
    counts = {
        k: [getattr(plain, k), getattr(off, k)]
        for k in ("nbody", "njnt", "nq", "nv", "na", "ngeom", "ntendon", "neq", "nu")
    }
    if plain.nu != 106 or off.nu <= 106 or any(a != b for k, (a, b) in counts.items() if k != "nu"):
        raise ValueError(f"Invalid backup topology: {counts}")
    cases = []
    for case in ("flight", "double", "touchdown"):
        a, b = mj.MjData(plain), mj.MjData(off)
        configure(plain, a, case, 1751)
        configure(off, b, case, 1751)
        errors = {}
        for k in range(41):
            b.ctrl[106:] = (1 if k % 2 == 0 else -1) * (1 + np.arange(off.nu - 106))
            for m, d in ((plain, a), (off, b)):
                mj.mj_forward(m, d)
            for name in (
                "M",
                "qpos",
                "qvel",
                "act",
                "qfrc_actuator",
                "qfrc_passive",
                "qfrc_bias",
                "qfrc_constraint",
                "qacc",
                "actuator_force",
            ):
                u = getattr(a, name)
                v = getattr(b, name)
                if name == "actuator_force":
                    v = v[:106]
                maximum = float(np.max(np.abs(u - v)))
                if not np.isfinite(maximum):
                    raise ValueError(f"Nonfinite {name}")
                errors[name] = max(errors.get(name, 0.0), maximum)
            errors["backup_force"] = max(
                errors.get("backup_force", 0.0), float(np.max(abs(b.actuator_force[106:])))
            )
            if k < 40:
                for m, d in ((plain, a), (off, b)):
                    mj.mj_step(m, d)
        cases.append(dict(case=case, steps=40, max_abs=errors))
    passed = max(differences.values()) == 0.0 and all(
        max(row["max_abs"].values()) < 1e-9 and row["max_abs"]["backup_force"] == 0.0
        for row in cases
    )
    return dict(
        compiled_field_max_abs=differences,
        counts=counts,
        cases=cases,
        atol=1e-9,
        passed=bool(passed),
    )


def motors(m):
    """One actuator at a time, ± torques, zero and above the physical control limits."""
    d = mj.MjData(m)
    records = []
    for aid in range(80, 106):
        j = int(m.actuator_trnid[aid, 0])
        adr = int(m.jnt_dofadr[j])
        assert m.actuator_trntype[aid] == mj.mjtTrn.mjTRN_JOINT
        assert m.actuator_gaintype[aid] == mj.mjtGain.mjGAIN_FIXED
        assert (
            m.actuator_biastype[aid] == mj.mjtBias.mjBIAS_NONE
            and m.actuator_dyntype[aid] == mj.mjtDyn.mjDYN_NONE
        )
        assert m.actuator_gainprm[aid, 0] == 1.0 and np.array_equal(
            m.actuator_gear[aid], [1, 0, 0, 0, 0, 0]
        )
        assert m.actuator_ctrllimited[aid] and m.jnt_actfrclimited[j]
        lo, hi = m.actuator_ctrlrange[aid]
        np.testing.assert_array_equal([lo, hi], m.jnt_actfrcrange[j])
        err = leak = 0.0
        for moving in (False, True):
            configure(m, d, "flight", 316)
            if moving:
                d.qpos[m.jnt_qposadr[j]] = 0.4 * m.jnt_range[j, 0] + 0.6 * m.jnt_range[j, 1]
                d.qvel[adr] = -0.87
            else:
                d.qvel[:] = 0
            d.ctrl[80:106] = 0.0
            mj.mj_forward(m, d)
            base = d.qfrc_actuator.copy()
            for command in (lo * 1.2, lo * 0.35, 0.0, hi * 0.35, hi * 1.2):
                d.ctrl[aid] = command
                mj.mj_fwdActuation(m, d)
                observed = d.qfrc_actuator - base
                expected = np.clip(command, lo, hi)
                err = max(err, abs(observed[adr] - expected), abs(d.actuator_force[aid] - expected))
                observed[adr] = 0.0
                leak = max(leak, np.max(np.abs(observed)))
        records.append(
            dict(
                name=m.actuator(aid).name,
                limits_Nm=[lo, hi],
                max_abs_error_Nm=float(err),
                cross_talk_max_abs=float(leak),
            )
        )
    return dict(
        cases=records,
        passed=all(max(r["max_abs_error_Nm"], r["cross_talk_max_abs"]) < 1e-9 for r in records),
    )


def enabled_reserves(xml):
    """Exercise each opt-in channel on a rotated free root and a shared upper hinge."""
    # The lumbar test requests a reserve on an already capped normal motor.
    from load_model import LEG_JOINTS, ROOT_AXES

    joints = (*LEG_JOINTS, "lumbar_extension")
    m = load_model(xml, backups="enabled", reserve_joints=joints)
    d = mj.MjData(m)
    configure(m, d, "flight", 963)
    d.ctrl[80:] = 0.0
    mj.mj_forward(m, d)
    baseline = d.qfrc_actuator.copy()
    rows = []
    targets = [(f"reserve_{name}", int(m.joint(name).dofadr[0])) for name in joints]
    targets += [(f"residual_{name}", i) for i, name in enumerate(ROOT_AXES)]
    for name, dof in targets:
        aid = m.actuator(name).id
        error = 0.0
        for command in (-2.0, 2.0):
            d.ctrl[aid] = command
            mj.mj_fwdActuation(m, d)
            predicted = baseline.copy()
            predicted[dof] += command
            error = max(
                error,
                float(np.max(abs(predicted - d.qfrc_actuator))),
                abs(d.actuator_force[aid] - command),
            )
        rows.append(dict(name=name, max_error=float(error)))
        d.ctrl[aid] = 0.0
    j = m.joint("lumbar_extension")
    actuator = m.actuator("lumbar_extension").id
    reserve = m.actuator("reserve_lumbar_extension").id
    errors = []
    for limit in m.jnt_actfrcrange[j.id]:
        d.ctrl[actuator] = limit
        d.ctrl[reserve] = np.sign(limit) * 3.0
        mj.mj_fwdActuation(m, d)
        errors.append(float(abs(d.qfrc_actuator[j.dofadr[0]] - limit)))
    return dict(
        probes=rows,
        shared_lumbar_limit_errors_Nm=errors,
        passed=max(max(r["max_error"] for r in rows), max(errors)) < 1e-9,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=ENTRY / "mjcf/myoleg_actuators.xml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plain = load_model(args.xml)
    off = load_model(args.xml, backups="disabled")
    refl = Reflection(plain)
    results = dict(
        xml_sha256=hashlib.sha256(args.xml.read_bytes()).hexdigest(),
        mujoco=mj.__version__,
        dt_s=plain.opt.timestep,
        tolerance_rule="Per component atol + rtol * max(abs(a),abs(b)).",
        mirror_tolerances={"flight": AIR, "with_contact": CONTACT},
        mirror=[],
    )
    for case in ("flight", "right", "left", "double", "touchdown"):
        for seed in (2015, 2354):
            results["mirror"].append(mirror_case(plain, refl, case, seed))
    results["disabled_equivalence"] = disabled_equivalence(plain, off)
    results["direct_motors"] = motors(plain)
    results["enabled_reserves"] = enabled_reserves(args.xml)
    results["passed"] = all(r["passed"] for r in results["mirror"]) and all(
        results[k]["passed"] for k in ("disabled_equivalence", "direct_motors", "enabled_reserves")
    )
    if args.output:
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("Mirror:", [r["passed"] for r in results["mirror"]])
    print(
        "Disabled equivalence:",
        results["disabled_equivalence"]["passed"],
        "direct torque:",
        results["direct_motors"]["passed"],
    )
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
