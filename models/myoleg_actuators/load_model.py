"""Compile the MyoLeg human and route its independent control channels."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np


MODEL_DIR = Path(__file__).resolve().parent
MODEL_XML = MODEL_DIR / "mjcf" / "myoleg_actuators.xml"
LEG_JOINTS = tuple(name + "_" + side for side in ("r", "l") for name in
                   ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle",
                    "ankle_angle", "subtalar_angle", "mtp_angle"))
ROOT_AXES = ("fx", "fy", "fz", "tx", "ty", "tz")
HUMAN_WIDTH = 106
MUSCLE_WIDTH = 80


def checked_names(requested, defaults, label):
    names = tuple(defaults if requested is None else requested)
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {label} channel")
    return names


def add_backups(spec, mode, reserve_joints, root_axes, reserve_limit_nm,
                root_force_limit_n, root_torque_limit_nm):
    spec_joints = {j.name: j for j in spec.joints}
    dependent = {eq.name1 for eq in spec.equalities if eq.type == mj.mjtEq.mjEQ_JOINT}
    names = checked_names(reserve_joints, LEG_JOINTS, "reserve")
    axes = checked_names(root_axes, ROOT_AXES, "root")
    if set(axes).difference(ROOT_AXES):
        raise ValueError(f"Root axes must be selected from {ROOT_AXES}")
    for name in names:
        joint = spec_joints.get(name)
        if joint is None or joint.type != mj.mjtJoint.mjJNT_HINGE or name in dependent:
            raise ValueError(f"Reserve requires an independent hinge: {name!r}")
    free = [j for j in spec.joints if j.type == mj.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError(f"Expected a single free root, found {len(free)}")

    def add(name, target, gear, limit):
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError(f"{name} requires a positive finite force limit")
        spec.add_actuator(name=name, group=4, target=target, trntype=mj.mjtTrn.mjTRN_JOINT,
                          gear=gear, ctrllimited=True, ctrlrange=[-limit, limit],
                          forcelimited=True, forcerange=[-limit, limit],
                          dyntype=mj.mjtDyn.mjDYN_NONE, biastype=mj.mjtBias.mjBIAS_NONE,
                          gaintype=mj.mjtGain.mjGAIN_FIXED,
                          gainprm=[float(mode == "enabled")] + [0.] * 9)

    for name in names:
        add("reserve_" + name, name, [1, 0, 0, 0, 0, 0], reserve_limit_nm)
    for axis in axes:
        i = ROOT_AXES.index(axis)
        # Free joint transmission uses world force axes and pelvis-local moment axes.
        add("residual_" + axis, free[0].name, np.eye(6)[i],
            root_force_limit_n if i < 3 else root_torque_limit_nm)


def load_model(xml=None, *, backups="absent", reserve_joints=None, root_axes=None,
               reserve_limit_nm=10., root_force_limit_n=50., root_torque_limit_nm=10.,
               exoskeleton_names=()):
    """Absent is the default 106-channel model. Disabled installs zero-gain motors."""
    if backups not in ("absent", "disabled", "enabled"):
        raise ValueError("backups must be 'absent', 'disabled' or 'enabled'")
    spec = mj.MjSpec.from_file(str(Path(xml or MODEL_XML).resolve()))
    if backups != "absent":
        add_backups(spec, backups, reserve_joints, root_axes, reserve_limit_nm,
                    root_force_limit_n, root_torque_limit_nm)
    model = spec.compile()
    Controls(model, exoskeleton_names=exoskeleton_names)
    return model


def project_couplings(model, data):
    """Set all official tibiofemoral and patellar dependent positions and velocities."""
    rows = np.flatnonzero(model.eq_type == mj.mjtEq.mjEQ_JOINT)
    if len(rows) != 14:
        raise ValueError(f"Expected 14 coupled knee coordinates, found {len(rows)}")
    dependent = model.eq_obj1id[rows]
    driver = model.eq_obj2id[rows]
    if np.any(driver < 0) or np.intersect1d(driver, dependent).size:
        raise ValueError("Expected single-level joint equalities with independent drivers")
    dq = data.qpos[model.jnt_qposadr[driver]] - model.qpos0[model.jnt_qposadr[driver]]
    p = model.eq_data[rows, :5].T
    values = np.polynomial.polynomial.polyval(dq, p, tensor=False)
    slopes = np.polynomial.polynomial.polyval(dq, np.polynomial.polynomial.polyder(p), tensor=False)
    data.qpos[model.jnt_qposadr[dependent]] = model.qpos0[model.jnt_qposadr[dependent]] + values
    data.qvel[model.jnt_dofadr[dependent]] = slopes * data.qvel[model.jnt_dofadr[driver]]


def load_scene(xml=None, **kwargs):
    model = load_model(xml, **kwargs)
    data = mj.MjData(model)
    project_couplings(model, data)
    mj.mj_forward(model, data)
    return model, data


class Controls:
    """106 physical human actions, named optional backups and separate device actions."""
    num_actions = HUMAN_WIDTH

    def __init__(self, model, *, exoskeleton_names=()):
        self.model = model
        names = [model.actuator(i).name for i in range(model.nu)]
        self.human = np.arange(HUMAN_WIDTH)
        self.muscles = self.human[:MUSCLE_WIDTH]
        self.upper = self.human[MUSCLE_WIDTH:]
        if model.nu < HUMAN_WIDTH or model.na < MUSCLE_WIDTH:
            raise ValueError("Expected 80 muscle and 26 torque actuators")
        if not (np.all(model.actuator_gaintype[self.muscles] == mj.mjtGain.mjGAIN_MUSCLE)
                and np.all(model.actuator_dyntype[self.muscles] == mj.mjtDyn.mjDYN_MUSCLE)
                and np.array_equal(model.actuator_actadr[self.muscles], self.muscles)):
            raise ValueError("First 80 channels must be the ordered muscle excitations")
        if not (np.all(model.actuator_gaintype[self.upper] == mj.mjtGain.mjGAIN_FIXED)
                and np.all(model.actuator_gainprm[self.upper, 0] == 1)
                and np.all(model.actuator_biastype[self.upper] == mj.mjtBias.mjBIAS_NONE)
                and np.all(model.actuator_dyntype[self.upper] == mj.mjtDyn.mjDYN_NONE)
                and np.all(model.actuator_trntype[self.upper] == mj.mjtTrn.mjTRN_JOINT)
                and np.all(model.actuator_gear[self.upper] == [1, 0, 0, 0, 0, 0])):
            raise ValueError("Channels 80–105 must be unit-gain direct joint motors")
        self.ranges = model.actuator_ctrlrange[self.human].copy()
        if not (np.all(model.actuator_ctrllimited[self.human])
                and np.all(self.ranges[:MUSCLE_WIDTH] == [0, 1])
                and np.all(self.ranges[MUSCLE_WIDTH:, 0] < 0)
                and np.array_equal(self.ranges[MUSCLE_WIDTH:, 1], -self.ranges[MUSCLE_WIDTH:, 0])):
            raise ValueError("Expected excitation limits 0..1 and symmetric signed torque limits")
        exo = tuple(exoskeleton_names)
        self.exoskeleton = np.array([names.index(name) for name in exo], dtype=int)
        self.backup = np.array([i for i in range(HUMAN_WIDTH, model.nu)
                                if names[i].startswith(("reserve_", "residual_"))], dtype=int)
        partition = np.concatenate((self.human, self.exoskeleton, self.backup))
        if not np.array_equal(np.sort(partition), np.arange(model.nu)):
            raise ValueError("Declare all device actuator names separately from the human and backups")

    @staticmethod
    def _check(value, width):
        x = np.asarray(value)
        if x.ndim == 0 or x.shape[-1] != width or not np.isrealobj(x) or not np.isfinite(x).all():
            raise ValueError(f"Expected finite real actions of width {width}, got {x.shape}")
        return x

    def from_unit(self, actions):
        """Map excitations [0,1] and normalized upper torques [-1,1] to physical controls."""
        actions = self._check(actions, HUMAN_WIDTH)
        unit_min = np.r_[np.zeros(MUSCLE_WIDTH), -np.ones(HUMAN_WIDTH - MUSCLE_WIDTH)]
        if np.any(actions < unit_min) or np.any(actions > 1):
            raise ValueError("Normalized muscle or motor control outside its range")
        return actions * self.ranges[:, 1]

    def pack(self, human, *, backup=None, exoskeleton=None):
        """Scatter physical actions (muscle excitation and N·m); omitted channels are zero."""
        human = self._check(human, HUMAN_WIDTH)
        ctrl = np.zeros(human.shape[:-1] + (self.model.nu,), dtype=np.result_type(human, np.float32))
        for ids, values in ((self.human, human), (self.backup, backup), (self.exoskeleton, exoskeleton)):
            if values is None:
                continue
            values = self._check(values, len(ids))
            if values.shape[:-1] != human.shape[:-1]:
                raise ValueError("Control batches must have identical leading dimensions")
            limits = self.model.actuator_ctrlrange[ids]
            limited = self.model.actuator_ctrllimited[ids].astype(bool)
            if np.any((values < limits[:, 0]) & limited) or np.any((values > limits[:, 1]) & limited):
                raise ValueError("Command outside actuator control limits")
            ctrl[..., ids] = values
        return ctrl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xml", type=Path, default=MODEL_XML)
    p.add_argument("--backups", choices=("absent", "disabled", "enabled"), default="absent")
    p.add_argument("--viewer", action="store_true")
    args = p.parse_args()
    model, data = load_scene(args.xml, backups=args.backups)
    print(f"Model nq={model.nq} nv={model.nv} nu={model.nu}; human policy actions={HUMAN_WIDTH}")
    if args.viewer:
        import mujoco.viewer as viewer
        viewer.launch(model, data)


if __name__ == "__main__":
    main()
