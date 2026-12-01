"""Sagittal reflection of the independent MFG human in MuJoCo coordinates."""
import re

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def other_name(name):
    """Swap all side tokens, including r_femur, C_r_foot and grac_r-P1."""
    if name in {"RCAL", "LCAL", "RTJC", "LTJC"}:
        return ("L" if name[0] == "R" else "R") + name[1:]
    return re.sub(r"(?<![^_])([rl])(?=[_-]|$)", lambda m: "l" if m[1] == "r" else "r", name)


def quat_matrix(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1, axis=-1)).as_matrix()


def matrix_quat(matrix):
    return np.roll(Rotation.from_matrix(matrix).as_quat(), 1, axis=-1)


def reflection(unit_normal):
    direction = np.asarray(unit_normal, dtype=float)
    direction = direction / np.linalg.norm(direction)
    return np.eye(3) - 2 * np.outer(direction, direction)


class Mirror:
    """Map bare-human pose, velocity, activation, control and load arrays.

    A trailing axis holds the MuJoCo vector (two axes for xfrc_applied).
    Generalized forces use velocity() as this signed tangent map is orthogonal.
    World-space Cartesian applied forces precede torques in xfrc_applied.
    """
    def __init__(self, m):
        self.m = m
        self.neutral = m.qpos0.copy()
        pelvis = m.body("pelvis").id
        free = m.joint("floating_base_joint").id
        if m.jnt_type[free] != mj.mjtJoint.mjJNT_FREE or m.body_parentid[pelvis] != 0:
            raise ValueError("Expected a free pelvis attached to the world")
        self.root_q = int(m.jnt_qposadr[free])
        self.root_v = int(m.jnt_dofadr[free])
        right = m.body("femur_r").id
        left = m.body("femur_l").id
        if not all(m.body_parentid[i] == pelvis for i in (right, left)):
            raise ValueError("Femur origins must be expressed in pelvis coordinates")
        hips = m.body_pos[[right, left]]
        self.reflect_body = reflection(hips[0] - hips[1])
        root_rotation = quat_matrix(self.neutral[self.root_q+3:self.root_q+7])
        self.reflect_world = root_rotation @ self.reflect_body @ root_rotation.T
        self.center = self.neutral[self.root_q:self.root_q+3] + root_rotation @ hips.mean(axis=0)

        # Neutral rotations before joint displacement, expressed in the world.
        orientation = np.tile(np.eye(3), (m.nbody, 1, 1))
        for i in range(1, m.nbody):
            orientation[i] = orientation[m.body_parentid[i]] @ quat_matrix(m.body_quat[i])
        self.body_source = np.array([m.body(other_name(m.body(i).name)).id for i in range(m.nbody)])
        joint_target, joint_source, tangent_target, tangent_source, signs = [], [], [], [], []
        joint_sign = np.ones(m.njnt)
        for i in range(m.njnt):
            if i == free:
                continue
            kind = m.jnt_type[i]
            if int(kind) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
                raise ValueError(f"Unsupported joint {m.joint(i).name!r}")
            j = m.joint(other_name(m.joint(i).name)).id
            a = orientation[m.jnt_bodyid[j]] @ m.jnt_axis[j]
            b = orientation[m.jnt_bodyid[i]] @ m.jnt_axis[i]
            polar_or_axial = -1 if kind == mj.mjtJoint.mjJNT_HINGE else 1
            alignment = b @ (polar_or_axial * self.reflect_world @ a)
            if abs(abs(alignment) - 1) > 1e-8 or m.jnt_type[j] != kind:
                raise ValueError(f"Joint axes do not correspond: {m.joint(i).name}")
            joint_target.append(m.jnt_qposadr[i])
            joint_source.append(m.jnt_qposadr[j])
            tangent_target.append(m.jnt_dofadr[i])
            tangent_source.append(m.jnt_dofadr[j])
            joint_sign[i] = np.sign(alignment)
            signs.append(joint_sign[i])
        self.joint_target, self.joint_source = np.array(joint_target), np.array(joint_source)
        self.tangent_target, self.tangent_source = np.array(tangent_target), np.array(tangent_source)
        self.signs = np.array(signs)
        self.ctrl_source = np.empty(m.nu, dtype=int)
        self.ctrl_sign = np.ones(m.nu)
        self.ctrl_offset = np.zeros(m.nu)
        self.act_source = np.full(m.na, -1, dtype=int)
        for i in range(m.nu):
            a = m.actuator(i)
            j = m.actuator(other_name(a.name)).id
            self.ctrl_source[i] = j
            if m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT:
                q = m.actuator_trnid[i, 0]
                self.ctrl_sign[i] = joint_sign[q]
                # MFG position drives accept the scalar joint angle with unit gear.
                other_joint = m.actuator_trnid[j, 0]
                self.ctrl_offset[i] = (self.neutral[m.jnt_qposadr[q]]
                                       - joint_sign[q] * self.neutral[m.jnt_qposadr[other_joint]])
                if m.actuator_group[i] not in (0, 1) or m.actuator_gear[i, 0] != 1:
                    raise ValueError("External actuators require a separate device map")
            elif m.actuator_gaintype[i] != mj.mjtGain.mjGAIN_MUSCLE:
                raise ValueError(f"Unsupported transmission for {a.name}")
            ni, nj = m.actuator_actnum[[i, j]]
            if ni != nj:
                raise ValueError(f"Different activation dimensions for {a.name}")
            if ni:
                ii, jj = m.actuator_actadr[[i, j]]
                self.act_source[ii:ii+ni] = np.arange(jj, jj+nj)
        if np.any(self.act_source < 0):
            raise ValueError("Unmapped muscle activation slots")

    def point(self, xyz):
        """Reflect a world-space application point around the pelvis sagittal plane."""
        return self.center + (np.asarray(xyz) - self.center) @ self.reflect_world.T

    def generalized_force(self, qfrc):
        """Reflect generalized loads by the dual of the orthogonal velocity map."""
        return self.velocity(qfrc)

    def pose(self, q):
        q = np.asarray(q)
        out = q.copy()
        k = self.root_q
        out[..., k:k+3] = self.point(q[..., k:k+3])
        r = quat_matrix(q[..., k+3:k+7])
        out[..., k+3:k+7] = matrix_quat(self.reflect_world @ r @ self.reflect_body)
        src, dst = self.joint_source, self.joint_target
        out[..., dst] = self.neutral[dst] + self.signs * (q[..., src] - self.neutral[src])
        return out

    def velocity(self, v):
        v = np.asarray(v)
        out = v.copy()
        k = self.root_v
        out[..., k:k+3] = v[..., k:k+3] @ self.reflect_world.T
        out[..., k+3:k+6] = v[..., k+3:k+6] @ (-self.reflect_body.T)
        out[..., self.tangent_target] = self.signs * v[..., self.tangent_source]
        return out

    def activation(self, a):
        return np.asarray(a)[..., self.act_source].copy()

    def control(self, u):
        return np.asarray(u)[..., self.ctrl_source] * self.ctrl_sign + self.ctrl_offset

    def wrench(self, w):
        w = np.asarray(w)[..., self.body_source, :]
        out = w.copy()
        out[..., :3] = w[..., :3] @ self.reflect_world.T
        out[..., 3:] = w[..., 3:] @ (-self.reflect_world.T)
        return out
