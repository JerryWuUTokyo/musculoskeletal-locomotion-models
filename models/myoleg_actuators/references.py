"""Map native MFG reference poses to official MyoLeg joint coordinates by name."""
import mujoco as mj
import numpy as np

from load_model import LEG_JOINTS, project_couplings


def remap_mfg_reference(source, target, qpos, qvel):
    """Retain world pelvis poses/twists and 40 independent anatomical coordinates.

    Inputs have already been converted from the acquisition format to native MFG
    qpos/qvel. The body's anatomical pelvis frame is shared; the two XMLs may
    store different world headings at reset. For absolute reference states the
    actual source pelvis quaternion is used. No neutral-heading offset is applied.
    """
    qpos = np.asarray(qpos)
    qvel = np.asarray(qvel)
    if qpos.ndim != 2 or qvel.ndim != 2 or qpos.shape != (len(qvel), source.nq) or qvel.shape[1] != source.nv:
        raise ValueError("Expected matching frame-major MFG qpos and qvel matrices")
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError("Nonfinite source reference")
    free = []
    for model in (source, target):
        root, = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)
        if model.body(model.jnt_bodyid[root]).name != "pelvis":
            raise ValueError("Expected a free pelvis in both references")
        free.append((model.jnt_qposadr[root], model.jnt_dofadr[root]))
    (sp, sv), (tp, tv) = free
    q = np.broadcast_to(target.qpos0, (len(qpos), target.nq)).copy()
    v = np.zeros((len(q), target.nv))
    q[:, tp:tp+7] = qpos[:, sp:sp+7]
    v[:, tv:tv+6] = qvel[:, sv:sv+6]
    if not np.allclose(np.linalg.norm(q[:, tp+3:tp+7], axis=1), 1., atol=2e-6, rtol=0):
        raise ValueError("Source contains a nonunit pelvis quaternion")
    order = list(LEG_JOINTS) + [target.joint(j).name for j in target.actuator_trnid[80:106, 0]]
    source_j = np.array([source.joint(name).id for name in order])
    target_j = np.array([target.joint(name).id for name in order])
    if (np.any(source.jnt_type[source_j] != mj.mjtJoint.mjJNT_HINGE) or
            np.any(target.jnt_type[target_j] != mj.mjtJoint.mjJNT_HINGE)):
        raise ValueError("Expected independent anatomical hinges")
    alignment = np.sum(source.jnt_axis[source_j] * target.jnt_axis[target_j], axis=1)
    if np.min(alignment) < .999:
        raise ValueError("Source and target hinge axes or sign conventions differ")
    a, b = source.jnt_qposadr[source_j], target.jnt_qposadr[target_j]
    q[:, b] = target.qpos0[b] + qpos[:, a] - source.qpos0[a]
    v[:, target.jnt_dofadr[target_j]] = qvel[:, source.jnt_dofadr[source_j]]
    d = mj.MjData(target)
    for i in range(len(q)):
        d.qpos[:], d.qvel[:] = q[i], v[i]
        project_couplings(target, d)
        q[i], v[i] = d.qpos, d.qvel
    return q, v
