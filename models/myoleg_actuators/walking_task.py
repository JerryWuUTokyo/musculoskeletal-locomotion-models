"""Workstation flat-walking task for the official legs and 26 signed upper torques."""
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from load_model import LEG_JOINTS, MODEL_XML
from references import remap_mfg_reference
from runtime import HumanRuntime


def make_walking_task(*, workstation, source_mfg, clip, backend="cpu", xml=MODEL_XML,
                      backups="absent", exoskeleton_names=(), seed=20261202, horizon=500):
    """Make the opt-in one-world native or CUDA task. No optimizer is constructed."""
    folder = Path(workstation).resolve()
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    import walking
    from resource_limits import require_job_budget
    if Path(walking.__file__).resolve().parent != folder:
        raise ValueError("Another workstation checkout has already been imported")
    if not hasattr(walking.Walk, "check_inactive_actuators"):
        raise ValueError("Apply integration/walking_task.patch to this raj2015_walk checkout first")
    require_job_budget()

    class MyoLegWalkingTask(walking.Walk):
        """Reuse the original task's targets, gait features, objective and termination."""
        num_actions = 106

        def __init__(self):
            self.runtime = HumanRuntime(xml, backend=backend, workstation=folder, backups=backups,
                                        exoskeleton_names=exoskeleton_names)
            self.m = self.runtime.model
            self.worlds = [self.runtime.data]
            self.count, self.rich = 1, True
            if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
                raise ValueError("horizon must be a positive integer")
            self.horizon = horizon
            self.rng = np.random.default_rng(seed)
            self.substeps = round(walking.DT / self.m.opt.timestep)
            if abs(walking.DT - self.substeps * self.m.opt.timestep) > 1e-12:
                raise ValueError("Model timestep must divide the task control period")
            source = mj.MjModel.from_xml_path(str(Path(source_mfg).resolve()))
            src_q, src_v = walking.reference(source, Path(clip))
            if len(src_q) <= 2 * horizon + 41:
                raise ValueError("Reference is too short for the requested horizon")
            self.refs = [remap_mfg_reference(source, self.m, src_q, src_v)]
            if self.runtime.gpu is not None:
                # Match WarpPhysics: mjWarp adds dt to a single-precision time
                # at every physics step; multiplying the control counter drifts.
                step_times = np.full(horizon * self.substeps, self.m.opt.timestep, dtype=np.float32)
                self.float_clock = np.r_[np.float32(0), np.cumsum(step_times, dtype=np.float32)]
            self.clip, self.frame, self.age = np.zeros((3, 1), dtype=int)
            self.origin = np.zeros((1, 2))
            self.joints = np.array([self.m.joint(n).id for n in LEG_JOINTS]).reshape(2, 7)
            self.qa, self.va = self.m.jnt_qposadr[self.joints], self.m.jnt_dofadr[self.joints]
            self.upper_joints = self.m.actuator_trnid[self.runtime.controls.upper, 0]
            self.upper = self.m.jnt_qposadr[self.upper_joints]
            self.upper_dofs = self.m.jnt_dofadr[self.upper_joints]
            # The archived gait observer reads one rear-foot marker per side at
            # indices 0 and 3. Include all five official sole geoms in its load sum.
            self.foot = np.array([self.m.geom(n + "_" + s).id for s in ("r", "l")
                                  for n in ("foot_col1", "bofoot_col1", "bofoot_col2")])
            self.foot_side = np.full(self.m.ngeom, -1, dtype=int)
            for side, suffix in enumerate(("r", "l")):
                for name in ("foot_col1", "foot_col3", "foot_col4", "bofoot_col1", "bofoot_col2"):
                    self.foot_side[self.m.geom(name + "_" + suffix).id] = side
            if self.m.geom("floor").id != 0:
                raise ValueError("Archived foot-load observation requires the flat floor at geom 0")
            self.reset()

        def reset(self, ids=None, *, frame=None):
            if ids is not None and not np.array_equal(np.asarray(ids), [0]):
                raise ValueError("The single-world walking task accepts reset index 0")
            q, v = self.refs[0]
            if frame is None:
                frame = int(self.draw_start_frame(0, q))
            if not 0 <= frame <= len(q) - 2*self.horizon - 13:
                raise ValueError("Initial frame does not leave enough reference samples")
            self.frame[0], self.age[0], self._done = frame, 0, False
            pose, vel = q[frame].copy(), v[frame].copy()
            self.origin[0] = pose[:2]
            pose[:2] = 0.
            vel[:3] += self.rng.normal(0, .025, 3)
            self.runtime.reset_state(pose, vel, np.full(self.m.na, .065))
            d = self.worlds[0]
            # The original walking reset sets the lowest plantar surface 9 mm
            # into the flat floor. Native distance handles capsules/ellipsoids.
            floor = self.m.geom("floor").id
            sole = np.flatnonzero(self.foot_side >= 0)
            bottom = min(mj.mj_geomDistance(self.m, d, floor, int(g), 5., None) for g in sole)
            pose[2] += self.initial_ground_shift(0, bottom)
            self.runtime.reset_state(pose, vel, np.full(self.m.na, .065))
            return self.obs()

        def obs(self):
            gait = super().obs().reshape(1, -1)
            q, v = self.state()
            ref, _ = self.target()
            upper = np.concatenate([q[:, self.upper], .1 * v[:, self.upper_dofs],
                                    ref[:, self.upper] - q[:, self.upper]], axis=1)
            return np.concatenate([gait, np.clip(upper, -8, 8)], axis=1).astype(np.float32)

        def expected_clock(self):
            if self.runtime.gpu is not None:
                return self.float_clock[self.age * self.substeps]
            return super().expected_clock()

        def integrate_controls(self, u, ref):
            # The archived effort term receives only the 80 muscle excitations.
            # Upper torque never reads ref; its only source is the human action.
            self.runtime.step_physical(self._command, backup=self._backup, exoskeleton=self._device,
                                       substeps=self.substeps)

        def check_inactive_actuators(self):
            c = self.runtime.controls
            off = c.backup[self.m.actuator_gainprm[c.backup, 0] == 0]
            if np.any(self.runtime.data.actuator_force[off] != 0):
                raise ValueError("A disabled auxiliary motor delivered force")

        def advance(self, actions, *, backup=None, exoskeleton=None):
            """Workstation batch API for a single row of 106 physical actions."""
            if np.shape(actions) != (1, self.num_actions):
                raise ValueError("MyoLeg walking requires one row of 106 physical human controls")
            if self._done:
                raise RuntimeError("Reset this walking task after termination or truncation")
            controls = self.runtime.controls
            packed = controls.pack(actions[0], backup=backup, exoskeleton=exoskeleton)
            self._command, self._backup, self._device = (packed[ids] for ids in
                                                          (controls.human, controls.backup, controls.exoskeleton))
            result = super().advance(self._command[None, :80])
            self._done = bool(result[1][0] or result[2][0])
            return result

        def step_physical(self, action, **separate):
            reward, fallen, truncated = self.advance(np.asarray(action)[None], **separate)
            return self.obs(), float(reward[0]), bool(fallen[0]), bool(truncated[0])

        def step_policy(self, latent, **separate):
            return self.step_physical(self.runtime.from_policy(latent), **separate)

        def close(self):
            pass

    return MyoLegWalkingTask()
