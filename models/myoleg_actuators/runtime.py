"""Policy-to-physics interface for CPU MuJoCo and the workstation Warp backend."""
from pathlib import Path

import mujoco as mj
import numpy as np

from load_model import Controls, HUMAN_WIDTH, MUSCLE_WIDTH, load_scene, project_couplings


class HumanRuntime:
    """Forward one physical human with an optional backup or independent device command."""
    num_actions = HUMAN_WIDTH

    def __init__(self, xml=None, *, backend="cpu", workstation=None, exoskeleton_names=(), **model_options):
        self.model, self.data = load_scene(xml, exoskeleton_names=exoskeleton_names, **model_options)
        self.controls = Controls(self.model, exoskeleton_names=exoskeleton_names)
        self.gpu = None
        if backend == "cuda":
            from cuda_backend import CudaPhysics
            self.gpu = CudaPhysics(self.model, self.data, workstation=workstation)
        elif backend != "cpu":
            raise ValueError(f"Unknown backend {backend!r}")

    def reset_state(self, qpos, qvel, act):
        m, d = self.model, self.data
        # Accept views of the current MjData as inputs, including an in-place
        # episode reset. mj_resetData would otherwise erase the requested state.
        qpos, qvel, act = (np.array(x, dtype=float, copy=True) for x in (qpos, qvel, act))
        for value, size in ((qpos, m.nq), (qvel, m.nv), (act, m.na)):
            if np.shape(value) != (size,) or not np.isfinite(value).all():
                raise ValueError(f"State field requires {size} finite values")
        if np.any((act[:MUSCLE_WIDTH] < 0) | (act[:MUSCLE_WIDTH] > 1)):
            raise ValueError("Muscle activations must be in [0, 1]")
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.act[:] = qpos, qvel, act
        mj.mj_normalizeQuat(m, d.qpos)
        project_couplings(m, d)
        mj.mj_forward(m, d)
        if self.gpu is not None:
            self.gpu.reset(d)

    def step_physical(self, human, *, backup=None, exoskeleton=None, substeps=1):
        if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        ctrl = self.controls.pack(human, backup=backup, exoskeleton=exoskeleton)
        if ctrl.ndim != 1:
            raise ValueError("HumanRuntime expects a single action vector")
        if self.gpu is None:
            self.data.ctrl[:] = ctrl
            mj.mj_step(self.model, self.data, nstep=int(substeps))
        else:
            import mujoco_warp as mw
            import warp as wp
            self.gpu.step(ctrl[None, :], substeps=substeps)
            with wp.ScopedDevice(self.gpu.device):
                mw.get_data_into(self.data, self.model, self.gpu.batch, world_id=0)
        return self.data

    def from_policy(self, latent):
        """Map the 106 Gaussian PPO coordinates to actual excitation and signed N·m.

        The stock PPO runner stores and scores the latent sample. The deterministic
        sigmoid/tanh action map runs after scoring, for both training and inference.
        """
        x = self.controls._check(latent, HUMAN_WIDTH)
        unit = np.empty_like(x, dtype=np.result_type(x.dtype, np.float32))
        unit[..., :MUSCLE_WIDTH] = 0.5 * (1. + np.tanh(0.5 * x[..., :MUSCLE_WIDTH]))
        unit[..., MUSCLE_WIDTH:] = np.tanh(x[..., MUSCLE_WIDTH:])
        return self.controls.from_unit(unit)

    def step_policy(self, latent, **kwargs):
        return self.step_physical(self.from_policy(latent), **kwargs)


def make_ppo_actor(exo_checkout, num_actor_obs, num_critic_obs, **kwargs):
    """Use the existing exo_terrain PPO policy with the human action width."""
    import sys
    checkout = Path(exo_checkout).resolve()
    if not (checkout / "RL/modules/actor_critic.py").is_file():
        raise FileNotFoundError(f"Expected exo_terrain working tree at {checkout}")
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    from RL.modules.actor_critic import ActorCritic
    module = sys.modules[ActorCritic.__module__]
    if Path(module.__file__).resolve() != checkout / "RL/modules/actor_critic.py":
        raise ValueError("A different exo_terrain checkout was imported")
    return ActorCritic(num_actor_obs=num_actor_obs, num_critic_obs=num_critic_obs,
                       num_actions=HUMAN_WIDTH, **kwargs)
