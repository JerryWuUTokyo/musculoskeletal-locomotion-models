"""CUDA physics for the 106-channel human and optional separately controlled devices."""

from numbers import Integral
from pathlib import Path
import sys

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp

PACKAGE = Path(__file__).resolve().parent
STATE_FIELDS = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied")


def world_count(count):
    if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= 64:
        raise ValueError("count must be an integer in [1, 64]")
    return int(count)


def workstation_driver(folder):
    """Load the physics entry in an installed raj2015_walk training checkout."""
    folder = Path(folder).resolve()
    if not (folder / "train_warp_recordings.py").is_file():
        raise FileNotFoundError(f"Missing training driver in {folder}")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    import train_warp_recordings as driver
    if Path(driver.__file__).resolve().parent != folder:
        raise RuntimeError("Another raj2015_walk checkout was imported in this interpreter")
    return driver


def portable_upload(model, data, count):
    return mw.put_model(model), mw.put_data(model, data, nworld=count, nconmax=64, njmax=320)


def portable_capture(model, batch):
    mw.step(model, batch)
    wp.synchronize_device()
    with wp.ScopedCapture() as captured:
        mw.step(model, batch)
    return captured.graph


class CudaPhysics:
    """One native-muscle implicit simulation batch; controls are physical actuator inputs."""

    def __init__(self, model, initial_data, *, count=1, device="cuda:0", workstation=None):
        self.count = world_count(count)
        self.model = model
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("CudaPhysics requires a CUDA device")
        if workstation is not None:
            driver = workstation_driver(workstation)
            from resource_limits import require_job_budget
            require_job_budget()
            install = driver.install_native_muscle_derivative
            upload = driver.upload_training_model
            capture = driver.capture_training_step
            self.loader = "raj2015_walk.train_warp_recordings"
        else:
            if str(PACKAGE) not in sys.path:
                sys.path.insert(0, str(PACKAGE))
            from muscle_integrator import install
            upload, capture = portable_upload, portable_capture
            self.loader = "myoleg_actuators.cuda_backend"
        with wp.ScopedDevice(self.device):
            install()
            self.gpu_model, self.batch = upload(model, initial_data, self.count)
            self.graph = capture(self.gpu_model, self.batch)
            self.reset(initial_data)

    def reset(self, states):
        """Reset all worlds from one native MjData or one state per world."""
        if isinstance(states, mj.MjData):
            states = [states] * self.count
        if len(states) != self.count:
            raise ValueError("reset requires one MjData per world or one broadcast MjData")
        names = [*STATE_FIELDS]
        if self.model.neq:
            names.append("eq_active")
        if self.model.nmocap:
            names.extend(("mocap_pos", "mocap_quat"))
        fields = {name: np.stack([getattr(d, name) for d in states]) for name in names}
        with wp.ScopedDevice(self.device):
            mw.reset_data(self.gpu_model, self.batch)
            for name, array in fields.items():
                getattr(self.batch, name).assign(array.astype(bool if name == "eq_active" else np.float32))
            self.batch.time.assign(np.asarray([d.time for d in states], dtype=np.float32))
            mw.forward(self.gpu_model, self.batch)

    def step(self, controls, *, substeps=1):
        """Apply the complete control tensor and run a bounded set of captured steps."""
        if isinstance(substeps, bool) or not isinstance(substeps, Integral) or substeps <= 0:
            raise ValueError("substeps must be a positive integer")
        array = np.asarray(controls, dtype=np.float32)
        if array.shape != (self.count, self.model.nu) or not np.isfinite(array).all():
            raise ValueError(f"expected finite controls with shape {(self.count, self.model.nu)}")
        with wp.ScopedDevice(self.device):
            self.batch.ctrl.assign(array)
            for _ in range(substeps):
                wp.capture_launch(self.graph)
            if int(self.batch.nacon.numpy()[0]) >= self.batch.naconmax or np.any(self.batch.nefc.numpy() >= self.batch.njmax):
                raise RuntimeError("GPU contact or constraint storage reached capacity")
