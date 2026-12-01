"""Compare physical models with absent and disabled reserves, using the CUDA training loader."""

import argparse
from importlib import metadata
import hashlib
import json
from pathlib import Path
import sys

import mujoco as mj
import mujoco_warp as mw
from mujoco_warp._src import derivative
import numpy as np
import warp as wp

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from cuda_backend import CudaPhysics, STATE_FIELDS, workstation_driver
from load_model import Controls, MODEL_XML, load_scene, project_couplings


# Absolute floor and relative tolerance. Native/CUDA bounds are wider because
# MuJoCo's float64 and Warp's float32 contact and equality solvers may diverge.
WITHIN = {
    "qpos": (3e-6, 2e-6), "qvel": (5e-4, 2e-5), "act": (2e-6, 2e-6),
    "M": (3e-5, 1e-5), "cinert": (3e-5, 1e-5),
    "qfrc_passive": (2e-3, 2e-5), "qfrc_actuator": (2e-3, 2e-5),
    "actuator_force": (3e-2, 2e-5), "qacc": (0.1, 1e-4),
}
CROSS = dict(WITHIN, qpos=(3e-4, 3e-4), qvel=(8e-2, 0.02), act=(1e-5, 1e-5),
             M=(3e-4, 1e-4), cinert=(3e-4, 1e-4),
             qfrc_passive=(0.3, .015), qfrc_actuator=(0.4, .015),
             actuator_force=(2.0, .02), qacc=(4.0, .04))
STATIC = ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat",
          "dof_armature", "dof_damping", "jnt_range", "jnt_actfrcrange", "jnt_actfrclimited",
          "eq_type", "eq_data", "jnt_axis", "geom_size", "geom_pos", "geom_quat")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initial(m, case, seed):
    d = mj.MjData(m)
    rng = np.random.default_rng(seed)
    for side, knee in (("r", .23), ("l", .48)):
        for joint, q in (("knee_angle", knee), ("hip_flexion", .5*knee),
                         ("ankle_angle", -.04), ("hip_adduction", -.045)):
            d.qpos[m.joint(joint + "_" + side).qposadr[0]] = q
    for i in range(80, 106):
        j = m.actuator_trnid[i, 0]
        d.qpos[m.jnt_qposadr[j]] += 0.008 * np.sin(i)
    d.qvel[:] = rng.uniform(-0.055, 0.055, m.nv)
    project_couplings(m, d)
    d.act[:] = rng.uniform(.03, .18, m.na)
    d.ctrl[:106] = command(m, 0)[:106]
    d.qfrc_applied[m.joint("hip_flexion_r").dofadr] = 2.0
    d.xfrc_applied[m.body("femur_l").id, :3] = [1.25, 2.5, -.5]
    mj.mj_forward(m, d)
    floor = m.geom("floor").id
    feet = [i for i in range(m.ngeom) if "foot_col" in (m.geom(i).name or "")]
    if not feet:
        raise ValueError("Could not identify the official MyoLeg foot collision geometries")
    distances = [mj.mj_geomDistance(m, d, floor, i, 4., None) for i in feet]
    d.qpos[m.joint("root").qposadr[0]+2] += (0.10 if case == "flight" else -.0015) - min(distances)
    # Ensure native and CUDA start with precisely the same representable input.
    for name in STATE_FIELDS:
        arr = getattr(d, name)
        arr[:] = arr.astype(np.float32)
    return d


def command(m, tick):
    phase = tick * .18
    values = np.r_[.09+.055*np.sin(.13*np.arange(80)+phase),
                   0.12*np.cos(.41*np.arange(26)+phase)]
    controls = Controls(m)
    full = controls.pack(controls.from_unit(values)).astype(np.float32)
    if len(controls.backup):
        # Intentionally bypass action routing and hit both sides of every raw
        # control range. A command mask in a policy wrapper could not pass.
        signs = np.where((np.arange(len(controls.backup))+tick) % 2 == 0, 1., -1.)
        full[controls.backup] = signs * (90. + np.arange(len(controls.backup)))
    return full


def snapshot(d, gpu):
    def get(k):
        a = getattr(d, k)
        return a.numpy()[0].copy() if gpu else a.copy()
    fields = {k: get(k) for k in WITHIN}
    f = fields["actuator_force"]
    fields["actuator_force"] = f[:106].copy()
    backup = float(np.max(np.abs(f[106:]), initial=0))
    direct = float(np.max(np.abs(f[80:106] - get("ctrl")[80:106])))
    return fields, backup, direct


def run_case(m, cuda, name, seed):
    d = initial(m, name, seed)
    d.ctrl[:] = command(m, 0)
    d.qacc_warmstart[:] = 0.
    cuda.reset(d)
    for field in ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied"):
        np.testing.assert_array_equal(getattr(cuda.batch, field).numpy()[0],
                                      getattr(d, field).astype(np.float32))
    cpu, gpu = [], []
    peaks = {"disabled_raw_output": 0., "direct_motor_error": 0.}
    ground = {"cpu": [], "cuda": []}
    for tick in range(17):
        u = command(m, tick)
        d.ctrl[:] = u
        cuda.batch.ctrl.assign(u[None])
        if tick:
            mj.mj_step(m, d)
            cuda.step(u[None], substeps=1)
        else:
            mj.mj_forward(m, d)
            mw.forward(cuda.gpu_model, cuda.batch)
        for store, data, device in ((cpu, d, "cpu"), (gpu, cuda.batch, "cuda")):
            fields, back, primary = snapshot(data, device == "cuda")
            store.append(fields)
            peaks["disabled_raw_output"] = max(peaks["disabled_raw_output"], back)
            peaks["direct_motor_error"] = max(peaks["direct_motor_error"], primary)
            floor = m.geom("floor").id
            ids = data.contact.geom.numpy()[:int(data.nacon.numpy()[0])] if device == "cuda" else data.contact.geom
            ground[device].append(int(np.count_nonzero((ids == floor).any(axis=1))))
    return cpu, gpu, peaks, ground


def identify(m, name, i):
    if name in {"qvel", "qacc", "qfrc_actuator", "qfrc_passive"}:
        joint = m.joint(m.dof_jntid[i])
        component = i - joint.dofadr[0]
        linear = joint.type[0] == mj.mjtJoint.mjJNT_SLIDE or (
            joint.type[0] == mj.mjtJoint.mjJNT_FREE and component < 3)
        units = {"qvel": ("m/s", "rad/s"), "qacc": ("m/s^2", "rad/s^2"),
                 "qfrc_actuator": ("N", "N m"), "qfrc_passive": ("N", "N m")}
        return joint.name, units[name][int(not linear)]
    if name == "qpos":
        j = np.searchsorted(m.jnt_qposadr, i, side="right") - 1
        joint = m.joint(j)
        if joint.type[0] == mj.mjtJoint.mjJNT_FREE:
            units = "m" if i-joint.qposadr[0] < 3 else "quaternion component"
        else:
            units = "m" if joint.type[0] == mj.mjtJoint.mjJNT_SLIDE else "rad"
        return joint.name, units
    if name in {"actuator_force", "act"}:
        return m.actuator(i).name, ("1" if name == "act" else ("N" if i < 80 else "N m"))
    if name == "cinert":
        return m.body(i).name, "spatial inertia component"
    return "packed inertia matrix", "coordinate-dependent inertia"


def compare(m, a, b, tolerances):
    out = {}
    for name, (atol, rtol) in tolerances.items():
        aa = np.stack([r[name] for r in a]).astype(float)
        bb = np.stack([r[name] for r in b]).astype(float)
        if not np.isfinite(aa).all() or not np.isfinite(bb).all():
            raise ArithmeticError(f"nonfinite values in {name}")
        delta = np.abs(aa-bb)
        index = tuple(map(int, np.unravel_index(delta.argmax(), delta.shape)))
        ratio = delta / (atol + rtol * np.maximum(np.abs(aa), np.abs(bb)))
        label, unit = identify(m, name, index[1])
        out[name] = dict(largest_absolute_object=label, units=unit, initial_max=float(delta[0].max()), max_abs=float(delta[index]),
                         largest_absolute_index=list(index), max_tolerance_ratio=float(ratio.max()),
                         exceeded=int(np.count_nonzero(ratio > 1)))
    return out


def compiled(m, gpu):
    result = {}
    for name in STATIC:
        native = getattr(m, name).copy()
        field = getattr(gpu, name)
        cuda = field.numpy()
        if cuda.shape == (1,) + native.shape:
            cuda = cuda[0]
        if cuda.shape != native.shape:
            raise ValueError(f"CPU and GPU shapes differ for {name}: {native.shape}, {cuda.shape}")
        np.testing.assert_array_equal(cuda, native.astype(cuda.dtype))
        result[name] = (native, cuda)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workstation", type=Path, help="Use the installed raj2015_walk training driver")
    p.add_argument("--xml", type=Path, default=MODEL_XML)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    out = dict(model_sha256=digest(args.xml),
               source_sha256={p.name: digest(p) for p in (Path(__file__), PACKAGE/"cuda_backend.py",
                      PACKAGE/"muscle_integrator.py", PACKAGE/"load_model.py")},
               versions={k: metadata.version(k) for k in
               ("mujoco", "mujoco-warp", "warp-lang")}, device=wp.get_device("cuda:0").name,
               worlds=1, steps=16, seed=62753,
               sample_timing="Fresh forward at tick 0. Later snapshots read ordinary training step outputs: positions and velocities are post-integration; forces and acceleration are from that step solve.",
               force_units="Muscle N, hinge motor N m, root force N and moment N m",
               approximation="Per-component abs(a-b) <= absolute + relative * max(abs(a),abs(b)); qacc and qvel include angular and linear coordinates. max index begins with the physics tick. No policy or optimizer.",
               within_cuda_tolerance=WITHIN, cpu_cuda_tolerance=CROSS, cases={})
    driver = workstation_driver(args.workstation) if args.workstation else None
    base, structural = {}, None
    with wp.ScopedDevice("cuda:0"):
        for mode in ("absent", "disabled"):
            m, d = load_scene(args.xml, backups=mode)
            if driver:
                cuda = driver.make_myoleg_actuators_cuda(m, d, model_dir=PACKAGE, count=1)
                out["workstation_sha256"] = digest(driver.__file__)
            else:
                cuda = CudaPhysics(m, d)
            if not getattr(derivative.deriv_smooth_vel, "native_muscle_term", False):
                raise RuntimeError("Training muscle-velocity derivative was not installed")
            out["training_loader"] = cuda.loader
            if driver:
                from locomotion import muscle_integrator as native_hook
                out["workstation_muscle_derivative_sha256"] = digest(native_hook.__file__)
                if out["workstation_muscle_derivative_sha256"] != out["source_sha256"]["muscle_integrator.py"]:
                    raise ValueError("Source for the public and workstation native-muscle hooks differs")
            out["dt_s"] = m.opt.timestep
            out.setdefault("channels", {})[mode] = int(m.nu)
            out.setdefault("physics", {})[mode] = {k: int(getattr(m, k)) for k in
                                                   ("nbody", "njnt", "nv", "nq", "na", "neq", "ngeom")}
            state = compiled(m, cuda.gpu_model)
            if mode == "absent":
                structural = state
            else:
                for name in state:
                    for j in (0, 1):
                        np.testing.assert_array_equal(structural[name][j], state[name][j])
                out["compiled_arrays_identical"] = list(state)
            for name in ("flight", "foot_contact"):
                cpu, gpu, peaks, counts = run_case(m, cuda, name, out["seed"])
                case = out["cases"].setdefault(name, {})
                case[mode] = dict(cpu_cuda=compare(m, cpu, gpu, CROSS), output_checks=peaks,
                                  floor_contact_count=counts)
                if mode == "absent":
                    base[name] = (cpu, gpu)
                    _, second_gpu, _, _ = run_case(m, cuda, name, out["seed"])
                    case["repeat_absent_cuda"] = compare(m, gpu, second_gpu, WITHIN)
                else:
                    case["absent_vs_disabled"] = dict(cpu=compare(m, base[name][0], cpu, WITHIN),
                                                      cuda=compare(m, base[name][1], gpu, WITHIN))
            del cuda
        # Positive control: establish that the same physical motor transmissions
        # deliver their intended efforts when the explicit enabled model is used.
        m, d = load_scene(args.xml, backups="enabled")
        if driver:
            cuda = driver.make_myoleg_actuators_cuda(m, d, model_dir=PACKAGE, count=1)
        else:
            cuda = CudaPhysics(m, d)
        c = Controls(m)
        d = initial(m, "flight", out["seed"])
        d.ctrl[:] = 0.
        cuda.reset(d)
        cpu_rest = np.empty(m.nv)
        mj.mj_forward(m, d)
        cpu_rest[:] = d.qfrc_actuator
        gpu_rest = cuda.batch.qfrc_actuator.numpy()[0].copy()
        commands = np.where(np.arange(len(c.backup)) % 2, -0.5, 0.5)
        d.ctrl[c.backup] = commands
        cuda.batch.ctrl.assign(d.ctrl.astype(np.float32)[None])
        mw.forward(cuda.gpu_model, cuda.batch)
        mj.mj_forward(m, d)
        cpu_force, gpu_force = d.actuator_force[c.backup], cuda.batch.actuator_force.numpy()[0, c.backup]
        np.testing.assert_array_equal(cpu_force, commands)
        np.testing.assert_array_equal(gpu_force, commands)
        target = np.zeros(m.nv)
        for i, cmd in zip(c.backup, commands):
            jid = m.actuator_trnid[i, 0]
            adr = m.jnt_dofadr[jid]
            width = 6 if jid == m.joint("root").id else 1
            target[adr:adr+width] += cmd*m.actuator_gear[i, :width]
        np.testing.assert_allclose(d.qfrc_actuator-cpu_rest, target, rtol=0., atol=2e-10)
        np.testing.assert_allclose(cuda.batch.qfrc_actuator.numpy()[0]-gpu_rest, target, rtol=0., atol=1e-3)
        out["explicitly_enabled_positive_control"] = dict(
            named_actuators=[m.actuator(i).name for i in c.backup],
            requested_and_delivered_efforts=commands.tolist(),
            cpu_max_generalized_error=float(np.max(abs(d.qfrc_actuator-cpu_rest-target))),
            cuda_max_generalized_error=float(np.max(abs(cuda.batch.qfrc_actuator.numpy()[0]-gpu_rest-target))))
    equivalent = all(not r["exceeded"] for c in out["cases"].values() for engine in
                     c["absent_vs_disabled"].values() for r in engine.values())
    exact_output = all(v == 0 for c in out["cases"].values() for mode in ("absent", "disabled")
                       for v in c[mode]["output_checks"].values())
    coverage = all(counts[0] == 0 if name == "flight" else counts[0] > 0
                   for name, case in out["cases"].items() for mode in ("absent", "disabled")
                   for counts in case[mode]["floor_contact_count"].values())
    out["backup_off_equivalence_passed"] = equivalent and exact_output and coverage
    out["cpu_cuda_short_trajectory_within_tolerances"] = all(
        not r["exceeded"] for c in out["cases"].values() for mode in ("absent", "disabled")
        for r in c[mode]["cpu_cuda"].values())
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out["training_loader"], out["channels"], "backup disabled equivalence:",
          out["backup_off_equivalence_passed"], "backend trajectory parity:",
          out["cpu_cuda_short_trajectory_within_tolerances"], flush=True)
    if not out["backup_off_equivalence_passed"] or not out["cpu_cuda_short_trajectory_within_tolerances"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
