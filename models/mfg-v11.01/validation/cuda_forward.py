"""Run three same-input CPU/CUDA forward evaluations using the archived training adapter."""
import argparse
import hashlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp


DEEP = [1.5449624384640046, .20179570410544173, -.4368813730957602]
METRICS = ("tendon_m", "arm_m_per_rad", "muscle_N", "one_muscle_Nm", "joint_Nm",
           "accel_m_s2", "accel_rad_s2")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exo-checkout", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    checkout = args.exo_checkout.resolve()
    sys.path.insert(0, str(checkout))
    sys.path.insert(0, str(checkout / "Env/MFG_Musculoskelet_V11/tools"))
    f = importlib.import_module("followup_warp")
    f.require_job_budget()
    wp.config.log_level = wp.LOG_WARNING
    with patch.object(f.walking, "model_path", return_value=args.model.resolve()):
        model = f.walking.model()
    a = f.Anatomy(model)
    refpath = f.LEGACY / "inputs/Walk_Comfortable_005.npz"
    poses, _ = f.recordings(a, refpath.parent, None, (refpath.stem,))
    feet = [[model.geom(f"C_{s}_{name}").id for name in ("foot", "bofoot1", "bofoot2")] for s in ("r", "l")]
    out = dict(xml_sha256=digest(args.model), evaluator_sha256=digest(Path(f.__file__)),
        recording_sha256=digest(refpath), versions={k: metadata.version(k) for k in ("mujoco", "mujoco-warp", "warp-lang")},
        scene="Bare human with level floor. Workstation 120-slot adapter masks 14 leg position servos.",
        method="Single forward evaluation per fresh CPU and GPU MjData. Inputs cast to float32 identically before either forward; CPU computes in float64, CUDA in float32. No simulation steps.",
        tolerance_rule="abs(CPU-CUDA) <= atol + rtol*max(abs(CPU),abs(CUDA)), per component. Archived float32 engineering bounds.",
        atol_rtol={k: f.TOL[k] for k in METRICS}, cases={})
    with wp.ScopedDevice("cuda:0"):
        f.install_native_muscle_derivative()
        if not getattr(f.derivative.deriv_smooth_vel, "native_muscle_term", False):
            raise RuntimeError("Training muscle derivative hook missing")
        out["device"] = wp.get_device().name
        gm = mw.put_model(model)
        config = f.verify_model(model, gm)
        out["all_compared_compiled_fields_equal_after_cast"] = all(x["matches_cpu_cast"] for x in config["fields"].values())
        out["compiled_fields"] = sorted(config["fields"])
        out["cpu_options"], out["cuda_options"] = config["cpu"], config["cuda"]
        out["masked_lower_gain_and_bias_zero"] = bool(config["masked_gain_zero"] and config["masked_bias_zero"])
        for case in ("walk", "deep_minus", "deep_plus"):
            source_data = mj.MjData(model)
            source = f.input_state(model, source_data, a, case, feet, {"walk": poses[12]}, DEEP, None)
            fields = {key: getattr(source_data, key).astype("float32") for key in f.PERSISTENT}
            d = mj.MjData(model)
            gd = mw.put_data(model, d, nworld=1, nconmax=64, njmax=320)
            for k, value in fields.items():
                getattr(d, k)[:] = value
                getattr(gd, k).assign(value[None])
                np.testing.assert_array_equal(getattr(gd, k).numpy()[0], getattr(d, k))
            mj.mj_forward(model, d)
            mw.forward(gm, gd)
            labels = {}
            native = f.numeric(model, d, a, feet, False, labels)
            cuda = f.numeric(model, gd, a, feet, True, None)
            rows = f.compare(model, native, cuda, labels, case, "training120", 0, "equal_float32_input")
            metrics = {r["metric"]: {k: r[k] for k in ("max_abs", "worst_absolute", "cpu", "cuda", "max_tolerance_ratio", "over", "terms")}
                       for r in rows if r["metric"] in METRICS}
            named = {}
            for i, name in enumerate(a.names):
                if name[:-2] in ("vasmed", "glmax3", "glmax1"):
                    cpu_force = float(native["metrics"]["muscle_N"][i])
                    gpu_force = float(cuda["metrics"]["muscle_N"][i])
                    named[name] = dict(cpu_N=cpu_force, cuda_N=gpu_force, difference_N=gpu_force-cpu_force)
            out["cases"][case] = dict(source=source, geometry_wrap_count_glmax1_r_cpu_cuda=[native["wrap_glmax1"], cuda["wrap_glmax1"]],
                                      metrics=metrics, selected_actuator_force=named)
            print(case, {k: v["over"] for k, v in metrics.items()}, flush=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
