# CUDA locomotion integration

The workstation training implementation uses MuJoCo and mujoco-warp 3.12.0 with Warp 1.17.0, the project's implicit muscle force–velocity derivative and a captured step on a CUDA device. The model package includes the derivative and a portable loader for use without the workstation repository. Its control tensor contains physical inputs for all compiled channels. The higher-level `runtime.HumanRuntime` and `load_model.Controls` route the 106 human actions and independently supplied device or backup efforts.

The workstation patch exposes `train_warp_recordings.make_myoleg_actuators_cuda(model, data, model_dir=..., count=1)` in the existing driver. Its model transfer and graph capture use the same functions as `WarpPhysics`. Existing MFG callers retain their muscle/position-reference interface. MyoLeg callers supply the signed torque tensor. The default CUDA constructor uses a single world. The workstation entry checks the existing memory-budget guard before allocating worlds.

The patch applies to `train_warp_recordings.py` with SHA-256 `8ddaae01060fc0ef36d1bdc8c3390520f043550633bccfc7f5c6473ea8ace235`. The resulting SHA-256 is `f84c93f9bda70bf28e3b7af5bcdfeec26c67fd3a93dc02349e72bf8d8eeda432`. On an unpatched copy, set `patch_file` to the absolute path to [the patch](raj2015_walk.patch) and run the following from the training driver directory.

```bash
git apply --check "$patch_file"
git apply "$patch_file"
sha256sum train_warp_recordings.py
```

To repeat the paired CUDA physics check on a configured workstation, set `m` to this model directory, `ws` to the training driver directory and `py` to the existing environment's Python executable.

```bash
bash "$ws/run_model_check.sh" "$py" "$m/validation/check_cuda.py" \
    --workstation "$ws" --output /tmp/myoleg-workstation-cuda.json
```

The same check can run directly against the portable default loader on a machine with the matching CUDA dependencies.

```bash
python validation/check_cuda.py --output /tmp/myoleg-portable-cuda.json
```

The [workstation measurement](../validation/cuda.json) compares absent and disabled backups in an aerial pose and a contacting pose. For each backend the inputs are cast to float32 before both initial forwards. The test applies 16 ordinary captured CUDA or CPU physics steps, checks all 20 disabled raw outputs under alternating commands past both control bounds, checks all 26 direct torques, and repeats an unchanged GPU model to measure run-to-run variation. A positive control separately enables the backups and verifies the requested force and torque in the generalized coordinates. Each metric includes its tolerance, units, maximum discrepancy and step index. The GPU result has small float32 variation in the within-backend trajectory comparison.

## Workstation walking task

The independent [walking task patch](walking_task.patch) adds `walking.make_model_task("myoleg_actuators", ...)` and exposes the disabled-actuator check as a method on the archived walking environment. The existing MFG task retains its 14-channel assertion. The adapter in [walking_task.py](../walking_task.py) reuses the existing walking target, lower gait observations, movement reward and failure criteria. Its actor receives the 368 archived features followed by 26 upper angles, 26 scaled upper velocities and 26 upper reference-angle errors. Its 106 actions drive all muscles and upper joints. The archived cost for mean squared muscle excitation uses the 80 biological controls. Human upper torques, optional backup commands and device drives are routed separately. Existing 80-output checkpoints require a new upper torque policy before use.

For a matching archived workstation checkout, apply the patch once. The verified source and patched `walking.py` SHA-256 digests are `5889bcb4f1298acb382eecc3fb96e79d45418c1f538a1becf5147ce2ad54ff17` and `4f3916b36bc60307a486979dac2f5fea3b89e750c3bc7498f47360017be7cc31`.

```bash
raj=/path/to/raj2015_walk
model=/path/to/musculoskeletal-locomotion-models/models/myoleg_actuators
git -C "$raj" apply --check "$model/integration/walking_task.patch"
git -C "$raj" apply "$model/integration/walking_task.patch"
```

Run the native or CUDA `check_walking.py` command in [the model README](../README.md) to execute reset, observation, inference, three 20-ms control steps and a separate failure test. This single-world harness does not update a policy. It uses an existing on-disk reference and the original task implementation.
