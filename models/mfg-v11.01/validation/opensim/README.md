# Native OpenSim reference measurements

The two unscaled 75.337 kg donors are the Rajagopal 2016 and Rajagopal–Lai–Uhlrich 2023 models from `opensim-org/opensim-models`. Their exact URLs, SHA-256 hashes and muscle parameters are recorded in [the native results](opensim_reference.json). The [source directory at the pinned revision](https://github.com/opensim-org/opensim-models/tree/d9b05d470b1a481c222372c85b75772faf8f7792/Models/Rajagopal) provides the original model files.

In an environment with the `opensim==4.6` Python package, run the following from this directory. The command downloads the two models to a local cache and verifies both hashes before simulation.

```bash
python opensim_reference.py --fetch ./reference-cache ./opensim_reference.json
```

The JSON contains 612 muscle–pose measurements covering three bilateral muscles, two donors and 51 poses per donor. Each sample includes the path length, `dL_dq_m_rad` from the native moment arm with its sign reversed, a separate finite-difference derivative and six static activation requests. Each muscle uses the donor's own equilibrated fiber and compliant tendon. A request for zero activation reaches the native minimum of 0.01. The `activation` field reports the effective value. Muscle tension is positive and single-muscle torque in N·m is `−total_tendon_N × dL_dq_m_rad`.

| Right-side measurement | Rajagopal 2016 | Rajagopal–Lai–Uhlrich 2023 |
|---|---:|---:|
| `vasmed` active tension along tendon at 0° knee flexion, activation 1 | 1,995 N | 1,549 N |
| `vasmed` active tension along tendon at 60°, activation 1 | 2,351 N | 2,470 N |
| `glmax3` neutral path length | 218.89 mm | 218.89 mm |
| `glmax3` neutral hip flexion `dL/dq` | 74.83 mm/rad | 74.83 mm/rad |
| `glmax3` neutral total tension, activation 1 | 874 N | 713 N |

At the MFG deep-flexion witness (`deep_minus`, `deep_plus`), both donors' `glmax1` hip flexion derivatives changed by less than 0.00004 mm/rad across a 2×10⁻⁶ rad perturbation. At the separate `cylinder_minus` and `cylinder_plus` witness near 17° hip flexion, both donors showed a 1.275 mm path jump across just 2×10⁻⁷ rad of rotation. The local hip flexion derivative changed from 51.98 to 60.68 mm/rad. A centered finite difference across that branch reaches approximately 63.8 m/rad. `checks` flags each donor, side and affected coordinate. Continuous-curve comparisons should treat these two branch samples separately. The seven additional three-axis `holdout_` samples had no native-versus-differenced discrepancy above 2 mm/rad.

These values support a cross-model mechanical comparison. The donors differ in knee kinematics and muscle calibration and provide no direct human force observations.

The [MFG cross-check and reproducible calibration](MFG_COMPARISON.md) compares these measurements with MuJoCo before and after the two muscle revisions.
