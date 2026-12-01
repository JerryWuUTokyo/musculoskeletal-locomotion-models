# MFG v11.01 static cross-check

The published MFG XML was compiled with MuJoCo 3.12.0 and evaluated side by side with the original MFG and its preceding symmetric model. Each MFG run produced 150 muscle–pose records. The donor curves came from native OpenSim 4.6 evaluations of the two pinned Rajagopal-family models. [OpenSim source and sampling protocol](README.md) · [Static measurements and errors](comparison.json)

![Vastus medialis and inferior gluteus maximus force and torque curves on MFG and both OpenSim donors](muscle-curves.png)

At each geometry, the MuJoCo sampler resets the model, projects all dependent patellar coordinates, zeros velocity and evaluates the actual force at activation 0 and 1. Effective knee derivatives include the polynomial patellar coupling. In the donor files, active and elastic passive forces are reported along the tendon. Requested zero activation reaches OpenSim's native minimum, 0.01, so the comparison uses the separately reported elastic component. Signed single-muscle torque is tension times the negative path derivative with respect to the indicated independent angle. Each model contributes its own actual force at activation 0.35. The plots use absolute N and N·m. In normalized error scores each muscle uses its own maximum isometric force.

## Vastus medialis

The prior model inherited the original right side's lower active force–length limit, 0.682608. On the same right-side geometry we evaluated the two original limits at every 15° of knee flexion, from 0° through 120°. The alternative left-side value, 0.412194, reduced the pooled active-force RMSE from 0.2724 to 0.1700 in units of maximum force. This single value was adopted bilaterally. Muscle geometry, maximum force, the descending limb and the passive law retain their prior values.

At full knee extension the right muscle's active tendon tension rose from 88.7 N to 1,367.0 N. The two donors produce 1,994.5 N and 1,548.8 N, respectively. At activation 0.35 the MFG knee extension moment changed from −1.38 to −21.19 N·m, with donors at −32.25 and −23.48 N·m. There is still appreciable model spread in passive tension and capacity at deeper knee flexion. At 16 interleaved held-out angles, active-force RMSE / F0 improved from 0.2784 to 0.1928 against 2016 and from 0.1794 to 0.1273 against 2023. Corresponding single-muscle knee moment RMSE improved from 10.27 to 3.52 N·m and from 7.71 to 3.27 N·m.

## Inferior gluteus maximus

Both donors reproduce the MFG glmax3 path closely. Across the seven additional multi-axis poses, maximum absolute path error is 0.000026 mm and maximum derivative error across hip components is 0.034 mm/rad. The prior MFG effective affine length mapping implied an optimal fiber length of 0.40805 m and a slack offset of −0.25971 m. The sampled path and both donors' fiber curves support revising the normalization and force–length shape on the existing path.

At six sagittal hip poses (−15°, 0°, 15°, 30°, 45°, 60°), a linear fit to mean donor normalized fiber length at activation 1 gives effective L0 = 0.181550 m and LT = +0.061258 m. These are coefficients in MuJoCo's simplified muscle law. The actuation `lengthrange` endpoints encode the measured path at the two ends of this calibration sweep. They carry no runtime clipping. Three remaining shape coefficients minimize the summed squared error against both donors' static active and elastic passive forces divided by each donor's maximum isometric force. The maximum isometric force of 928.184 N and the force–velocity parameters are preserved. The full five-parameter fit is reproducible from the saved native samples. [Calibration parameters](calibration.json)

| glmax3 test, right side | Against OpenSim 2016, prior → v11.01 | Against OpenSim 2023, prior → v11.01 |
|---|---:|---:|
| 8 held-out poses, active tension RMSE/F0 | 0.1329 → 0.1129 | 0.1739 → 0.1151 |
| 8 held-out poses, elastic passive tension RMSE/F0 | 0.0166 → 0.0221 | 0.0249 → 0.0137 |
| 8 held-out poses, hip flexion moment RMSE at activation 0.35 | 2.41 → 1.18 N·m | 4.83 → 2.39 N·m |
| 7 additional held-out poses, active tension RMSE/F0 | 0.2836 → 0.1227 | 0.1951 → 0.1443 |
| 7 additional held-out poses, elastic passive tension RMSE/F0 | 0.1497 → 0.0808 | 0.0230 → 0.0772 |
| 7 additional held-out poses, hip flexion moment RMSE at activation 0.35 | 4.01 → 4.23 N·m | 4.97 → 2.23 N·m |

The additional poses span −10° to 75° hip flexion with nonzero adduction and rotation. At the deep-flexion witness near 88.52°, the old and new glmax3 passive tensions were 65 N and 233 N, with donors at 414 N and 89 N. At full activation the new active component of 382 N falls below both donors (435 N and 675 N). At activation 0.35 the new total is 367 N, with donors at 566 and 315 N. Model disagreement remains relevant for deep flexion and for estimates of individual muscle forces. Both MFG sides agree to 4×10⁻¹³ N or better in the sampled static tests.

## Superior gluteus maximus wrap

At the deep-hip witness the spherical wrap reproduced the previous 109.90 N·m difference in the right glmax1 flexion moment across a 2×10⁻⁶ radian change in hip flexion. Original MFG differed by 0.000032 N·m and both donors by less than 0.00002 N·m. At the separate original-cylinder endpoint, varying hip rotation by 2×10⁻⁷ rad caused a 1.256 mm jump in original MFG and a 1.275 mm jump in both donors. With the current sphere the length change is 0.00000154 mm. Reverting to the cylinder would restore the endpoint discontinuity. A deep-flexion application needs a new wrap or path that passes both witness tests, plus multi-axis moment-arm and force tests in gait and loaded deep movements. Static cross-model compatibility supplies an engineering benchmark. In-vivo force validity and dynamic task performance require independent data.

## Reproduction

From the model directory, first run `python prepare.py --fetch` to generate the model with its upstream assets. The following commands use the checked-in native measurements for the original, preceding version, and both donors. The MuJoCo environment needs NumPy, SciPy and Matplotlib.

```bash
cd validation/opensim
python measure_mfg.py --xml ../../build/mfg-v11.01.xml --output mfg-v11.01.csv
python calibrate_curves.py --original mfg-original.csv --previous mfg-predecessor.csv \
  --donors opensim_reference.json --output calibration.json
python compare_curves.py --original mfg-original.csv --previous mfg-predecessor.csv \
  --release mfg-v11.01.csv --donors opensim_reference.json \
  --output comparison.json --figure muscle-curves.png
```

The raw original MFG XML SHA-256 is `155cd3c496170bfddb9487dac6005bffde04afb7f013b7130ee664196dbb7100`. The preceding symmetric research XML is `8e7e76e8a5b012c34ea89703366273f5dd2a2086339be8862fad70edb4a3b9dd`. The checked v11.01 XML is `db2578ad9053d99542e5de8a36d13dba990c76ca26c77fce7ee9a83408a24e0f`. Re-run the same sampler with each previous MJCF and its assets to regenerate either comparison input. Donor download and verification use the separate OpenSim command in this directory's README.
