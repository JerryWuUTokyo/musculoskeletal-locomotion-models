"""Measure bilateral knee and hip muscle function in two pinned OpenSim models."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import opensim as osim


REVISION = "d9b05d470b1a481c222372c85b75772faf8f7792"
HASHES = {
    "Rajagopal2016": "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4",
    "RajagopalLaiUhlrich2023": "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec",
}
JOINTS = ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle")
DEEP = (1.5449624384640046, 0.20179570410544173, -0.4368813730957602)
LEVELS = (0., .1, .3, .35, .6, 1.)
MUSCLES = ("glmax1", "glmax3", "vasmed")


def poses():
    for knee in range(0, 121, 5):
        yield f"knee_{knee}", (0., 0., 0., math.radians(knee))
    hips = [(x, 0, 0) for x in (-15, 0, 15, 30, 45, 60)]
    hips += [(0, a, 0) for a in (-10, 10)] + [(0, 0, r) for r in (-15, 15)]
    hips += [(30, a, r) for a in (-10, 10) for r in (-15, 15)]
    for x, a, r in hips:
        yield f"hip_{x}_{a}_{r}", tuple(map(math.radians, (x, a, r, 0)))
    held_out = ((-10, 8, -12), (10, -8, 12), (20, 8, 12), (40, -8, -12),
                (50, 8, -12), (65, -8, 12), (75, 8, -12))
    for x, a, r in held_out:
        yield f"holdout_{x}_{a}_{r}", tuple(map(math.radians, (x, a, r, 0)))
    for name, rot in (("minus", -.42037094), ("plus", -.42037074)):
        yield "cylinder_" + name, (.2987754268561635, .09638322766168797, rot, 0.)
    for name, offset in (("minus", -1e-6), ("center", 0), ("plus", 1e-6)):
        yield "deep_" + name, (DEEP[0] + offset, DEEP[1], DEEP[2], 0.)


def verify_source(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source revision mismatch: {path.name}")
    # The donor's beta coordinate is the knee angle, with a separate nonlinear
    # CustomJoint defining physical patellar motion. Verify before setting it.
    root = ET.parse(path)
    for side in ("r", "l"):
        name = f"patellofemoral_knee_angle_{side}_con"
        constraint = root.find(f".//CoordinateCouplerConstraint[@name='{name}']")
        assert constraint.findtext("independent_coordinate_names") == f"knee_angle_{side}"
        assert constraint.findtext("dependent_coordinate_name") == f"knee_angle_{side}_beta"
        coeff = constraint.findtext("coupled_coordinates_function/LinearFunction/coefficients")
        assert [float(x) for x in coeff.split()] == [1., 0.]
        assert float(constraint.findtext("scale_factor")) == 1.


class Probe:
    def __init__(self, source, path):
        self.source = source
        self.model = osim.Model(str(path))
        self.base = self.model.initSystem()
        self.coordinates = self.model.getCoordinateSet()
        for i in range(self.coordinates.getSize()):
            self.coordinates.get(i).setSpeedValue(self.base, 0.)
        self.muscles = {}
        for name in MUSCLES:
            for side in ("r", "l"):
                key = f"{name}_{side}"
                self.muscles[key] = osim.Millard2012EquilibriumMuscle.safeDownCast(
                    self.model.updMuscles().get(key))

    def state(self, q):
        # Independent left/right coordinates have identical anatomical signs.
        s = osim.State(self.base)
        for side in ("r", "l"):
            for joint, value in zip(JOINTS, q):
                self.coordinates.get(f"{joint}_{side}").setValue(s, value, False)
            self.coordinates.get(f"knee_angle_{side}_beta").setValue(s, q[-1], False)
        self.model.realizeVelocity(s)
        return s

    def finite_difference(self, q):
        out = {name: {} for name in self.muscles}
        h = 1e-5
        for j, joint in enumerate(JOINTS):
            coord = self.coordinates.get(joint + "_r")
            lo = max(q[j] - h, coord.getRangeMin())
            hi = min(q[j] + h, coord.getRangeMax())
            qlo, qhi = list(q), list(q)
            qlo[j], qhi[j] = lo, hi
            sl, sh = self.state(qlo), self.state(qhi)
            for name, m in self.muscles.items():
                out[name][joint] = (m.getLength(sh) - m.getLength(sl)) / (hi - lo)
        return out

    def sample(self, label, q):
        fd = self.finite_difference(q)
        state = self.state(q)
        for name, m in self.muscles.items():
            side = name[-1]
            # Native OpenSim moment arms are torques per positive tensile force.
            # dL/dq = -momentArm reproduces MuJoCo's actuator_moment convention.
            dlength = {j: -m.computeMomentArm(state, self.coordinates.get(f"{j}_{side}"))
                       for j in JOINTS}
            forces = {}
            for requested in LEVELS:
                s = osim.State(state)
                m.setActivation(s, requested)
                m.computeInitialFiberEquilibrium(s)
                self.model.realizeDynamics(s)
                forces[str(requested)] = {
                    "activation": m.getActivation(s),
                    "fiber_m": m.getFiberLength(s),
                    "normalized_fiber_length": m.getNormalizedFiberLength(s),
                    "tendon_m": m.getTendonLength(s),
                    "fiber_speed_m_s": m.getFiberVelocity(s),
                    "active_tendon_axis_N": m.getActiveFiberForceAlongTendon(s),
                    "passive_elastic_tendon_axis_N": m.getPassiveFiberElasticForceAlongTendon(s),
                    "passive_damping_tendon_axis_N": m.getPassiveFiberDampingForceAlongTendon(s),
                    "total_tendon_N": m.getTendonForce(s),
                }
            yield {
                "source": self.source, "sample": label, "hip_deg": list(map(math.degrees, q[:3])),
                "knee_deg": math.degrees(q[-1]), "muscle": name, "path_m": m.getLength(state),
                "max_isometric_force_N": m.getMaxIsometricForce(),
                "dL_dq_m_rad": dlength, "finite_difference_dL_dq_m_rad": fd[name],
                "active_static_a1_N": forces["1.0"]["active_tendon_axis_N"], "static": forces,
            }

    def muscle_parameters(self):
        return {name: {
            "max_isometric_force_N": m.getMaxIsometricForce(),
            "optimal_fiber_length_m": m.getOptimalFiberLength(),
            "tendon_slack_length_m": m.getTendonSlackLength(),
            "optimal_pennation_rad": m.getPennationAngleAtOptimalFiberLength(),
            "minimum_activation": m.getMinimumActivation(),
            "ignore_tendon_compliance": m.get_ignore_tendon_compliance(),
        } for name, m in self.muscles.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="Directory containing both pinned .osim files")
    parser.add_argument("output", type=Path, help="Output JSON with all measurements")
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned .osim files to source_dir")
    args = parser.parse_args()
    osim.Logger.setLevelString("Error")
    result = {
        "engine": osim.GetVersionAndDate(), "sources": {},
        "state_protocol": "Unscaled donors, all speeds zero, native Millard muscle and tendon equilibrated at each requested activation. A zero request clamps to the donor's native minimum activation; zero-activation estimates are not substituted.",
        "coordinates": "Right hip ordered flexion(+Z), adduction(+X), internal rotation(+Y). The left uses the same anatomical signs and mirrored axes. Both donors and MFG use positive knee flexion. The donors retain their own coupled tibiofemoral and patellofemoral kinematics. All other coordinates stay at the donor defaults; results are per muscle, along its tendon (positive tension).",
        "arm_convention": "Reported dL/dq = minus OpenSim computeMomentArm(); native derivatives include velocity constraints. Independent comparison uses a 1e-5 rad path-length difference with beta following the knee; at a range endpoint this is one-sided. Muscle torque = -tension*dL/dq.",
        "results": [],
    }
    for name, digest in HASHES.items():
        p = args.source_dir / f"{name}.osim"
        url = f"https://raw.githubusercontent.com/opensim-org/opensim-models/{REVISION}/Models/Rajagopal/{p.name}"
        if args.fetch and not p.exists():
            with urlopen(url, timeout=45) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Downloaded unexpected bytes for {p.name}")
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as file:
                file.write(data)
        verify_source(p, digest)
        probe = Probe(name, p)
        result["sources"][name] = {
            "url": url,
            "sha256": digest, "mass_kg": probe.model.getTotalMass(probe.base),
            "muscle_parameters": probe.muscle_parameters(),
        }
        for label, q in poses():
            result["results"].extend(probe.sample(label, q))
    result["checks"] = {}
    for muscle in MUSCLES:
        rows = [row for row in result["results"] if row["muscle"][:-2] == muscle]
        discrepancies = [(abs(value - row["finite_difference_dL_dq_m_rad"][joint]), row, joint)
            for row in rows for joint, value in row["dL_dq_m_rad"].items()]
        speed = max(abs(force["fiber_speed_m_s"]) for row in rows for force in row["static"].values())
        flagged = [{"source": row["source"], "sample": row["sample"], "muscle": row["muscle"],
                    "joint": joint, "native_m_rad": row["dL_dq_m_rad"][joint],
                    "finite_difference_m_rad": row["finite_difference_dL_dq_m_rad"][joint]}
                   for error, row, joint in discrepancies if error > .002]
        result["checks"][muscle] = {"max_native_vs_finite_difference_arm_m_rad": max(x[0] for x in discrepancies),
                                     "native_vs_finite_difference_flags_above_2_mm_rad": flagged,
                                     "max_equilibrated_fiber_speed_m_s": speed}
        if speed > 1e-5:
            raise ValueError(f"Unexpected equilibrium velocity for {muscle}: {speed}")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(osim.GetVersionAndDate(), len(result["results"]), "rows")


if __name__ == "__main__":
    main()
