"""Compare compiled lower/upper structures with both independently loaded donors."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

ENTRY = Path(__file__).resolve().parents[1]
POS_TOL = 1e-11
FORCE_TOL = 1e-8


def body_set(m, root):
    ids = {m.body(root).id}
    for i in range(1, m.nbody):
        if m.body_parentid[i] in ids:
            ids.add(i)
    return [m.body(i).name for i in sorted(ids)]


def matrix(quat):
    out = np.empty(9)
    mj.mju_quat2Mat(out, quat)
    return out.reshape(3, 3)


def inertia(m, name):
    bid = m.body(name).id
    orientation = matrix(m.body_iquat[bid])
    return (orientation * m.body_inertia[bid]) @ orientation.T


class ErrorTable:
    def __init__(self):
        self.columns = {}

    def add(self, key, name, actual, reference, tolerance=POS_TOL):
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"{key}: invalid shape or non-finite values for {name}")
        error = float(np.max(np.abs(a - b), initial=0.0))
        row = self.columns.setdefault(
            key, {"objects": 0, "max_abs": 0.0, "object": name, "atol": tolerance}
        )
        row["objects"] += 1
        if error > row["max_abs"]:
            row.update(max_abs=error, object=name)


def compare_segment(h, donor, bodies, lower):
    t = ErrorTable()
    for name in bodies:
        a, b = h.body(name).id, donor.body(name).id
        for fld in ("mass", "ipos"):
            t.add("body_" + fld, name, getattr(h, "body_" + fld)[a], getattr(donor, "body_" + fld)[b])
        t.add("inertia_tensor_kg_m2", name, inertia(h, name), inertia(donor, name))
        # The standalone model's pelvis is the single free root in the MFG world frame.
        if name != "pelvis":
            t.add("body_pos_m", name, h.body_pos[a], donor.body_pos[b])
            t.add("body_rotation", name, matrix(h.body_quat[a]), matrix(donor.body_quat[b]))
            assert h.body(h.body_parentid[a]).name == donor.body(donor.body_parentid[b]).name
    occupied = {donor.body(name).id for name in bodies}
    for i in range(donor.njnt):
        if donor.jnt_bodyid[i] not in occupied:
            continue
        j, k = donor.joint(i), h.joint(donor.joint(i).name)
        for f in (
            "type",
            "axis",
            "pos",
            "limited",
            "range",
            "stiffness",
            "qpos0",
            "qpos_spring",
            "solref",
            "solimp",
        ):
            t.add("joint_" + f, j.name, getattr(k, f), getattr(j, f))
        for f in ("jnt_actfrclimited", "jnt_actfrcrange"):
            t.add(f, j.name, getattr(h, f)[k.id], getattr(donor, f)[j.id])
        for f in ("dof_armature", "dof_damping", "dof_frictionloss"):
            t.add(f, j.name, getattr(h, f)[k.dofadr], getattr(donor, f)[j.dofadr])
    for i in range(donor.ngeom):
        if donor.geom_bodyid[i] not in occupied:
            continue
        j, k = donor.geom(i), h.geom(donor.geom(i).name)
        for field in (
            "type",
            "size",
            "pos",
            "friction",
            "margin",
            "conaffinity",
            "contype",
            "condim",
            "solref",
            "solimp",
        ):
            t.add("geom_" + field, j.name, getattr(k, field), getattr(j, field))
        t.add("geom_rotation", j.name, matrix(k.quat), matrix(j.quat))
    for i in range(donor.nsite):
        if donor.site_bodyid[i] in occupied:
            j, k = donor.site(i), h.site(donor.site(i).name)
            t.add("site_pos", j.name, k.pos, j.pos)
            t.add("site_rotation", j.name, matrix(k.quat), matrix(j.quat))
    for i in range(donor.nsensor):
        if donor.sensor_objtype[i] != mj.mjtObj.mjOBJ_SITE:
            continue
        site = donor.site(int(donor.sensor_objid[i]))
        if site.bodyid[0] not in occupied:
            continue
        sensor = donor.sensor(i).name
        hybrid_id = h.sensor(sensor).id
        assert h.site(h.sensor_objid[hybrid_id]).name == site.name
        for field in ("type", "dim", "cutoff", "noise"):
            attr = "sensor_" + field
            t.add(attr, sensor, getattr(h, attr)[hybrid_id], getattr(donor, attr)[i])
    if lower:
        assert h.ntendon == donor.ntendon == donor.nu == 80
        for i in range(donor.nu):
            a, b = h.actuator(i), donor.actuator(i)
            assert a.name == b.name and h.tendon(a.trnid[0]).name == donor.tendon(b.trnid[0]).name
            for field in (
                "dyntype",
                "gaintype",
                "biastype",
                "dynprm",
                "gainprm",
                "biasprm",
                "lengthrange",
                "trntype",
                "ctrllimited",
                "ctrlrange",
                "forcelimited",
                "forcerange",
                "gear",
            ):
                t.add("muscle_" + field, a.name, getattr(a, field), getattr(b, field))
            assert b.gainprm[2] > 0  # Fixed F0. Actuator_acc0 can change with upper mass.
            ht, dt = h.tendon(i), donor.tendon(i)
            assert ht.name == dt.name
            t.add(
                "tendon_lengthspring", dt.name, h.tendon_lengthspring[i], donor.tendon_lengthspring[i]
            )
            ha, da = int(h.tendon_adr[i]), int(donor.tendon_adr[i])
            assert h.tendon_num[i] == donor.tendon_num[i]
            for offset in range(donor.tendon_num[i]):
                hi, di = ha + offset, da + offset
                assert h.wrap_type[hi] == donor.wrap_type[di]
                wrap_type = h.wrap_type[hi]
                obj = "site" if wrap_type == mj.mjtWrap.mjWRAP_SITE else "geom"
                assert (
                    getattr(h, obj)(h.wrap_objid[hi]).name
                    == getattr(donor, obj)(donor.wrap_objid[di]).name
                )
                if obj == "geom":
                    hs, ds = int(h.wrap_prm[hi]), int(donor.wrap_prm[di])
                    assert (None if hs < 0 else h.site(hs).name) == (
                        None if ds < 0 else donor.site(ds).name
                    )
        assert h.neq == donor.neq == 14
        for i in range(donor.neq):
            a, b = h.equality(donor.equality(i).name), donor.equality(i)
            for fld in ("type", "active0", "solimp", "solref", "data"):
                t.add("equality_" + fld, b.name, getattr(a, fld), getattr(b, fld))
            for fld in ("obj1id", "obj2id"):
                assert h.joint(getattr(a, fld)[0]).name == donor.joint(getattr(b, fld)[0]).name
        assert h.npair == donor.npair == 26

        def pair_parameters(m):
            pairs = {}
            for i in range(m.npair):
                key = tuple(sorted(m.geom(g).name for g in (m.pair_geom1[i], m.pair_geom2[i])))
                fields = ("dim", "margin", "gap", "friction", "solref", "solreffriction", "solimp")
                pairs[key] = np.concatenate([np.atleast_1d(getattr(m, "pair_" + k)[i]) for k in fields])
            return pairs

        hybrid_pairs, leg_pairs = pair_parameters(h), pair_parameters(donor)
        assert hybrid_pairs.keys() == leg_pairs.keys()
        for key, val in leg_pairs.items():
            t.add("collision_pair", "/".join(key), hybrid_pairs[key], val)
    return t


def muscle_response(h, donor):
    """Same independent state, including knee couplers; global rotation/translation arbitrary."""
    result = ErrorTable()
    rng = np.random.default_rng(2354)
    joints = {h.joint(i).name for i in range(h.njnt)} & {donor.joint(i).name for i in range(donor.njnt)}
    joints.remove("root")
    dependent = {donor.joint(i).name for i in donor.eq_obj1id}
    primary = sorted(joints - dependent)
    for sample in range(24):
        q = {n: rng.uniform(*donor.joint(n).range) for n in primary}
        v = {n: rng.uniform(-0.5, 0.5) for n in primary}
        activation = rng.uniform(0.05, 0.85, 80)
        readings = []
        for m in (h, donor):
            d = mj.MjData(m)
            for n in primary:
                j = m.joint(n)
                d.qpos[j.qposadr[0]] = q[n]
                d.qvel[j.dofadr[0]] = v[n]
            for i in range(m.neq):
                j1, j2 = m.joint(m.eq_obj1id[i]), m.joint(m.eq_obj2id[i])
                adr1, adr2 = j1.qposadr[0], j2.qposadr[0]
                k = d.qpos[adr2] - m.qpos0[adr2]
                c = m.eq_data[i, :5]
                d.qpos[adr1] = m.qpos0[adr1] + np.polynomial.polynomial.polyval(k, c)
                d.qvel[j1.dofadr[0]] = (
                    np.polynomial.polynomial.polyval(k, np.polynomial.polynomial.polyder(c))
                    * d.qvel[j2.dofadr[0]]
                )
            d.ctrl[:80] = activation
            mj.mj_forward(m, d)
            passive = d.actuator_force[:80].copy()
            d.act[:80] = activation
            mj.mj_forward(m, d)
            arms = np.empty((m.nu, m.nv))
            mj.mju_sparse2dense(
                arms, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
            )
            # Compare each raw component: equality projection then yields the same effective arms.
            readings.append(
                (
                    d.ten_length.copy(),
                    d.actuator_velocity[:80].copy(),
                    arms[:80, [m.joint(n).dofadr[0] for n in sorted(joints)]],
                    passive,
                    d.actuator_force[:80].copy(),
                )
            )
        for fld, a, b, atol in zip(
            ("length_m", "velocity_m_s", "moment_row", "passive_N", "active_plus_passive_N"),
            *readings,
            (POS_TOL, POS_TOL, POS_TOL, FORCE_TOL, FORCE_TOL),
        ):
            result.add(fld, f"sample_{sample}", a, b, atol)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ENTRY / "mjcf/myoleg_actuators.xml")
    parser.add_argument(
        "--mfg-model", type=Path, default=ENTRY.parent / "mfg-v11.01/build/mfg-v11.01.xml"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Use the installed official myo-sim==0.2.5 or its v0.2.5 checkout on PYTHONPATH.
    import myo_sim

    manifest = json.loads((ENTRY / "model.json").read_text())
    official_source = Path(myo_sim.__file__).parent / "models"
    for rel, expected in manifest["sources"]["myosim"]["comparison_api_files_sha256"].items():
        assert sha256((official_source.parent / rel).read_bytes()).hexdigest() == expected, rel
    for rel, expected in manifest["sources"]["myosim"]["files"].items():
        assert sha256((official_source / rel).read_bytes()).hexdigest() == expected, rel
    for path, expected in [
        (args.model, manifest["published_sha256"]["myoleg_actuators.xml"]),
        (args.mfg_model, manifest["sources"]["mfg_release"]["xml_sha256"]),
    ]:
        assert sha256(path.read_bytes()).hexdigest() == expected
    leg = myo_sim.load_model("myolegs")
    mfg = mj.MjModel.from_xml_path(str(args.mfg_model))
    h = mj.MjModel.from_xml_path(str(args.model))
    lo = body_set(leg, "pelvis")
    up = body_set(mfg, "lumbar")
    assert len(lo) == 13 and len(up) == 14 and not set(lo) & set(up)
    assert set(lo + up) == {h.body(i).name for i in range(1, h.nbody)}
    cols = {
        "lower_structure": compare_segment(h, leg, lo, True).columns,
        "upper_structure": compare_segment(h, mfg, up, False).columns,
        "lower_response_24_poses": muscle_response(h, leg).columns,
    }
    leg_mass = sum(float(leg.body(n).mass[0]) for n in lo)
    upper_mass = sum(float(mfg.body(n).mass[0]) for n in up)
    hybrid_mass = float(mj.mj_getTotalmass(h))
    assert abs(hybrid_mass - leg_mass - upper_mass) < 1e-12
    data = mj.MjData(h)
    mj.mj_forward(h, data)
    passed = all(row["max_abs"] <= row["atol"] for t in cols.values() for row in t.values())
    result = {
        "passed": passed,
        "mujoco": mj.__version__,
        "source_commits": {k: v["revision"] for k, v in manifest["sources"].items()},
        "xml_sha256": sha256(args.model.read_bytes()).hexdigest(),
        "official_lower_bodies": lo,
        "mfg_upper_bodies": up,
        "mass_kg": {
            "official_complete": float(mj.mj_getTotalmass(leg)),
            "official_lower": leg_mass,
            "replaced_scaffold": float(mj.mj_getTotalmass(leg)) - leg_mass,
            "mfg_upper": upper_mass,
            "hybrid": hybrid_mass,
        },
        "unprojected_qpos0_com_world_m": data.subtree_com[0].tolist(),
        "solver": {
            "dt_s": h.opt.timestep,
            "integrator": int(h.opt.integrator),
            "cone": int(h.opt.cone),
            "impratio": h.opt.impratio,
        },
        "tests": cols,
    }
    print(
        json.dumps(
            {
                "passed": passed,
                "mass_kg": result["mass_kg"],
                "failures": [
                    (g, k, r) for g, t in cols.items() for k, r in t.items() if r["max_abs"] > r["atol"]
                ],
            }
        )
    )
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
