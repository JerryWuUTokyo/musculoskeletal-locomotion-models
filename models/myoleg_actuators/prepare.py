"""Build the 80-muscle MyoLeg / torque-controlled MFG upper body from pinned sources."""

import argparse
import json
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ENTRY = Path(__file__).resolve().parent
MODEL = "myoleg_actuators"
MFG = ENTRY.parent / "mfg-v11.01/mjcf/mfg-v11.01.xml"
MANIFEST = json.loads((ENTRY / "model.json").read_text())
LEG_DIR = "leg/assets/"
UPPER_MESH = "Raj_fullbody_mesh_V11.xml"


def digest(data):
    return sha256(data).hexdigest()


def verify(name, data, expected):
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def source_files(name, base):
    source = MANIFEST["sources"][name]
    if base is not None and (base / source["directory"]).is_dir():
        base = base / source["directory"]
    url = f"https://raw.githubusercontent.com/{source['github']}/{source['revision']}/{source['directory']}"
    result = {}
    for rel, expected in source["files"].items():
        if base is None:
            with urlopen(f"{url}/{rel}", timeout=45) as response:
                data = response.read()
        else:
            data = (base / rel).read_bytes()
        result[rel] = verify(rel, data, expected)
    return result


def serialize(root, notice):
    ET.indent(root, space="  ")
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<!-- {notice} -->\n'.encode()
        + ET.tostring(root, encoding="utf-8")
        + b"\n"
    )


def apply_upper_inertia_floor(upper, floor):
    """Apply the MFG compiler floor locally. All fullinertia matrices here are diagonal."""
    for inertia in upper.iter("inertial"):
        key = "fullinertia" if "fullinertia" in inertia.attrib else "diaginertia"
        values = inertia.get(key).split()
        if key == "fullinertia" and any(float(v) for v in values[3:]):
            raise ValueError("An upper-body inertia needs eigenbasis conversion")
        for i in range(3):
            if float(values[i]) < floor:
                values[i] = str(floor)
        inertia.set(key, " ".join(values))


def generate(leg, mfg_mesh):
    mfg_bytes = verify(MFG.name, MFG.read_bytes(), MANIFEST["sources"]["mfg_release"]["xml_sha256"])
    mfg = ET.fromstring(mfg_bytes)
    leg_assets = ET.fromstring(leg[LEG_DIR + "myolegs_assets.xml"])
    pelvis = ET.fromstring(leg[LEG_DIR + "myolegs_chain.xml"]).find("body")
    mfg_pelvis = mfg.find("worldbody/body[@name='pelvis']")
    for side in ("r", "l"):
        name = f"body[@name='femur_{side}']"
        assert pelvis.find(name).get("pos") == mfg_pelvis.find(name).get("pos")
    # Both pelvis-local frames share the hip centers, vertical direction and local sagittal plane.
    # Only the external free-root placement changes relative to the packaged MyoLeg scene.
    del pelvis.attrib["euler"]
    pelvis.set("pos", mfg_pelvis.get("pos"))
    pelvis.set("quat", mfg_pelvis.get("quat"))
    pelvis.insert(0, ET.Element("freejoint", name="root"))
    upper = mfg_pelvis.find("body[@name='lumbar']")
    upper.set("childclass", mfg_pelvis.get("childclass"))
    apply_upper_inertia_floor(upper, float(mfg.find("compiler").get("boundinertia")))
    pelvis.append(upper)

    root = ET.Element("mujoco", model=MODEL)
    ET.SubElement(root, "compiler", angle="radian", balanceinertia="true")
    root.append(mfg.find("option"))
    ET.SubElement(root, "size", nuser_jnt="1")
    defaults = leg_assets.find("default")
    for cls in ("ZXY", "sensorSite"):
        defaults.append(mfg.find(f"default/default[@class='{cls}']"))
    root.append(defaults)
    root.append(leg_assets.find("asset"))
    ET.SubElement(root, "include", file="upper_meshes.xml")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 0.125",
        rgba="0.62 0.66 0.68 1",
        condim="3",
        contype="1",
        conaffinity="1",
    )
    ET.SubElement(world, "light", pos="0 -1 3", dir="0 0 -1", directional="true")
    world.append(pelvis)
    root.append(ET.fromstring(leg["contacts/myolegs_contacts.xml"]).find("contact"))
    root.append(leg_assets.find("equality"))
    root.append(ET.fromstring(leg[LEG_DIR + "myolegs_tendon.xml"]).find("tendon"))
    actuators = ET.fromstring(leg[LEG_DIR + "myolegs_muscle.xml"]).find("actuator")
    controls = mfg.findall("actuator/position[@class='up_position']")
    assert len(actuators) == 80 and len(controls) == 26
    for control in controls:
        joint_name = control.get("joint")
        limit = upper.find(f".//joint[@name='{joint_name}']").get("actuatorfrcrange")
        if not limit:
            raise ValueError(f"{joint_name} has no donor torque limit")
        ET.SubElement(
            actuators,
            "motor",
            name=control.get("name"),
            joint=joint_name,
            gear="1",
            ctrllimited="true",
            ctrlrange=limit,
            forcelimited="true",
            forcerange=limit,
        )
    root.append(actuators)
    sensors = ET.fromstring(leg["sensors/myolegs_sensors.xml"]).find("sensor")
    # MFG IMUs on the grafted bodies keep their positions and names.
    upper_sites = {site.get("name") for site in upper.iter("site")}
    sensors.extend(sensor for sensor in mfg.find("sensor") if sensor.get("site") in upper_sites)
    root.append(sensors)

    used = {geom.get("mesh") for geom in upper.iter("geom") if geom.get("mesh")}
    upper_meshes = ET.Element("mujocoinclude")
    upper_asset = ET.SubElement(upper_meshes, "asset")
    upper_asset.extend(
        mesh for mesh in ET.fromstring(mfg_mesh).iter("mesh") if mesh.get("name") in used
    )
    assert {mesh.get("name") for mesh in upper_asset} == used
    notice = (
        "Modified from MyoHub/myo_sim v0.2.5 (Apache-2.0) and MFG mfg-v11.01 "
        "(jsy0323/exo_terrain, MIT). See NOTICE.md and LICENSES/ at repository root."
    )
    files = {
        MODEL + ".xml": serialize(root, notice),
        "upper_meshes.xml": serialize(
            upper_meshes, "Upper anatomical mesh subset from jsy0323/exo_terrain (MIT)."
        ),
    }
    files.update({name: data for name, data in leg.items() if name.startswith("meshes/")})
    return files


def check_files(directory):
    for name, expected in MANIFEST["published_sha256"].items():
        verify(name, (directory / name).read_bytes(), expected)


def install(directory, files):
    for name, data in files.items():
        target = directory / name
        if target.exists() and target.read_bytes() != data:
            raise FileExistsError(
                f"Existing file differs: {target}. Choose a fresh --output directory."
            )
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        for name, data in files.items():
            target = directory / name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = Path(temp) / target.name
            staged.write_bytes(data)
            try:
                target.hardlink_to(staged)
            except FileExistsError:
                if target.read_bytes() != data:
                    raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="Verify the checked-in model bundle (or --output)"
    )
    mode.add_argument("--fetch", action="store_true", help="Build from verified public upstream inputs")
    mode.add_argument(
        "--myosim-source", type=Path, help="Official myo-sim checkout or its myo_sim/models directory"
    )
    parser.add_argument(
        "--mfg-source", type=Path, help="exo_terrain checkout or its MFG model directory"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.check:
            target = args.output or ENTRY / "mjcf"
            check_files(target)
        else:
            if args.myosim_source is not None and args.mfg_source is None:
                parser.error("--myosim-source needs --mfg-source for an offline rebuild")
            target = args.output or ENTRY / "build"
            leg = source_files("myosim", args.myosim_source)
            upper = source_files("mfg_mesh", args.mfg_source)
            files = generate(leg, upper[UPPER_MESH])
            if {name: digest(data) for name, data in files.items()} != MANIFEST["published_sha256"]:
                raise ValueError("Rebuilt bundle differs from published hashes")
            install(target, files)
            check_files(target)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Model preparation failed: {exc}\n")
    print(f"Verified {MODEL} in {target.resolve()}")


if __name__ == "__main__":
    main()
