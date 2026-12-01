"""Reproduce the two validated MFG scenes and assemble their MuJoCo assets.

Inputs are read from a local exo_terrain checkout or, with --fetch, from a
specific upstream revision. Only Python's standard library is required.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from xml.parsers import expat


MODEL_DIR = Path(__file__).resolve().parent
METADATA = json.loads((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
SOURCE = METADATA["sources"]["mfg"]
UPSTREAM = SOURCE["repository"].removeprefix("https://github.com/")
REVISION = SOURCE["commit"]
SCENE_DIR = Path(SOURCE["directory"])
BASE_URL = f"https://raw.githubusercontent.com/{UPSTREAM}/{REVISION}/{SCENE_DIR.as_posix()}"
VARIANTS = tuple(METADATA["variants"].values())
INPUT_TO_OUTPUT = {v["input"]: Path(v["mjcf"]).name for v in VARIANTS}
MODEL_HASHES = {Path(v["mjcf"]).name: v["prepared_sha256"] for v in VARIANTS}
ASSET_HASHES = {name: sha for name, sha in METADATA["inputs"].items() if name not in INPUT_TO_OUTPUT}


def verify(name, data, expected):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: SHA-256 mismatch (expected {expected}, found {actual})")


def model_edits(root):
    """The 93 reviewed human attributes, shared by both source scenes."""
    muscles = root.findall("actuator/general[@class='ZXYmuscle']")
    by_name = {muscle.get("name"): muscle for muscle in muscles}
    for name, right in by_name.items():
        if name.endswith("_r"):
            left = by_name[name[:-2] + "_l"]
            for field in ("gainprm", "biasprm"):
                yield left, field, right.attrib[field]

    # Reflected left-side positions from the checked right-side MFG anatomy.
    sites = {
        "GasLat_at_shank_l_site_gaslat_l_side": "-0.05 -0.02 -0.02",
        "GasMed_at_shank_l_site_gasmed_l_side": "-0.05 -0.02 0.02",
        "GR_at_condyles_l_site_grac_l_side": "-0.04 -0.03 0.03",
        "recfem_l-P4": "0.005 0.00247 -3e-05",
    }
    for name, position in sites.items():
        yield root.find(f".//worldbody//site[@name='{name}']"), "pos", position

    # Reflected principal-inertia frame of the right scapula.
    left_inertia = root.find(".//worldbody//body[@name='scapula_l']/inertial")
    yield left_inertia, "quat", "0.431057990822345 -0.798904982990514 -0.111182997632803 0.404447991388898"

    # Retain the radius and place a sphere on the original cylinder axis, at
    # the reviewed tangent ring. P2 and P3 follow the shortest exterior arc.
    for side, lateral in (("r", "0.078613152140058"), ("l", "-0.078613152140058")):
        wrap = root.find(f".//worldbody//geom[@name='Gmax1_at_pelvis_{side}_wrap']")
        yield wrap, "type", "sphere"
        yield wrap, "size", "0.04"
        yield wrap, "pos", f"-0.0666912988911956 -0.0869502052656278 {lateral}"
        yield root.find(f"tendon/spatial[@name='glmax1_{side}_tendon']/geom"), "sidesite", None


def render(source):
    """Find edits through the XML tree, then preserve all other source bytes."""
    root = ET.fromstring(source)
    elements = iter(root.iter())
    offsets = {}
    parser = expat.ParserCreate()

    def start(tag, attributes):
        node = next(elements)
        if node.tag != tag or node.attrib != attributes:
            raise ValueError("Could not synchronize parsed elements with source bytes")
        offsets[node] = parser.CurrentByteIndex

    parser.StartElementHandler = start
    parser.Parse(source, True)
    replacements = []
    for node, attr, new_value in model_edits(root):
        offset = offsets[node]
        end = source.index(b">", offset)
        if attr not in node.attrib:
            insert = end - 1 if source[end - 1:end] == b"/" else end
            replacements.append((insert, insert, f' {attr}="{new_value}"'.encode()))
            continue
        pattern = rb"""(\s+)""" + attr.encode() + rb"""\s*=\s*(["'])(.*?)\2"""
        match = re.search(pattern, source[offset:end], flags=re.DOTALL)
        if match is None:
            raise ValueError(f"Cannot locate XML attribute {attr} on {node.attrib}")
        if new_value is None:
            replacements.append((offset + match.start(), offset + match.end(), b""))
        else:
            replacements.append((offset + match.start(3), offset + match.end(3), new_value.encode()))
    if len(replacements) != 93:
        raise ValueError(f"Expected 93 human attribute changes, found {len(replacements)}")
    for start_byte, end_byte, value in sorted(replacements, reverse=True):
        source = source[:start_byte] + value + source[end_byte:]
    return source


def prepare_files(local):
    """Obtain and verify every required input before writing output."""
    files = {}
    if local and (local / SCENE_DIR).is_dir():
        local = local / SCENE_DIR
    for name, sha in METADATA["inputs"].items():
        if local is None:
            with urlopen(f"{BASE_URL}/{name}", timeout=40) as response:
                data = response.read()
        else:
            data = (local / name).read_bytes()
        verify(name, data, sha)
        if name in INPUT_TO_OUTPUT:
            name = INPUT_TO_OUTPUT[name]
            data = render(data)
            verify(name, data, MODEL_HASHES[name])
        files[name] = data
    return files


def check_files(folder, hashes):
    for name, sha in hashes.items():
        verify(folder / name, (folder / name).read_bytes(), sha)


def check_published():
    """The public XML adds one provenance comment immediately after the declaration."""
    for variant in VARIANTS:
        path = MODEL_DIR / variant["mjcf"]
        declaration, notice, remainder = path.read_bytes().split(b"\n", 2)
        if not re.fullmatch(rb"<!-- MFG symmetric research variant\. (?:(?!--).)* -->\r?", notice):
            raise ValueError(f"{path}: missing or invalid change notice after the XML declaration")
        verify(path, declaration + b"\n" + remainder, variant["prepared_sha256"])


def install(output, files):
    """Install verified files without overwriting any different existing file."""
    for name, data in files.items():
        path = output / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Existing file differs: {path}. Select another --output directory.")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        for name, data in files.items():
            path = output / name
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = Path(temporary) / path.name
            staged.write_bytes(data)
            try:
                os.link(staged, path)
            except FileExistsError:
                # Another process may have finished the same preparation.
                if path.read_bytes() != data:
                    raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="local exo_terrain checkout or its MFG model directory")
    mode.add_argument("--fetch", action="store_true", help=f"download five pinned files from {UPSTREAM}")
    mode.add_argument("--check", action="store_true", help="verify the already prepared output offline")
    parser.add_argument("--output", type=Path, default=MODEL_DIR / "build", help="output directory (default: model's build/)")
    args = parser.parse_args()
    try:
        if (MODEL_DIR / "mjcf").is_dir():
            check_published()
        if not args.check:
            install(args.output, prepare_files(args.source))
        check_files(args.output, {**MODEL_HASHES, **ASSET_HASHES})
    except (OSError, URLError, ValueError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(f"Verified 2 symmetric MJCF models and 3 upstream assets in {args.output.resolve()}")


if __name__ == "__main__":
    main()
