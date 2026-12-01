"""Rebuild the mfg-v11.01 human model and its anatomical meshes.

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
HUMAN = METADATA["variants"]["human"]
MESHES = METADATA["anatomical_meshes"]
PUBLISHED = MODEL_DIR / HUMAN["mjcf"]
OUTPUT_HASHES = {PUBLISHED.name: HUMAN["prepared_sha256"], MESHES["file"]: MESHES["sha256"]}
CHANGES = MODEL_DIR / "validation" / "changes.json"


def verify(name, data, expected):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: SHA-256 mismatch (expected {expected}, found {actual})")


def model_edits(root):
    """Apply the reviewed differences to the pinned upstream MJCF."""
    for edit in json.loads(CHANGES.read_text(encoding="utf-8"))["edits"]:
        name = edit["name"]
        path = edit["path"]
        # A tendon wrap geom and a body's inertial element are named by their parent.
        if path == ".":
            selector = "."
        elif path == "include":
            selector = f"include[@file='{name}']"
        elif path in ("tendon/spatial/geom", ".//worldbody//body/inertial"):
            parent, child = path.rsplit("/", 1)
            selector = f"{parent}[@name='{name}']/{child}"
        else:
            selector = f"{path}[@name='{name}']"
        nodes = root.findall(selector)
        if len(nodes) != 1 or nodes[0].get(edit["attribute"]) != edit["before"]:
            raise ValueError(f"Upstream attribute differs from change record: {name} {edit['attribute']}")
        yield nodes[0], edit["attribute"], edit["after"]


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
    for start_byte, end_byte, value in sorted(replacements, reverse=True):
        source = source[:start_byte] + value + source[end_byte:]
    declaration, separator, rest = source.partition(b"\n")
    notice = b"<!-- mfg-v11.01. Modified from jsy0323/exo_terrain (MIT). See README.md, validation/changes.json and NOTICE.md for changes and attribution. -->"
    return declaration + separator + notice + separator + rest


def anatomical_meshes(source):
    """Remove the unreferenced device mesh while preserving each anatomical mesh byte."""
    line = next(line for line in source.splitlines(keepends=True) if b'file="shanksleeve_assem.stl"' in line)
    omitted = ET.fromstring(line)
    if omitted.tag != "mesh" or omitted.get("name") != "shanksleeve" or source.count(line) != 1:
        raise ValueError("Unexpected device mesh declaration in the locked upstream file")
    return source.replace(line, b"", 1)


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
        if name == HUMAN["input"]:
            files[PUBLISHED.name] = render(data)
        elif name == MESHES["input"]:
            files[MESHES["file"]] = anatomical_meshes(data)
        else:
            raise ValueError(f"Unexpected upstream input: {name}")
    for name, sha in OUTPUT_HASHES.items():
        verify(name, files[name], sha)
    return files


def check_files(folder, hashes):
    for name, sha in hashes.items():
        verify(folder / name, (folder / name).read_bytes(), sha)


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
    mode.add_argument("--fetch", action="store_true", help=f"download the two pinned input XMLs from {UPSTREAM}")
    mode.add_argument("--check", action="store_true", help="verify the already prepared output offline")
    parser.add_argument("--output", type=Path, default=MODEL_DIR / "build", help="output directory (default: model's build/)")
    args = parser.parse_args()
    try:
        verify(PUBLISHED, PUBLISHED.read_bytes(), HUMAN["prepared_sha256"])
        if not args.check:
            install(args.output, prepare_files(args.source))
        check_files(args.output, OUTPUT_HASHES)
    except (OSError, URLError, ValueError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(f"Verified mfg-v11.01 and its anatomical mesh include in {args.output.resolve()}")


if __name__ == "__main__":
    main()
