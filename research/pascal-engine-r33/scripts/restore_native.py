"""Recreate the historical R33 source from a locally prepared P100-Reborn v1.1.0 tree."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent / "native"


def check(path, expected):
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Missing or changed input: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reborn", type=Path, help="v1.1.0 directory containing source/ and manifests/")
    parser.add_argument("destination", type=Path, help="new directory for the patched source tree")
    args = parser.parse_args()
    target = args.destination.resolve()
    reborn = args.reborn.resolve()
    if target.exists() or target.is_relative_to(reborn):
        parser.error("choose a new path outside the base directory")
    recipe = json.loads((ROOT / "sources.json").read_bytes())
    manifest = reborn / "manifests" / "source.json"
    check(manifest, recipe["base_source_manifest_sha256"])
    original = json.loads(manifest.read_bytes())["source_files_sha256"]
    patch = ROOT / "r28-to-r33-gap-map.patch"
    check(patch, recipe["patch_sha256"])
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        tree = Path(scratch) / "source"
        tree.mkdir()
        source = (reborn / "source").resolve()
        for name, expected in original.items():
            rel = PurePosixPath(name)
            path = (source / rel).resolve()
            if rel.is_absolute() or ".." in rel.parts or not path.is_relative_to(source):
                raise ValueError("unsafe path")
            check(path, expected)
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, tree / rel)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CEILING_DIRECTORIES"] = str(Path(scratch).resolve())
        subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true",
                        "apply", "--no-index", "--whitespace=nowarn", str(patch)],
                       cwd=tree, env=env, check=True)
        expected = {**original, **recipe["files"]}
        actual = {f.relative_to(tree).as_posix() for f in tree.rglob("*") if f.is_file()}
        if actual != set(expected):
            raise ValueError("unexpected source inventory")
        for name, digest in expected.items():
            check(tree / name, digest)
        tree.rename(target)
    print(f"Base {len(original)} | overlay {len(recipe['files'])} | restored {len(expected)} files")


if __name__ == "__main__":
    main()
