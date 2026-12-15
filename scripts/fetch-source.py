#!/usr/bin/env python3
"""Fetch and verify the pinned source, then apply the frozen release patches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    ROOT = Path("\\\\?\\" + str(ROOT))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(tree, manifest):
    expected = manifest["source_files_sha256"]
    actual = {}
    for path in tree.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path.relative_to(tree)}")
        if path.is_file():
            actual[path.relative_to(tree).as_posix()] = digest(path)
    if actual != expected:
        names = sorted(name for name in actual.keys() | expected.keys()
                       if actual.get(name) != expected.get(name))
        raise ValueError(f"Source mismatch ({len(names)} paths): {', '.join(names[:8])}")
    print(f"Verified {len(actual):,} release source files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="Use a locally saved official source archive")
    mode.add_argument("--verify-only", action="store_true", help="Verify existing source/")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifests/source.json").read_text(encoding="utf-8"))
    target = ROOT / "source"
    if args.verify_only:
        verify(target, manifest)
        return
    if target.exists() or target.is_symlink():
        parser.error("source/ already exists. Use --verify-only or choose a fresh checkout.")

    with tempfile.TemporaryDirectory(prefix=".fetch-", dir=ROOT) as folder:
        scratch = Path(folder)
        archive = args.archive
        if archive is None:
            archive = scratch / "upstream.tar.gz"
            with urllib.request.urlopen(manifest["upstream_archive"], timeout=120) as response:
                with archive.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
        if digest(archive) != manifest["upstream_archive_sha256"]:
            raise ValueError("Upstream archive SHA-256 mismatch")
        prefix = "llama.cpp-" + manifest["upstream_commit"]
        tree = scratch / "source"
        tree.mkdir()
        with tarfile.open(archive, "r:gz") as contents:
            for member in contents:
                root, _, name = member.name.partition("/")
                if root != prefix or not (member.isfile() or member.isdir()):
                    raise ValueError("Unexpected upstream archive member")
                if name:
                    contents.extract(member.replace(name=name), tree, filter="data")

        # Keep git apply from discovering a parent checkout and skipping
        # patch paths outside the scratch directory's repository prefix.
        ceiling = str(scratch.resolve()).removeprefix("\\\\?\\")
        apply_env = dict(os.environ, GIT_CEILING_DIRECTORIES=ceiling)
        for item in manifest["patches"]:
            patch = ROOT / item["path"]
            if digest(patch) != item["sha256"]:
                raise ValueError(f"Patch SHA-256 mismatch: {item['path']}")
            with patch.open("rb") as stream:
                subprocess.run(["git", "-c", "core.longpaths=true", "-c", "core.autocrlf=false", "apply", "--no-index",
                                "--whitespace=nowarn", "-"], cwd=tree, env=apply_env, stdin=stream, check=True)
        verify(tree, manifest)
        tree.rename(target)


if __name__ == "__main__":
    main()
