#!/usr/bin/env python3
"""Check the tracked release payload without building CUDA or fetching a model."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def tracked_files():
    result = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [name for name in result.decode().split("\0") if name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-checksums", action="store_true", help="Regenerate SHA256SUMS from the Git index paths")
    parser.add_argument("--replay-source", action="store_true", help="Fetch and replay the patch, or verify existing source/")
    args = parser.parse_args()
    names = tracked_files()
    contents = []
    for name in sorted(names):
        if name == "SHA256SUMS":
            continue
        path = ROOT / name
        data = path.read_bytes()
        contents.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        if path.suffix == ".py":
            ast.parse(data, filename=name)
        elif path.suffix == ".sh":
            subprocess.run([os.environ.get("BASH", "bash"), "-n", str(path)], check=True)
        elif path.suffix == ".json":
            json.loads(data)
        elif path.suffix == ".md" and name != "third_party/Scream-P100.NOTICE.md":
            for target in re.findall(r"\]\(([^)\s]+)\)", data.decode()):
                dest = target.split("#", 1)[0]
                if not dest or "://" in dest or dest.startswith("mailto:"):
                    continue
                if not (path.parent / dest).exists():
                    raise ValueError(f"{name}: missing link target {dest}")
    generated = "".join(contents).encode()
    checksums = ROOT / "SHA256SUMS"
    if args.write_checksums:
        checksums.write_bytes(generated)
    elif generated != checksums.read_bytes():
        raise ValueError("SHA256SUMS differs from tracked files. Regenerate it before releasing.")
    print(f"Checked {len(names)} tracked release files")
    if args.replay_source:
        command = [sys.executable, str(ROOT / "scripts/fetch-source.py")]
        if (ROOT / "source").exists():
            command.append("--verify-only")
        subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
