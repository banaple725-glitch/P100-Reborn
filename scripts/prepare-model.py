#!/usr/bin/env python3
"""Prepare a verified, unquantized Qwen4 FP16 GGUF."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "manifests/model.json").read_text(encoding="utf-8"))
ARCHIVE = MANIFEST["archive"]
FROZEN = MANIFEST["historical_fp16"]
CHECKPOINT = MANIFEST["checkpoint"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_space(directory, needed):
    if shutil.disk_usage(directory).free < needed:
        raise ValueError(f"{directory} needs {needed:,} free bytes for this step")


def inspect(path):
    from convert_fp16 import HeaderReader, describe

    reader = HeaderReader(path)
    architecture = reader.get_field("general.architecture")
    if architecture is None or architecture.contents() != MANIFEST["architecture"]:
        raise ValueError(f"Expected {MANIFEST['architecture']} text GGUF: {path}")
    tensors, end = describe(reader)
    padded_end = (end + reader.alignment - 1) // reader.alignment * reader.alignment
    if not tensors or not end <= path.stat().st_size <= padded_end:
        raise ValueError(f"GGUF body length does not agree with its tensor table: {path}")
    return dict(Counter(tensor.dtype.name for tensor in tensors))


def download_archive(directory):
    source = directory / ARCHIVE["filename"]
    if source.exists():
        if source.stat().st_size != ARCHIVE["bytes"] or digest(source) != ARCHIVE["sha256"]:
            raise ValueError(f"Pinned BF16 checksum or size mismatch: {source}")
        return source
    partial = source.with_suffix(".gguf.part")
    present = partial.stat().st_size if partial.exists() else 0
    if present > ARCHIVE["bytes"]:
        raise ValueError(f"Partial file exceeds the pinned size: {partial}")
    if present < ARCHIVE["bytes"]:
        verify_space(directory, ARCHIVE["bytes"] - present)
        if not shutil.which("curl"):
            raise ValueError("Install curl or provide a local GGUF with --input")
        url = (f"https://huggingface.co/{ARCHIVE['repository']}/resolve/"
               f"{ARCHIVE['revision']}/{ARCHIVE['filename']}")
        subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--continue-at", "-",
                        "--output", str(partial), url], check=True, stdout=sys.stderr)
    if partial.stat().st_size != ARCHIVE["bytes"] or digest(partial) != ARCHIVE["sha256"]:
        raise ValueError(f"Pinned BF16 checksum or size mismatch. Inspect {partial} before retrying.")
    partial.rename(source)
    return source


def checkpoint_identity(path):
    files = sorted(path.glob("*.safetensors"))
    config = path / "config.json"
    if not config.is_file() or not files:
        raise ValueError(f"Checkpoint is missing config.json or safetensors: {path}")
    digest_parts = [(item.name, item.stat().st_size, item.stat().st_mtime_ns)
                    for item in sorted(path.iterdir()) if item.is_file()]
    return hashlib.sha256(json.dumps([str(path.resolve()), digest_parts]).encode()).hexdigest()


def checkpoint_to_bf16(args, directory):
    source = directory / "Qwen4-35B-A3B-checkpoint-BF16.gguf"
    if source.exists():
        return source
    converter = ROOT / "source/convert_hf_to_gguf.py"
    if not converter.is_file():
        raise ValueError("Fetch the pinned engine source before converting a checkpoint")
    checkpoint = args.checkpoint
    if args.download_checkpoint:
        checkpoint = directory / "qwen4-checkpoint"
        present = sum(file.stat().st_size for file in checkpoint.rglob("*") if file.is_file())
        verify_space(directory, max(3 * ARCHIVE["bytes"], CHECKPOINT["conversion_free_bytes"] - present))
        if not shutil.which("hf"):
            raise ValueError("Install huggingface_hub from the model guide to get the hf CLI")
        subprocess.run(["hf", "download", CHECKPOINT["repository"], "--revision", CHECKPOINT["revision"],
                        "--local-dir", str(checkpoint), "--include", "*.safetensors", "*.json",
                        "*.model", "*.tiktoken", "*.jinja", "*.txt"], check=True, stdout=sys.stderr)
    else:
        verify_space(directory, 3 * ARCHIVE["bytes"])
    if not (checkpoint / "config.json").is_file() or not list(checkpoint.glob("*.safetensors")):
        raise ValueError(f"Checkpoint is missing config.json or safetensors: {checkpoint}")
    staging = source.with_suffix(".part.gguf")
    subprocess.run([sys.executable, str(converter), str(checkpoint), "--outtype", "bf16",
                    "--outfile", str(staging)], check=True, stdout=sys.stderr)
    if not inspect(staging).get("BF16"):
        raise ValueError(f"Checkpoint conversion did not produce a BF16 GGUF: {staging}")
    staging.rename(source)
    return source


def output_summary(path, types, checksum):
    if not types.get("F16") or set(types) - {"F16", "F32"}:
        raise ValueError(f"Expected an unquantized F16/F32 GGUF: {path}")
    return {"model": str(path), "tensor_types": types, "sha256": checksum,
            "matches_historical_fp16": checksum == FROZEN["sha256"]}


def prepare(args):
    from convert_fp16 import convert

    directory = args.model_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if args.input is not None:
        if not args.input.is_file():
            raise ValueError(f"Model file not found: {args.input}")
        types = inspect(args.input)
        if not types.get("BF16"):
            if args.output is not None or args.stable:
                raise ValueError("An existing FP16 input is inspected in place. Omit --output and --stable.")
            return output_summary(args.input, types, digest(args.input))
    alternate = args.checkpoint is not None or args.download_checkpoint
    official = args.input is None and not alternate
    checkpoint_id = (checkpoint_identity(args.checkpoint) if args.checkpoint is not None
                     else CHECKPOINT["revision"] if args.download_checkpoint else None)
    if args.checkpoint is not None:
        directory = directory / "checkpoints" / checkpoint_id[:16]
        directory.mkdir(parents=True, exist_ok=True)
    output = args.output
    if output is None:
        name = FROZEN["filename"].removesuffix(".gguf")
        if alternate:
            name = name.replace("-FP16", "-checkpoint-FP16")
        if args.input is not None:
            name = args.input.stem.removesuffix("-BF16") + "-FP16"
        output = directory / (name + ("-stable" if args.stable else "") + ".gguf")
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = output.with_suffix(".conversion.json")

    if output.is_file():
        existing = output_summary(output, inspect(output), digest(output))
        if official and existing["matches_historical_fp16"] and not args.stable:
            return existing
        if receipt.is_file() and (not official or args.stable):
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            source_matches = args.input is None or saved.get("input_sha256") == digest(args.input)
            if (source_matches and saved.get("checkpoint_id") == checkpoint_id
                    and saved.get("sha256") == existing["sha256"]
                    and saved.get("stable") == args.stable):
                return saved
        raise ValueError(f"Existing output cannot be verified for this request: {output}. Select --output.")

    if args.input is not None:
        source = args.input
    elif alternate:
        source = checkpoint_to_bf16(args, directory)
    else:
        verify_space(output.parent, 2 * ARCHIVE["bytes"])
        if output.parent == directory:
            partial = (directory / ARCHIVE["filename"]).with_suffix(".gguf.part")
            remaining = 0 if (directory / ARCHIVE["filename"]).exists() else (
                ARCHIVE["bytes"] - (partial.stat().st_size if partial.exists() else 0))
            verify_space(directory, 2 * ARCHIVE["bytes"] + max(0, remaining))
        source = download_archive(directory)
    source_hash = ARCHIVE["sha256"] if official else digest(source)
    if not inspect(source).get("BF16"):
        raise ValueError(f"Expected BF16 tensors in the conversion input: {source}")

    result = convert(source, output, args.stable)
    checksum = digest(output)
    summary = output_summary(output, result["types"], checksum)
    summary["input_sha256"] = source_hash
    summary["checkpoint_id"] = checkpoint_id
    summary["stable"] = args.stable
    summary["conversions"] = dict(Counter(
        item["source"] + " to " + item["target"] for item in result["tensors"]))
    summary["overflow_tensors"] = sum(item["fp16_out_of_range"] > 0 for item in result["tensors"])
    receipt.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if source_hash == ARCHIVE["sha256"] and not args.stable and not summary["matches_historical_fp16"]:
        raise ValueError(f"Output was saved but differs from the frozen FP16 checksum: {output}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Use a local BF16 or FP16 GGUF")
    source.add_argument("--checkpoint", type=Path, help="Convert a local Qwen checkpoint")
    source.add_argument("--download-checkpoint", action="store_true", help="Fetch the fixed Qwen checkpoint")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, help="Override the converted GGUF path")
    parser.add_argument("--stable", action="store_true", help="Keep selected BF16 tensors in FP32")
    args = parser.parse_args()
    try:
        summary = prepare(args)
    except ImportError as error:
        parser.exit(1, f"Missing conversion dependency ({error}). See docs/REPRODUCIBILITY.md.\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Model preparation failed: {error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
