"""Verify separately downloaded model files against the frozen SHA-256 list."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model", action="append", help="Manifest label: base, stage1, stage3, stage5, or stage5_alternate; default all")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("weights_manifest.json").read_text())
    names = args.model or list(manifest["models"])
    for name in names:
        model = manifest["models"][name]
        prefix = args.root / ("base_qwen3_32b" if name == "base" else "trained")
        for entry in model["files"]:
            path = prefix / entry["path"]
            if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["size_bytes"]:
                raise ValueError(f"Missing or wrong-size model artifact: {path}")
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Wrong SHA-256 for model artifact: {path}")
        print(f"Verified {name}: {len(model['files'])} files", flush=True)


if __name__ == "__main__":
    main()
