"""Download the pinned, public IFQA run artifacts and verify every SHA-256."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path


REVISION = "9e8a3e1fde7ef381ed4f484601083c54c8f95c6e"
BASE = "https://huggingface.co/Alexps9yyy/rlcr4reccon/resolve"
FILES = {
    "native/statements.json": ("e1_native/run/ifqa/statements.json", "native", "statements"),
    "native/chains.json": ("e1_native/run/ifqa/chains.json", "native", "chains"),
    "native/verify.json": ("e1_native/run/ifqa/verify.json", "native", "verify"),
    "native/layer2.json": ("e1_native/run/ifqa/layer2.json", "native", "layer2"),
    "native/judge.json": ("e1e2e3/run/ifqa/judge.json", "native", "judge"),
    "full32/statements.json": ("reccon_joint_32b/ifqa/statements.json", "full32_s034", "statements"),
    "full32/chains.json": ("reccon_joint_32b/ifqa/chains.json", "full32_s034", "chains"),
    "full32/verify.json": ("ifqa_qa_32b/ifqa/verify.json", "full32_s034", "verify"),
    "full32/judge_32b_v5_s034.json": ("reccon_joint_32b/ifqa/judge_32b_v5_s034.json", "full32_s034", "judge"),
    "full32/judge_32b_v5_s038.json": ("reccon_joint_32b/ifqa/judge_32b_v5_s038.json", "full32_s038", "judge"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    expected = json.loads(args.manifest.read_text())["inputs_sha256"]

    for local_name, (remote_name, arm, field) in FILES.items():
        path = args.out / local_name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            raise ValueError(f"Refusing symlink input: {path}")
        checksum = expected[arm][field]
        if path.is_file() and sha256(path) == checksum:
            continue
        url = f"{BASE}/{REVISION}/eval_runs/{remote_name}?download=true"
        request = urllib.request.Request(url, headers={"User-Agent": "BENGAL-Eval3-replay/3.0"})
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".download-", delete=False) as temporary:
            temp_path = Path(temporary.name)
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    shutil.copyfileobj(response, temporary)
            except BaseException:
                temp_path.unlink(missing_ok=True)
                raise
        if sha256(temp_path) != checksum:
            temp_path.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch: {local_name}")
        os.replace(temp_path, path)
        print(f"Downloaded and verified {local_name}", flush=True)

    native_layer2 = args.out / "native/layer2.json"
    full_layer2 = args.out / "full32/layer2.json"
    if full_layer2.is_symlink():
        raise ValueError(f"Refusing symlink input: {full_layer2}")
    checksum = expected["full32_s034"]["layer2"]
    if not full_layer2.is_file() or sha256(full_layer2) != checksum:
        shutil.copyfile(native_layer2, full_layer2)
    if sha256(full_layer2) != checksum:
        raise ValueError("SHA-256 mismatch: full32/layer2.json")
    print("All 11 archived inputs verified", flush=True)


if __name__ == "__main__":
    main()
