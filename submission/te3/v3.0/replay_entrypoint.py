"""Validate archived IFQA inputs, reproduce the matched report, and exit cleanly."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


EXPECTED = Path("/app/expected.json")
SCRIPT = Path("/app/pipeline_v2/111_ifqa_same_cohort_report.py")
OUTPUT_ROOT = Path("/output").resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    root = Path(os.environ.get("INPUT_ROOT", "/output/input")).resolve()
    result_file = Path(os.environ.get("RESULT_FILE", "/output/ifqa_full32_same_cohort.json")).resolve()
    if not root.is_relative_to(OUTPUT_ROOT) or not result_file.is_relative_to(OUTPUT_ROOT):
        raise ValueError("INPUT_ROOT and RESULT_FILE must be under /output")
    if root == result_file or result_file.is_relative_to(root):
        raise ValueError("RESULT_FILE must be outside INPUT_ROOT")

    download = os.environ.get("DOWNLOAD_INPUTS", "0")
    if download not in ("0", "1"):
        raise ValueError("DOWNLOAD_INPUTS must be 0 or 1")
    if download == "1":
        subprocess.run([sys.executable, "/app/fetch_inputs.py", "--out", str(root),
                        "--manifest", str(EXPECTED)], check=True)

    expected = json.loads(EXPECTED.read_text())
    for arm, directory in (("native", root / "native"),
                           ("full32_s034", root / "full32"),
                           ("full32_s038", root / "full32")):
        for name, digest in expected["inputs_sha256"][arm].items():
            filename = f"{name}.json"
            if name == "judge" and arm == "full32_s034":
                filename = "judge_32b_v5_s034.json"
            elif name == "judge" and arm == "full32_s038":
                filename = "judge_32b_v5_s038.json"
            path = directory / filename
            if path.is_symlink() or not path.is_file() or sha256(path) != digest:
                raise ValueError(f"Missing or mismatched archived input: {path}")

    result_file.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(SCRIPT), "--native", str(root / "native"),
                    "--full32", str(root / "full32"), "--out", str(result_file)], check=True)
    if json.loads(result_file.read_text()) != expected:
        raise ValueError("Recomputed metrics differ from the archived audit JSON")
    print(f"Verified archived IFQA evaluation: {result_file}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Evaluation replay failed: {error}", file=sys.stderr)
        raise SystemExit(1)
