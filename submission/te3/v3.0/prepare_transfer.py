"""Prepare the versioned Evaluation 3 Drive folders from verified inputs."""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tarfile
from pathlib import Path

from fetch_inputs import FILES, REVISION, sha256


REPOSITORY = Path(__file__).resolve().parents[3]
VERSION = "v3.0"
INPUT_NAMES = sorted([*FILES, "full32/layer2.json"])


def write_checksums(directory: Path) -> None:
    lines = [f"{sha256(path)}  {path.name}" for path in sorted(directory.iterdir())
             if path.is_file() and path.name != "SHA256SUMS.txt"]
    (directory / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--image-tar", type=Path)
    args = parser.parse_args()

    audit_path = REPOSITORY / "reports/raw_json/ifqa_full32_same_cohort_20261208.json"
    audit = json.loads(audit_path.read_text())
    for name in INPUT_NAMES:
        path = args.inputs / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular input file: {path}")
        if name == "full32/layer2.json":
            arm, field = "full32_s034", "layer2"
        else:
            _, arm, field = FILES[name]
        if sha256(path) != audit["inputs_sha256"][arm][field]:
            raise ValueError(f"Input SHA-256 mismatch: {name}")

    model_dir = args.out / "Models" / VERSION
    data_dir = args.out / "Data" / VERSION
    container_dir = args.out / "Containers" / VERSION
    result_dir = args.out / "Results" / VERSION
    for directory in (model_dir, data_dir, container_dir, result_dir):
        directory.mkdir(parents=True, exist_ok=True)

    model_dir.joinpath("README.md").write_text(
        "# Hosted model sources\n\n"
        "Repository: https://huggingface.co/Alexps9yyy/rlcr4reccon\n\n"
        f"Revision: `{REVISION}`\n\n"
        "Stage 1: `models/RLCR-JOINT-32B-opt`\n\n"
        "Stage 3: `models/RLCR-QA-32B-opt`\n\n"
        "Stage 5: `models/RLCR-CRED-32B-opt-s034`\n\n"
        "These custom weights are hosted separately; no weight bytes are in this folder. "
        "Each subdirectory is approximately 65.5 GB. Coordinate weight transfer with T&E.\n"
    )

    archive_path = data_dir / "ifqa_replay_inputs_v3.0.tar.gz"
    with archive_path.open("wb") as output:
        with gzip.GzipFile(fileobj=output, mode="wb", filename="", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name in INPUT_NAMES:
                    path = args.inputs / name
                    info = tarfile.TarInfo(name)
                    info.size = path.stat().st_size
                    info.mode = 0o644
                    info.mtime = 0
                    with path.open("rb") as source:
                        archive.addfile(info, source)
    data_dir.joinpath("README.md").write_text(
        "# Frozen IFQA replay inputs\n\n"
        "Extract `ifqa_replay_inputs_v3.0.tar.gz` under `/output/input`. "
        "It contains 11 JSON files in `native/` and `full32/`. "
        "Their individual SHA-256 values are recorded in the Results audit JSON.\n"
    )

    shutil.copy2(REPOSITORY / "submission/te3/v3.0/REPORT.md",
                 result_dir / "BENGAL_Evaluation_3_Technical_Report.md")
    shutil.copy2(audit_path, result_dir / audit_path.name)
    result_dir.joinpath("README.md").write_text(
        "# Evaluation 3 results\n\n"
        "The technical report contains the five requested sections. "
        "`ifqa_full32_same_cohort_20261208.json` contains the expected replay result, "
        "input SHA-256 values, and matched-cohort fingerprint. "
        "The container writes `/output/ifqa_full32_same_cohort.json`.\n"
    )

    if args.image_tar is not None:
        if not args.image_tar.is_file():
            raise ValueError(f"Missing OCI image archive: {args.image_tar}")
        shutil.copy2(args.image_tar, container_dir / "bengal-rlcr-replay-3.0.tar")
    container_dir.joinpath("README.md").write_text(
        "# Archived-output replay image\n\n"
        "`bengal-rlcr-replay-3.0.tar` is the linux/amd64 image when supplied. "
        "It checks saved model outputs and does not perform trained-model inference. "
        "See the GitHub Evaluation 3 README for runtime and resource requirements.\n"
    )

    for directory in (model_dir, data_dir, container_dir, result_dir):
        write_checksums(directory)
    print(f"Prepared verified {VERSION} transfer folders under {args.out}")


if __name__ == "__main__":
    main()
