"""Prepare the versioned Evaluation 3 Drive folders from verified inputs."""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from fetch_inputs import FILES, sha256


REPOSITORY = Path(__file__).resolve().parents[1]
VERSION = "v3.0"
INPUT_NAMES = sorted([*FILES, "full32/layer2.json"])
STAGE1_SHA256 = "f2168382d39cd763b15791de0c986d784088b8c676cbe4cfff383343293154c6"


def write_checksums(directory: Path) -> None:
    lines = [f"{sha256(path)}  {path.name}" for path in sorted(directory.iterdir())
             if path.is_file() and path.name != "SHA256SUMS.txt"]
    (directory / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report-pdf", required=True, type=Path,
                        help="Final technical report PDF")
    parser.add_argument("--report-docx", type=Path)
    parser.add_argument("--report-tex", type=Path)
    parser.add_argument("--stage1-input", required=True, type=Path,
                        help="Frozen IFQA Stage 1 evidence Parquet from the pinned Hub revision")
    parser.add_argument("--code-ref", default="HEAD", help="Git commit or tag to archive as both build contexts")
    parser.add_argument("--image-tar", type=Path)
    parser.add_argument("--inference-image-tar", type=Path)
    args = parser.parse_args()

    if args.report_pdf.is_symlink() or not args.report_pdf.is_file():
        raise ValueError(f"Missing regular report PDF: {args.report_pdf}")
    with args.report_pdf.open("rb") as report_file:
        if report_file.read(5) != b"%PDF-":
            raise ValueError(f"Invalid report PDF: {args.report_pdf}")
    if not args.stage1_input.is_file() or sha256(args.stage1_input) != STAGE1_SHA256:
        raise ValueError("Frozen Stage 1 IFQA input is missing or has the wrong SHA-256")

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
        "The adjacent `weights_manifest.json` identifies the base, trained Stage 1, "
        "Stage 3, selected Stage 5, and alternate Stage 5 files with exact revisions and SHA-256 values. "
        "The model weights are hosted separately; no weight bytes are in this folder. "
        "Coordinate weight transfer with T&E.\n"
    )
    shutil.copy2(REPOSITORY / "delivery/weights_manifest.json",
                 model_dir / "weights_manifest.json")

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
        "Their individual SHA-256 values are recorded in the Results audit JSON. "
        "`ifqa_stage1_input.parquet` is the separate frozen BM25 evidence input for GPU Stage 1; "
        f"its SHA-256 is {STAGE1_SHA256}.\n"
    )
    shutil.copy2(args.stage1_input, data_dir / "ifqa_stage1_input.parquet")

    shutil.copy2(args.report_pdf, result_dir / "BENGAL_Evaluation_3_Technical_Report.pdf")
    for source, name in ((args.report_docx, "BENGAL_Evaluation_3_Technical_Report.docx"),
                         (args.report_tex, "main.tex")):
        if source:
            if not source.is_file():
                raise ValueError(f"Missing report source: {source}")
            shutil.copy2(source, result_dir / name)
    shutil.copy2(audit_path, result_dir / audit_path.name)
    shutil.copy2(REPOSITORY / "reports/RESULTS_INDEX.md", result_dir / "RESULTS_INDEX.md")
    aggregate_dir = result_dir / "aggregates"
    aggregate_dir.mkdir(exist_ok=True)
    for source in sorted((REPOSITORY / "reports/results").glob("*.json")):
        shutil.copy2(source, aggregate_dir / source.name)
    result_dir.joinpath("README.md").write_text(
        "# Evaluation 3 results\n\n"
        "The technical report PDF is included in this Results folder. Section 3.1 is "
        "reproducible with the provided CPU replay and frozen inputs. Sections 3.2-3.4 "
        "provide context from archived studies; not all raw generations are supplied. "
        "`ifqa_full32_same_cohort_20261208.json` contains the expected replay result, "
        "input SHA-256 values, and matched-cohort fingerprint. "
        "The container writes `/output/ifqa_full32_same_cohort.json`.\n"
    )

    for source, target in ((args.image_tar, "bengal-rlcr-replay-3.0.tar"),
                           (args.inference_image_tar, "bengal-inference-3.0.tar")):
        if source is not None:
            if not source.is_file():
                raise ValueError(f"Missing OCI image archive: {source}")
            shutil.copy2(source, container_dir / target)
    for name in ("Dockerfile.replay", "Dockerfile.inference", "docker-compose.yml"):
        shutil.copy2(REPOSITORY / "delivery" / name, container_dir / name)
    commit = subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", args.code_ref + "^{}"], text=True).strip()
    subprocess.run(["git", "-C", str(REPOSITORY), "archive", "--format=tar.gz",
                    "--output", str(container_dir / "build-context.tar.gz"), args.code_ref], check=True)
    root_readme = (REPOSITORY / "delivery/TRANSFER_README.md").read_text().replace("__CODE_COMMIT__", commit)
    (args.out / "README.md").write_text(root_readme)
    container_dir.joinpath("README.md").write_text(
        "# Container build context and recipes\n\n"
        "Unpack `build-context.tar.gz` into `build-context/` here. Build both images "
        "using the commands in the transfer root README. `docker-compose.yml` is supplied "
        "for local orchestration. Optional OCI tar files are present only if supplied "
        "when this package was generated.\n"
    )

    for directory in (model_dir, data_dir, container_dir, result_dir):
        write_checksums(directory)
    write_checksums(aggregate_dir)
    write_checksums(args.out)
    print(f"Prepared verified {VERSION} transfer folders under {args.out}")


if __name__ == "__main__":
    main()
