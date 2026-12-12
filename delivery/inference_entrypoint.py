"""Run real vLLM inference for one BENGAL probability interface.

The three stages are separate controls over frozen ReCCon contexts. This entry
point does not claim to rebuild the retrieval and Layer 2 stages.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


APP = Path(__file__).resolve().parents[1]
OUTPUT = Path("/output").resolve()
PIPELINE = APP / "BTProp/pipeline_v2"


def under_output(value: str) -> Path:
    path = Path(value).resolve()
    if path == OUTPUT or not path.is_relative_to(OUTPUT):
        raise ValueError(f"Path must be inside /output: {value}")
    return path


def required(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular input file: {path}")
    return path


def prepare_run(source: Path, target: Path, ds: str, *, dry_run: bool = False) -> None:
    src = source / "run" / ds
    dst = target / ds
    if not dry_run:
        dst.mkdir(parents=True, exist_ok=True)
    for name in ("statements.json", "chains.json", "verify.json", "layer2.json"):
        src_path = required(src / name)
        dst_path = dst / name
        if dst_path.is_symlink():
            raise ValueError(f"Unsafe existing output: {dst_path}")
        if dst_path.exists():
            if not dst_path.is_file():
                raise ValueError(f"Unsafe existing output: {dst_path}")
            continue
        if not dry_run:
            shutil.copyfile(src_path, dst_path)


def main() -> int:
    # A mounted /output replaces the image directory; create all writable caches
    # before vLLM, Transformers, or tempfile may use their defaults.
    for directory in ("/output/home", "/output/tmp", "/output/cache/huggingface",
                      "/output/cache/vllm", "/output/cache/torchinductor"):
        Path(directory).mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("stage1", "stage3", "stage5"),
                        default=os.environ.get("INFER_STAGE"), required="INFER_STAGE" not in os.environ)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stage = args.stage
    if stage not in ("stage1", "stage3", "stage5"):
        raise ValueError("INFER_STAGE must be stage1, stage3 or stage5")
    model = Path(os.environ.get("MODEL_PATH", "")).resolve()
    if not model.is_dir() or not (model / "config.json").is_file():
        raise ValueError("MODEL_PATH must contain a local model with config.json")
    source = under_output(os.environ.get("INPUT_ROOT", "/output/input"))
    target = under_output(os.environ.get("RUN_ROOT", "/output/run"))
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("INPUT_ROOT and RUN_ROOT must be separate directories")
    ds = os.environ.get("DATASET", "ifqa")
    if not ds or not all(ch.isalnum() or ch in "_-" for ch in ds):
        raise ValueError("DATASET must be a simple name")
    if not (target / ds).resolve().is_relative_to(OUTPUT):
        raise ValueError("RUN_ROOT dataset directory must stay under /output")
    if (target / ds).is_symlink():
        raise ValueError("RUN_ROOT dataset directory cannot be a symlink")
    for name in ("statements.json", "chains.json", "verify.json", "layer2.json"):
        if (target / ds / name).is_symlink():
            raise ValueError(f"Unsafe existing output: {target / ds / name}")
    tp = int(os.environ.get("TP", "1"))
    gpu_util = float(os.environ.get("GPU_UTIL", "0.80"))
    if tp < 1 or not 0.2 <= gpu_util <= 0.95:
        raise ValueError("TP or GPU_UTIL is outside the supported range")
    common = ["--tp", str(tp), "--gpu-util", str(gpu_util)]

    if stage == "stage1":
        named_input = os.environ.get("STAGE1_INPUT")
        candidates = ([under_output(named_input)] if named_input else
                      [source / "stage1.jsonl", source / f"{ds}_joint.jsonl",
                       source / f"{ds}_joint.parquet"])
        input_file = next((path for path in candidates if path.is_file()), None)
        if input_file is None:
            raise ValueError(f"Stage 1 input missing; tried {', '.join(map(str, candidates))}")
        required(input_file)
        input_flag = "--parquet" if input_file.suffix == ".parquet" else "--inputs"
        command = [sys.executable, str(PIPELINE / "99_joint_chains.py"),
                   "--model", str(model), input_flag, str(input_file),
                   "--out-dir", str(target / ds), "--prompt-mode", "tabc",
                   "--temperature", "0.7", "--max-tokens", "2048",
                   "--resume", "--batch-size", "16", *common]
        if input_file.suffix == ".jsonl":
            command.append("--embed-context")
        fallback = source / "native" / "chains.json"
        if fallback.exists():
            command.extend(["--fallback-chains", str(required(fallback))])
    elif stage == "stage3":
        required(source / "run" / ds / "verify.json")
        command = [sys.executable, str(PIPELINE / "100_refresh_cred_and_eval.py"),
                   "rescore", "--model", str(model), "--src-run", str(source / "run"),
                   "--dst-run", str(target), "--datasets", ds,
                   "--prompt-budget", "2560", "--recover-belief", "--batch-size", "16",
                   *common]
    else:
        prepare_run(source, target, ds, dry_run=args.dry_run)
        result = under_output(os.environ.get("RESULT_DIR", "/output/results"))
        bootstrap = int(os.environ.get("BOOTSTRAP", "10000"))
        if bootstrap < 0:
            raise ValueError("BOOTSTRAP must be nonnegative")
        command = [sys.executable, str(PIPELINE / "101_e2e_reccon_eval.py"),
                   "--cred-model", str(model), "--run", str(target), "--ds", ds,
                   "--tag", "model", "--config", str(APP / "BTProp/configs/reccon.yaml"),
                   "--max-tokens", "2048", "--prompt-budget", "3584",
                   "--batch-size", "16",
                   "--bootstrap", str(bootstrap), "--out", str(result), *common]
        fallback = source / "native" / "judge.json"
        if fallback.exists():
            command.extend(["--fallback-judge", str(required(fallback))])

    if args.dry_run:
        print(" ".join(command))
        return 0
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"BENGAL inference failed: {error}", file=sys.stderr)
        raise SystemExit(1)
