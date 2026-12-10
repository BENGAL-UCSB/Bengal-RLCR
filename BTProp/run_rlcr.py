"""Run the trained Stage 1/3/5 interfaces through ReCCon on one frozen set.

Stage 1 and Stage 5 use local vLLM model directories. Stage 3 uses an already
running OpenAI-compatible vLLM endpoint. ReCCon Stages 2 and 4 and their
configured retrieval/model services are required. Each arm needs its own run
directory; this command does not claim to reproduce a historical archive.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from reccon import config as reccon_config


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def check_run_manifest(path: Path, value: dict, *, dry_run: bool) -> None:
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Run settings differ from {path}; use a new run directory")
    elif not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2) + "\n")


def check_frozen_cohort(input_path: Path, records_path: Path) -> None:
    """Reject a mismatched JSONL cohort before launching expensive model inference."""
    if input_path.suffix != ".jsonl":
        return  # The legacy Parquet input is checked by the existing generation manifest.
    records = json.loads(records_path.read_text())
    with input_path.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    def labels(items, label):
        found = {}
        for item in items:
            statement = item["statement"].strip()
            gold = item[label]
            if not isinstance(gold, bool) or (statement in found and found[statement] != gold):
                raise ValueError(f"Invalid or conflicting label for {statement[:80]!r}")
            found[statement] = gold
        return found
    if labels(rows, "root_gold") != labels(records, "gold"):
        raise ValueError("Stage 1 input and evaluation records have different statements or labels")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--stage1-input", required=True, type=Path,
                        help="Frozen JSONL/Parquet from eval/prepare_rlcr_inputs.py")
    parser.add_argument("--stage1-model", required=True, type=Path)
    parser.add_argument("--stage3-url", required=True, help="OpenAI-compatible Stage 3 /v1 endpoint")
    parser.add_argument("--stage3-model", required=True, help="Served model name at --stage3-url")
    parser.add_argument("--stage3-tokenizer", help="Tokenizer path or Hub ID for a fixed Stage 3 prompt budget")
    parser.add_argument("--stage3-prompt-tokens", type=int, help="Maximum Stage 3 prompt tokens")
    parser.add_argument("--stage5-model", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reccon.yaml")
    parser.add_argument("--stage1-tp", type=int, default=1)
    parser.add_argument("--stage5-tp", type=int, default=1)
    parser.add_argument("--search-backend", choices=("wiki", "context_all", "context_own", "context_full"))
    parser.add_argument("--fallback-chains", type=Path)
    parser.add_argument("--fallback-judge", type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dataset or not all(c.isalnum() or c in "_-" for c in args.dataset):
        parser.error("--dataset must be a simple name")
    if args.stage1_input.suffix not in (".jsonl", ".parquet"):
        parser.error("--stage1-input must be JSONL or Parquet")
    if args.stage1_tp < 1 or args.stage5_tp < 1 or args.bootstrap < 0:
        parser.error("GPU counts must be positive and bootstrap nonnegative")
    if (args.stage3_tokenizer is None) != (args.stage3_prompt_tokens is None):
        parser.error("Set --stage3-tokenizer and --stage3-prompt-tokens together")
    if args.stage3_prompt_tokens is not None and args.stage3_prompt_tokens < 1:
        parser.error("--stage3-prompt-tokens must be positive")
    data = ROOT / "data" / f"{args.dataset}.json"
    for label, path in (("Stage 1 input", args.stage1_input), ("evaluation records", data),
                        ("ReCCon config", args.config)):
        if not path.is_file():
            parser.error(f"{label} missing: {path}")
    for label, path in (("Stage 1 model", args.stage1_model), ("Stage 5 model", args.stage5_model)):
        if not (path / "config.json").is_file():
            parser.error(f"{label} needs a local config.json: {path}")
    for path in (args.fallback_chains, args.fallback_judge):
        if path is not None and not path.is_file():
            parser.error(f"Fallback file missing: {path}")
    check_frozen_cohort(args.stage1_input, data)
    task = reccon_config.task_of(reccon_config.load(args.config), args.dataset)

    run = args.run.resolve()
    settings = {
        "dataset": args.dataset, "stage1_input_sha256": digest(args.stage1_input),
        "records_sha256": digest(data), "config_sha256": digest(args.config),
        "stage1_model": str(args.stage1_model.resolve()),
        "stage3_url": args.stage3_url, "stage3_model": args.stage3_model,
        "stage3_tokenizer": args.stage3_tokenizer,
        "stage3_prompt_tokens": args.stage3_prompt_tokens,
        "stage5_model": str(args.stage5_model.resolve()),
        "search_backend": args.search_backend,
        "stage1_tp": args.stage1_tp, "stage5_tp": args.stage5_tp,
        "fallback_chains_sha256": digest(args.fallback_chains) if args.fallback_chains else None,
        "fallback_judge_sha256": digest(args.fallback_judge) if args.fallback_judge else None,
        "service_endpoints": {key: os.environ.get(key) for key in
                              ("JUDGE_URL", "GPTOSS_URL", "GEN_URL", "BM25_URL", "LONGBENCH_CONTEXTS")},
        "longbench_contexts_sha256": digest(Path(os.environ["LONGBENCH_CONTEXTS"]))
        if os.environ.get("LONGBENCH_CONTEXTS") else None,
    }
    check_run_manifest(run / "rlcr_manifest.json", settings, dry_run=args.dry_run)
    stage1 = [sys.executable, str(ROOT / "pipeline_v2/99_joint_chains.py"),
              "--model", str(args.stage1_model.resolve()),
              "--parquet" if args.stage1_input.suffix == ".parquet" else "--inputs",
              str(args.stage1_input.resolve()), "--out-dir", str(run / args.dataset),
              "--prompt-mode", "tabc", "--tp", str(args.stage1_tp),
              "--batch-size", "16", "--resume", "--embed-context"]
    if args.fallback_chains:
        stage1 += ["--fallback-chains", str(args.fallback_chains.resolve())]
    qa_env = os.environ.copy()
    for key in ("SEARCH_BACKEND", "RLCR_QA_TOKENIZER", "RLCR_QA_PROMPT_TOKENS"):
        qa_env.pop(key, None)
    qa_env.update({"PY": sys.executable, "CONFIG": str(args.config.resolve()),
                   "STAGES": "2 3 4", "RLCR_QA_SCORER": "1",
                   "RLCR_QA_BASE_URL": args.stage3_url, "RLCR_QA_MODEL": args.stage3_model})
    if args.stage3_tokenizer:
        qa_env["RLCR_QA_TOKENIZER"] = args.stage3_tokenizer
        qa_env["RLCR_QA_PROMPT_TOKENS"] = str(args.stage3_prompt_tokens)
    if args.search_backend:
        qa_env["SEARCH_BACKEND"] = args.search_backend
    middle = ["bash", str(ROOT / "run_pipeline.sh"), args.dataset, str(run)]
    result_dir = run / "results"
    stage5 = [sys.executable, str(ROOT / "pipeline_v2/101_e2e_reccon_eval.py"),
              "--cred-model", str(args.stage5_model.resolve()), "--run", str(run),
              "--ds", args.dataset, "--config", str(args.config.resolve()),
              "--tag", "rlcr", "--tp", str(args.stage5_tp), "--batch-size", "16",
              "--bootstrap", str(args.bootstrap), "--out", str(result_dir)]
    if args.fallback_judge:
        stage5 += ["--fallback-judge", str(args.fallback_judge.resolve())]
    commands = [(stage1, None), (middle, qa_env), (stage5, None)]
    if task == "mcq":
        commands.append(([sys.executable, str(ROOT / "eval/mcq_eval.py"), args.dataset,
                          "--run", str(run), "--config", str(args.config.resolve()),
                          "--tag", "_rlcr", "--bootstrap", str(args.bootstrap)], None))
    for command, env in commands:
        print("+", " ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, env=env, check=True)
    if not args.dry_run:
        print(f"ReCCon results: {result_dir / 'results.json'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"RLCR ReCCon run failed: {error}", file=sys.stderr)
        raise SystemExit(1)
