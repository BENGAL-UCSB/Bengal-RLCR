"""Build the BTProp True/False dataset into the formats the RLCR code expects.

Counterpart to `hotpotqa.py` / `trivia.py` in this directory. Reads the CSVs in
`data/BTProp/source/<version>/` and emits HuggingFace artifacts under
`data/BTProp/built/<version>/`. Both dataset versions go through this one builder so their
schemas cannot drift apart; see `data/BTProp/built/README.md` for what distinguishes them.

Two output formats are needed because the training and evaluation drivers load
datasets differently:

  * `rl_runner_boolean.py` calls `load_dataset(name)` with a single positional
    path (inherited from `rl_runner.py:68`), so the training data must be a
    directory of parquet files whose split names HuggingFace can infer from the
    `train-*` / `validation-*` / `test-*` filename prefixes.
  * `evaluation_boolean.py` tries `load_from_disk` first (inherited from
    `evaluation.py:17`), so evaluation needs `save_to_disk` output.

Both are written from the same in-memory dataset, so they cannot diverge.

Usage:
    python data/creation_scripts/btprop.py                 # v0 (frozen)
    python data/creation_scripts/btprop.py --version v1

Phase-3 (context-aware) variant -- same source CSVs, but `problem` carries a
retrieved EVIDENCE block so the belief head trains on the same context shape
BTProp feeds it at inference time (see `evidence_retrieval.py`):
    python data/creation_scripts/btprop.py --version v1 --out_version v1-ctx \\
        --with_evidence --bm25_url http://127.0.0.1:8321
"""

import argparse
import hashlib
import json
import os
import sys

import datasets

# The task template lives in `system_prompts_boolean` so that this builder, the
# tests, and the build manifest all hash the same string. That module sits at the
# repo root, which is not on the path when this script is run by its file path.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from system_prompts_boolean import BELIEF_TASK_TEMPLATE, BELIEF_TASK_TEMPLATE_EVIDENCE  # noqa: E402
from evidence_retrieval import fetch_evidence_map, DEFAULT_BM25_URL, DEFAULT_TOPK  # noqa: E402

# --- Paths and constants -----------------------------------------------------

DEFAULT_VERSION = "v0"


def source_dir(version):
    return os.path.join(_REPO_ROOT, "data", "BTProp", "source", version)


def output_dir(version):
    return os.path.join(_REPO_ROOT, "data", "BTProp", "built", version)

# `val` is renamed to `validation` for HuggingFace convention. It is the in-loop
# RL eval split; `test` is held back so mid-training evaluation never touches the
# split the final numbers are reported on.
TRAIN_SPLIT_FILES = {
    "train": "train.csv",
    "validation": "val.csv",
    "test": "test.csv",
}
OOD_SPLIT_FILE = "eval_factcheckgpt.csv"

# Columns carried through from the source CSVs. `dataset` is renamed to
# `statement_source` and the name `source` is deliberately avoided: a column
# literally named `source` would make the ORIGINAL `reward_fns.accuracy_reward`
# silently take its hotpot exact-match branch (`reward_fns.py:80`), because every
# dataset column is forwarded to the reward functions as a kwarg.
CARRIED_COLUMNS = ["statement", "domain", "pattern", "source_id"]

VALID_LABELS = {"True", "False"}


# --- Build -------------------------------------------------------------------

def parse_label(label):
    """Normalize a source label to the string "True" or "False".

    The `label` column arrives as a Python bool, because `load_dataset("csv",
    ...)` type-infers a column of "True"/"False" text as boolean. Accepting both
    forms keeps the builder working whichever way inference lands, and the
    `answer` column is emitted as a string either way -- that is what the reward
    functions and the eval configs expect.
    """
    if isinstance(label, bool):
        return str(label)
    label = str(label).strip().capitalize()
    if label not in VALID_LABELS:
        raise ValueError(f"Unexpected label {label!r}; expected one of {sorted(VALID_LABELS)}")
    return label


def build_example(example):
    """Map one source row to the columns the trainer and reward functions need."""
    return {
        "problem": BELIEF_TASK_TEMPLATE.format(statement=example["statement"]),
        "answer": parse_label(example["label"]),
        "statement_source": example["dataset"],
    }


def build_example_evidence(example, evidence_map):
    """`build_example`'s Phase-3 counterpart: `problem` carries EVIDENCE too.

    `evidence_map` must already hold every statement in the split -- raising
    on a miss (rather than substituting the no-evidence sentinel) keeps a
    stale/partial cache from silently training a fraction of rows closed-book.
    """
    evidence = evidence_map[example["statement"]]
    return {
        "problem": BELIEF_TASK_TEMPLATE_EVIDENCE.format(
            statement=example["statement"], evidence=evidence),
        "answer": parse_label(example["label"]),
        "statement_source": example["dataset"],
        "evidence": evidence,
    }


def load_split(version, csv_name, evidence_map=None):
    """Load one source CSV and map it into the target schema.

    `evidence_map`, if given, switches every row to `build_example_evidence`
    and keeps the extra `evidence` column; omitting it reproduces the
    original closed-book schema exactly (Phase 1/2 and every existing test
    depend on that being unchanged).
    """
    path = os.path.join(source_dir(version), csv_name)
    split = datasets.load_dataset("csv", data_files=path, split="train")
    keep = ["problem", "answer", "statement_source"] + CARRIED_COLUMNS
    if evidence_map is None:
        split = split.map(build_example)
    else:
        split = split.map(lambda ex: build_example_evidence(ex, evidence_map))
        keep = keep + ["evidence"]
    return split.remove_columns([c for c in split.column_names if c not in keep])


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def split_summary(split):
    labels = split["answer"]
    n_true = sum(1 for label in labels if label == "True")
    return {
        "n": len(labels),
        "n_true": n_true,
        "n_false": len(labels) - n_true,
        "base_rate_true": round(n_true / len(labels), 4) if labels else None,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default=DEFAULT_VERSION,
                        help="dataset version directory under data/BTProp/source/")
    parser.add_argument("--out_version", default=None,
                        help="output directory under data/BTProp/built/ (default: --version). "
                             "Set this when --with_evidence so a context-aware build never "
                             "overwrites the closed-book one built from the same source CSVs.")
    parser.add_argument("--with_evidence", action="store_true",
                        help="Phase 3: retrieve EVIDENCE per statement via BM25 and bake it "
                             "into `problem` with BELIEF_TASK_TEMPLATE_EVIDENCE instead of "
                             "BELIEF_TASK_TEMPLATE.")
    parser.add_argument("--bm25_url", default=DEFAULT_BM25_URL)
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--evidence_workers", type=int, default=16)
    args = parser.parse_args()
    version = args.version
    out_version = args.out_version or version

    SOURCE_DIR = source_dir(version)
    OUTPUT_DIR = output_dir(out_version)
    if not os.path.isdir(SOURCE_DIR):
        raise SystemExit(f"no source CSVs at {SOURCE_DIR}")
    if args.with_evidence and out_version == version:
        raise SystemExit(
            "--with_evidence would overwrite the closed-book build at "
            f"{OUTPUT_DIR} built from the same source CSVs; pass --out_version.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading source CSVs from", SOURCE_DIR)
    evidence_map = None
    if args.with_evidence:
        all_csvs = list(TRAIN_SPLIT_FILES.values()) + [OOD_SPLIT_FILE]
        statements = []
        for csv_name in all_csvs:
            path = os.path.join(SOURCE_DIR, csv_name)
            statements.extend(datasets.load_dataset("csv", data_files=path, split="train")["statement"])
        cache_path = os.path.join(OUTPUT_DIR, "evidence_cache.json")
        evidence_map = fetch_evidence_map(
            statements, bm25_url=args.bm25_url, topk=args.topk,
            max_workers=args.evidence_workers, cache_path=cache_path)

    train_dict = datasets.DatasetDict(
        {name: load_split(version, csv_name, evidence_map=evidence_map)
         for name, csv_name in TRAIN_SPLIT_FILES.items()}
    )
    ood_dataset = load_split(version, OOD_SPLIT_FILE, evidence_map=evidence_map)

    # 1. Parquet directory -- consumed by load_dataset() during training.
    hf_files_dir = os.path.join(OUTPUT_DIR, "hf_files")
    os.makedirs(hf_files_dir, exist_ok=True)
    for name, split in train_dict.items():
        split.to_parquet(os.path.join(hf_files_dir, f"{name}-00000-of-00001.parquet"))
    print("Wrote parquet splits to", hf_files_dir)

    # 2. save_to_disk -- consumed by load_from_disk() during evaluation.
    train_dict.save_to_disk(os.path.join(OUTPUT_DIR, "hf_dict"))
    # The OOD set is stored as a DatasetDict with a single split named "test" so
    # that an eval config can address it with the default `split: test`.
    datasets.DatasetDict({"test": ood_dataset}).save_to_disk(
        os.path.join(OUTPUT_DIR, "ood_factcheckgpt")
    )
    print("Wrote save_to_disk artifacts to", OUTPUT_DIR)

    # --- Self-verification ---------------------------------------------------
    # Both checks guard silent failure modes: a parquet directory that
    # load_dataset() cannot infer splits from would fail only after the model has
    # loaded on the cluster, and a row-count drift would go unnoticed entirely.

    print("\nVerifying the parquet directory round-trips through load_dataset()...")
    roundtrip = datasets.load_dataset(hf_files_dir)
    expected_splits = set(TRAIN_SPLIT_FILES)
    if set(roundtrip.keys()) != expected_splits:
        raise RuntimeError(
            f"load_dataset({hf_files_dir!r}) produced splits {sorted(roundtrip.keys())}, "
            f"expected {sorted(expected_splits)}. Training would fail to find its splits."
        )
    for name in expected_splits:
        if len(roundtrip[name]) != len(train_dict[name]):
            raise RuntimeError(
                f"Split {name!r} round-tripped to {len(roundtrip[name])} rows, "
                f"expected {len(train_dict[name])}."
            )
    print("  OK:", {name: len(roundtrip[name]) for name in sorted(expected_splits)})

    print("Verifying split sizes against the source manifest...")
    with open(os.path.join(SOURCE_DIR, "manifest.json")) as f:
        source_manifest = json.load(f)
    expected_counts = {
        "train": source_manifest["counts"]["splits"]["train"]["total"],
        "validation": source_manifest["counts"]["splits"]["val"]["total"],
        "test": source_manifest["counts"]["splits"]["test"]["total"],
    }
    for name, expected in expected_counts.items():
        actual = len(train_dict[name])
        if actual != expected:
            raise RuntimeError(f"Split {name!r} has {actual} rows, manifest says {expected}.")
    expected_ood = source_manifest["counts"]["heldout_factcheckgpt"]["n"]
    if len(ood_dataset) != expected_ood:
        raise RuntimeError(f"OOD set has {len(ood_dataset)} rows, manifest says {expected_ood}.")
    print(f"  OK: all split sizes match {os.path.relpath(SOURCE_DIR, _REPO_ROOT)}/manifest.json")

    # --- Build manifest ------------------------------------------------------

    belief_task_template = BELIEF_TASK_TEMPLATE_EVIDENCE if args.with_evidence else BELIEF_TASK_TEMPLATE
    manifest = {
        "version": version,
        "out_version": out_version,
        "with_evidence": args.with_evidence,
        "source_dir": os.path.relpath(SOURCE_DIR, _REPO_ROOT),
        "output_dir": os.path.relpath(OUTPUT_DIR, _REPO_ROOT),
        "belief_task_template": belief_task_template,
        "belief_task_template_sha256": hashlib.sha256(
            belief_task_template.encode()
        ).hexdigest(),
        "columns": (["problem", "answer", "statement_source"] + CARRIED_COLUMNS
                    + (["evidence"] if args.with_evidence else [])),
        "source_csv_sha256": {
            csv_name: file_sha256(os.path.join(SOURCE_DIR, csv_name))
            for csv_name in list(TRAIN_SPLIT_FILES.values()) + [OOD_SPLIT_FILE]
        },
        "splits": {name: split_summary(split) for name, split in train_dict.items()},
        "ood_factcheckgpt": split_summary(ood_dataset),
    }
    manifest_path = os.path.join(OUTPUT_DIR, "build_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("\nWrote", manifest_path)

    print("\nSplit summary:")
    for name, summary in manifest["splits"].items():
        print(f"  {name:<11} {summary}")
    print(f"  {'ood':<11} {manifest['ood_factcheckgpt']}")

    print("\nExample `problem`:\n")
    print(train_dict["train"][0]["problem"])
    print("\nExample `answer`:", train_dict["train"][0]["answer"])


if __name__ == "__main__":
    main()
