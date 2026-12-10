"""Compare two ReCCon runs on exactly the same parseable statements.

Reports full source coverage, matched labels, final probability metrics, and
paired Brier uncertainty. For LongBench document panels, resampling uses
``document_group``; for multiple choice it uses ``qid``. No scores are filled
for missing parses.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import evaluate as ev  # noqa: E402
from reccon import config, io  # noqa: E402


def check_run_inputs(base_run: Path, trained_run: Path, dataset: str, records_sha256: str) -> dict:
    """Require the same frozen evidence, labels, config and LongBench contexts."""
    paths = [run / "rlcr_manifest.json" for run in (base_run, trained_run)]
    if not any(path.exists() for path in paths):
        return {"input_manifests": "legacy_unavailable"}
    if not all(path.is_file() for path in paths):
        raise ValueError("Only one run has a frozen-input manifest")
    base, trained = [json.loads(path.read_text()) for path in paths]
    keys = ("dataset", "stage1_input_sha256", "records_sha256", "config_sha256",
            "search_backend", "longbench_contexts_sha256")
    changed = [key for key in keys if base.get(key) != trained.get(key)]
    if changed:
        raise ValueError(f"Frozen inputs or ReCCon settings differ: {', '.join(changed)}")
    if base["dataset"] != dataset or base["records_sha256"] != records_sha256:
        raise ValueError("Run manifest does not match the requested dataset or installed records")
    return {"input_manifests": "matched", "stage1_input_sha256": base["stage1_input_sha256"],
            "records_sha256": base["records_sha256"]}


def run_scores(run: Path, dataset: str, tag: str, cfg: dict) -> dict[str, tuple[bool, float]]:
    directory = run / dataset
    keep = {row["statement"].strip() for row in io.load(io.path(directory, "statements"))}
    chains = [row for row in io.load_chains(str(directory)).values()
              if row["statement"].strip() in keep and row.get("gold") is not None
              and all((row["chains"].get(slot) or {}).get("p_true") is not None for slot in ev.VS)]
    task = config.task_of(cfg, dataset)
    gold, _mean, _weighted, final, _spread, _audited, _judged, _mixed = ev.estimates(
        str(directory), tag, cfg["spread"], cfg["eval"]["mix"],
        r_answers_on=task in cfg["verify"]["r_candidates"],
        r_source=cfg["eval"]["r_source"],
        contra=task not in cfg["verify"].get("spread_only_tasks", []),
        repeat_source=False,
    )
    if len(chains) != len(gold):
        raise ValueError(f"{run}: final score count differs from eligible chains")
    result = {}
    for row, label, score in zip(chains, gold, final, strict=True):
        if bool(row["gold"]) != bool(label):
            raise ValueError(f"{run}: chain order or label changed")
        result[row["statement"].strip()] = (bool(label), float(score))
    return result


def summarize(rows: list[tuple[bool, float]]) -> dict:
    if not rows:
        raise ValueError("No matched parseable statements")
    values = ev.metrics([score for _, score in rows], [label for label, _ in rows])
    return {name.lower().replace("-", "_"): float(value) if value == value else None
            for name, value in zip(ev.METRICS, values, strict=True)}


def paired_brier_ci(groups: dict[str, list[str]], base: dict, trained: dict,
                    repeats: int, seed: int) -> list[float] | None:
    if repeats <= 0:
        return None
    rng = random.Random(seed)
    keys = sorted(groups)
    deltas = []
    for _ in range(repeats):
        sample = [statement for _ in keys for statement in groups[rng.choice(keys)]]
        delta = sum((trained[s][1] - trained[s][0]) ** 2 - (base[s][1] - base[s][0]) ** 2
                    for s in sample) / len(sample)
        deltas.append(100 * delta)
    deltas.sort()
    return [deltas[int(0.025 * repeats)], deltas[min(repeats - 1, int(0.975 * repeats))]]


def compare(base: dict, trained: dict, records: list[dict], *, allow_intersection: bool,
            repeats: int, seed: int) -> dict:
    if set(base) != set(trained) and not allow_intersection:
        raise ValueError("Base and trained runs have different parseable statements; pass --allow-intersection to report the common cohort")
    matched = sorted(set(base) & set(trained))
    metadata = {}
    for row in records:
        statement = row["statement"].strip()
        if statement in metadata and metadata[statement]["gold"] != row["gold"]:
            raise ValueError(f"Conflicting source label: {statement[:80]!r}")
        metadata[statement] = row
    for arm_name, arm in (("base", base), ("trained", trained)):
        for statement, (label, _score) in arm.items():
            if statement not in metadata or label != metadata[statement]["gold"]:
                raise ValueError(f"{arm_name} contains a statement or label outside the frozen source: {statement[:80]!r}")
    for statement in matched:
        if statement not in metadata or base[statement][0] != trained[statement][0] or base[statement][0] != metadata[statement]["gold"]:
            raise ValueError(f"Cohort or label mismatch: {statement[:80]!r}")
    base_metrics = summarize([base[s] for s in matched])
    trained_metrics = summarize([trained[s] for s in matched])
    groups = defaultdict(list)
    for statement in matched:
        record = metadata[statement]
        group = record.get("document_group") or record.get("qid") or statement
        groups[str(group)].append(statement)
    fingerprint = sha256(json.dumps([(s, base[s][0]) for s in matched], ensure_ascii=False).encode()).hexdigest()
    return {
        "source_records": len(records), "source_unique_statements": len(metadata),
        "base_parseable": len(base), "trained_parseable": len(trained),
        "matched": len(matched), "excluded_base_only": len(set(base) - set(trained)),
        "excluded_trained_only": len(set(trained) - set(base)),
        "matched_cohort_sha256": fingerprint, "bootstrap_groups": len(groups),
        "base": base_metrics, "trained": trained_metrics,
        "trained_minus_base_brier_x100": trained_metrics["brier"] - base_metrics["brier"],
        "paired_brier_ci95_x100": paired_brier_ci(groups, base, trained, repeats, seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-run", required=True, type=Path)
    parser.add_argument("--trained-run", required=True, type=Path)
    parser.add_argument("--base-tag", default="")
    parser.add_argument("--trained-tag", default="_rlcr")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reccon.yaml")
    parser.add_argument("--allow-intersection", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    cfg = config.load(args.config)
    records_path = ROOT / "data" / f"{args.dataset}.json"
    source_sha256 = sha256(records_path.read_bytes()).hexdigest()
    input_check = check_run_inputs(args.base_run, args.trained_run, args.dataset, source_sha256)
    records = json.loads(records_path.read_text())
    result = compare(run_scores(args.base_run, args.dataset, args.base_tag, cfg),
                     run_scores(args.trained_run, args.dataset, args.trained_tag, cfg),
                     records, allow_intersection=args.allow_intersection,
                     repeats=args.bootstrap, seed=args.seed)
    result.update(dataset=args.dataset, base_run=str(args.base_run), trained_run=str(args.trained_run),
                  source_sha256=source_sha256)
    result.update(input_check)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("dataset", "matched", "base", "trained",
                                                   "trained_minus_base_brier_x100", "paired_brier_ci95_x100")},
                     allow_nan=False))


if __name__ == "__main__":
    main()
