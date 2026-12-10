"""Compare saved native and Full-32B IFQA outputs on identical statements.

Uses the same score rules as eval/evaluate.py, without loading model weights.
Run with locally downloaded run artifacts; this script does no network access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reccon import io
from reccon.answer_scores import answer_scores, usable
from reccon.prompts.verify import R_FACT_QUESTION


SLOTS = ("s1", "s2", "s3")
R_FACT_PREFIX = R_FACT_QUESTION.split("{")[0]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def r_answers(findings: list, layer2: dict | None) -> list[float]:
    values = []
    for finding in findings:
        if not (usable(finding) and (
            finding.get("r_fact") or str(finding.get("q", "")).startswith(R_FACT_PREFIX)
        )):
            continue
        scores = answer_scores(finding, layer2)
        for verdict in finding.get("candidate_verdicts") or []:
            if verdict.get("from_R"):
                value = scores.get(str(verdict.get("candidate", "")).strip(), (None,))[0]
                if value is not None:
                    values.append(float(value))
    return values


def load_scores(directory: Path, judge_file: str) -> tuple[dict, dict]:
    files = {name: directory / f"{name}.json" for name in ("statements", "chains", "verify", "layer2")}
    files["judge"] = directory / judge_file
    keep = {row["statement"].strip() for row in json.loads(files["statements"].read_text())}
    chains = io.load_chains(str(directory))
    judge = json.loads(files["judge"].read_text())
    verify = json.loads(files["verify"].read_text())
    layer2 = json.loads(files["layer2"].read_text())
    result = {}
    for row in chains.values():
        statement = row["statement"].strip()
        raw = [(row["chains"].get(slot) or {}).get("p_true") for slot in SLOTS]
        if statement not in keep or row.get("gold") is None or any(p is None for p in raw):
            continue
        probabilities = [float(p) for p in raw]
        spread = max(probabilities) - min(probabilities) > 0.25
        chain_mean = sum(probabilities) / 3
        judgment = judge.get(row["statement"]) or {}
        parsed = bool(judgment.get("parse_ok"))
        reweighted = chain_mean
        if parsed:
            weights = [float(judgment["chains"][slot]["t"]) for slot in SLOTS]
            if sum(weights) > 0:
                reweighted = sum(p * w for p, w in zip(probabilities, weights)) / sum(weights)
        final = reweighted
        if parsed and not spread:
            candidates = r_answers(
                (verify.get(row["statement"]) or {}).get("findings", []),
                layer2.get(row["statement"]),
            )
            if candidates:
                final = 0.95 * reweighted + 0.05 * min(candidates)
        result[statement] = {"gold": bool(row["gold"]), "chain_mean": chain_mean,
                             "final": final, "spread": spread, "judged": parsed}
    return result, {name: digest(path) for name, path in files.items()}


def auroc(rows: list[tuple[bool, float]]) -> float:
    ranked = sorted(((1 - p, not gold) for gold, p in rows), key=lambda pair: pair[0])
    positives = sum(flag for _, flag in ranked)
    negatives = len(ranked) - positives
    if not positives or not negatives:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(ranked):
        j = i + 1
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += sum(flag for _, flag in ranked[i:j]) * (i + 1 + j) / 2
        i = j
    return 100 * (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def metrics(scores: dict, keys: list[str], field: str) -> dict:
    rows = [(scores[key]["gold"], scores[key][field]) for key in keys]
    return {"n": len(rows),
            "Brier_x100": 100 * sum((p - int(gold)) ** 2 for gold, p in rows) / len(rows),
            "AUROC_percent": auroc(rows),
            "accuracy_percent": 100 * sum((p >= 0.5) == gold for gold, p in rows) / len(rows)}


def paired_brier_ci(reference: dict, candidate: dict, keys: list[str], draws: int = 10000) -> list[float]:
    changes = [100 * ((candidate[key]["final"] - int(reference[key]["gold"])) ** 2
                      - (reference[key]["final"] - int(reference[key]["gold"])) ** 2)
               for key in keys]
    rng = random.Random(43)
    n = len(changes)
    bootstrap = sorted(sum(changes[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return [bootstrap[int(0.025 * draws)], bootstrap[int(0.975 * draws)]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--full32", required=True, type=Path)
    parser.add_argument("--base-cred-judge", type=Path,
                        help="Untrained Qwen3-32B judge on the same Full-32B chains and QA verification")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    native, native_hashes = load_scores(args.native, "judge.json")
    full34, full_hashes = load_scores(args.full32, "judge_32b_v5_s034.json")
    full38, full38_hashes = load_scores(args.full32, "judge_32b_v5_s038.json")
    if set(full34) != set(full38):
        raise ValueError("Full-32B checkpoints have different evaluated statement sets")
    keys = sorted(set(native) & set(full34))
    if any(len({native[key]["gold"], full34[key]["gold"], full38[key]["gold"]}) > 1 for key in keys):
        raise ValueError("Gold mismatch on common statements")
    result = {"cohort": {"native_total": len(native), "full32_total": len(full34),
                          "common": len(keys), "native_only": len(set(native) - set(keys)),
                          "full32_only": len(set(full34) - set(keys)),
                          "common_statement_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
                          "gold_mismatch": 0},
              "inputs_sha256": {"native": native_hashes, "full32_s034": full_hashes,
                                 "full32_s038": full38_hashes}, "settings": {}}
    for name, scores in (("all_native", native), ("full32_s034", full34), ("full32_s038", full38)):
        result["settings"][name] = {
            "final": metrics(scores, keys, "final"),
            "chain_mean": metrics(scores, keys, "chain_mean"),
            "spread_count": sum(scores[key]["spread"] for key in keys),
            "judged_count": sum(scores[key]["judged"] for key in keys),
        }
    result["paired_vs_native"] = {
        name: {"Brier_delta_x100": result["settings"][name]["final"]["Brier_x100"]
                                     - result["settings"]["all_native"]["final"]["Brier_x100"],
               "Brier_root_bootstrap_ci95": paired_brier_ci(native, scores, keys),
               "AUROC_delta_points": result["settings"][name]["final"]["AUROC_percent"]
                                       - result["settings"]["all_native"]["final"]["AUROC_percent"]}
        for name, scores in (("full32_s034", full34), ("full32_s038", full38))
    }
    if args.base_cred_judge is not None:
        base, base_hashes = load_scores(args.full32, args.base_cred_judge)
        if set(base) != set(full34):
            raise ValueError("Base credibility control has a different evaluated statement set")
        if any(base[key]["gold"] != full34[key]["gold"] for key in keys):
            raise ValueError("Base credibility control has a gold mismatch")
        name = "full32_base_cred"
        result["inputs_sha256"][name] = base_hashes
        result["settings"][name] = {
            "final": metrics(base, keys, "final"),
            "chain_mean": metrics(base, keys, "chain_mean"),
            "spread_count": sum(base[key]["spread"] for key in keys),
            "judged_count": sum(base[key]["judged"] for key in keys),
        }
        result["paired_vs_native"][name] = {
            "Brier_delta_x100": result["settings"][name]["final"]["Brier_x100"]
                                 - result["settings"]["all_native"]["final"]["Brier_x100"],
            "Brier_root_bootstrap_ci95": paired_brier_ci(native, base, keys),
            "AUROC_delta_points": result["settings"][name]["final"]["AUROC_percent"]
                                  - result["settings"]["all_native"]["final"]["AUROC_percent"],
        }
        result["paired_vs_s034"] = {
            "base_cred_Brier_delta_x100": result["settings"][name]["final"]["Brier_x100"]
                                          - result["settings"]["full32_s034"]["final"]["Brier_x100"],
            "base_cred_Brier_root_bootstrap_ci95": paired_brier_ci(full34, base, keys),
            "base_cred_AUROC_delta_points": result["settings"][name]["final"]["AUROC_percent"]
                                             - result["settings"]["full32_s034"]["final"]["AUROC_percent"],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"cohort": result["cohort"], "settings": result["settings"],
                      "paired_vs_native": result["paired_vs_native"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
