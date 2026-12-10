"""Freeze one IFQA/OOD/LongBench cohort for Stage 1 and ReCCon evaluation.

Input records are a JSON array or JSONL with ``statement`` and boolean ``gold``.
Evidence can be present in each record or supplied separately as JSONL rows
with ``statement`` and ``evidence``. Grounded records retain their ``context``
or ``context_id`` for ReCCon's later stages. This script never retrieves or
silently truncates evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        with path.open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    elif path.suffix == ".json":
        rows = json.loads(path.read_text())
    else:
        raise ValueError(f"Use JSON or JSONL: {path}")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a list of records: {path}")
    return rows


def context_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n\n".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return ""


def build(records: list[dict], evidence_rows: list[dict], task: str) -> list[dict]:
    evidence = {}
    for row in evidence_rows:
        statement, text = row.get("statement"), row.get("evidence")
        if not isinstance(statement, str) or not isinstance(text, str) or not text.strip():
            raise ValueError("Evidence rows need nonempty statement and evidence text")
        key = statement.strip()
        if key in evidence and evidence[key] != text:
            raise ValueError(f"Conflicting evidence for {key[:80]!r}")
        evidence[key] = text

    output, seen = [], {}
    questions = defaultdict(list)
    for index, row in enumerate(records):
        statement, gold = row.get("statement"), row.get("gold")
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError(f"record {index}: statement must be nonempty text")
        if not isinstance(gold, bool):
            raise ValueError(f"record {index}: gold must be a JSON boolean")
        statement = statement.strip()
        if task == "grounded" and not (row.get("context") or row.get("context_id")):
            raise ValueError(f"record {index}: grounded task needs context or context_id")
        text = evidence.get(statement, row.get("evidence"))
        if text is None and row.get("context") is not None:
            text = context_text(row["context"])
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"record {index}: no evidence for {statement[:80]!r}")
        item = {"statement": statement, "root_gold": gold, "evidence": text}
        for field in ("context", "context_id"):
            if field in row:
                item[field] = row[field]
        if statement in seen and seen[statement] != item:
            raise ValueError(f"record {index}: conflicting duplicate statement {statement[:80]!r}")
        seen[statement] = item
        if task == "mcq":
            qid, choice = row.get("qid"), row.get("choice")
            if not isinstance(qid, str) or not qid or choice not in ("A", "B", "C", "D"):
                raise ValueError(f"record {index}: MCQ needs qid and choice A/B/C/D")
            questions[qid].append((choice, gold))
        output.append(item)
    if not output:
        raise ValueError("Evaluation records are empty")
    if task == "mcq":
        for qid, options in questions.items():
            if len(options) != 4 or {choice for choice, _ in options} != {"A", "B", "C", "D"} or sum(g for _, g in options) != 1:
                raise ValueError(f"MCQ question {qid!r} must have four options and exactly one true answer")
    return output


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Name from BTProp/configs/reccon.yaml tasks")
    parser.add_argument("--task", choices=("factcheck", "prediction", "grounded", "mcq"), required=True)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--evidence-jsonl", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--install-data", action="store_true",
                        help="Copy the frozen records to BTProp/data/<dataset>.json for evaluation")
    args = parser.parse_args()
    if not args.dataset or not all(c.isalnum() or c in "_-" for c in args.dataset):
        parser.error("--dataset must be a simple name")
    records = read_rows(args.records)
    input_rows = build(records, read_rows(args.evidence_jsonl) if args.evidence_jsonl else [], args.task)
    args.out.mkdir(parents=True, exist_ok=True)
    stage1_path = args.out / "stage1.jsonl"
    with stage1_path.open("w") as handle:
        for row in input_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    records_path = args.out / "records.json"
    write_json(records_path, records)
    if args.install_data:
        target = Path(__file__).resolve().parents[1] / "data" / f"{args.dataset}.json"
        if target.exists() and target.read_bytes() != records_path.read_bytes():
            raise ValueError(f"Existing evaluation dataset differs: {target}")
        target.write_bytes(records_path.read_bytes())
    summary = {
        "dataset": args.dataset, "task": args.task, "records": len(records),
        "unique_statements": len({row["statement"] for row in input_rows}),
        "labels": dict(Counter("true" if row["root_gold"] else "false" for row in input_rows)),
        "source_sha256": sha256(args.records.read_bytes()).hexdigest(),
        "stage1_sha256": sha256(stage1_path.read_bytes()).hexdigest(),
        "records_sha256": sha256(records_path.read_bytes()).hexdigest(),
        "with_context": sum("context" in row or "context_id" in row for row in input_rows),
    }
    write_json(args.out / "manifest.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
