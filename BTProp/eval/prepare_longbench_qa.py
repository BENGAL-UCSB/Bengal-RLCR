"""Freeze the latest BTProp LongBench-QA paragraph panel for paired ReCCon runs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def selected_context(document, spans):
    """Join adjacent selected paragraphs as in upstream select_paragraphs.py."""
    if not spans:
        raise ValueError("No selected paragraphs")
    runs = []
    for start, end in sorted(spans):
        if not 0 <= start < end <= len(document):
            raise ValueError("Invalid selected paragraph offset")
        if runs and start <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([start, end])
    return "\n[...]\n".join(document[start:end] for start, end in runs)


def build(upstream, out, pilot_documents=8):
    base = upstream / "longbench_qa"
    questions = {q["id"]: q for q in json.loads((base / "questions.json").read_text())}
    manifest = json.loads((base / "manifest.json").read_text())
    spans = {(r["qid"], r["arm"]): r for r in jsonl(base / "eval/results/paragraph/spans.jsonl")}
    source = base / "eval/results/paragraph/sentences_reccon.jsonl"
    source_rows = [r for r in jsonl(source) if r["arm"] == "attn_para"]
    if len(source_rows) != 696 or len({(r["qid"], r["idx"]) for r in source_rows}) != len(source_rows):
        raise ValueError("The frozen paragraph sentence cohort changed")
    if any(r["claude_label"] not in ("right", "wrong") for r in source_rows):
        raise ValueError("Unlabelled sentence in fixed cohort")
    qids = sorted({r["qid"] for r in source_rows})
    contexts, documents = {}, {}
    for qid in qids:
        q = questions[qid]
        doc_id = q["qid"]
        path = base / q["document"]
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != manifest[doc_id]["sha256"]:
            raise ValueError(f"LongBench original document changed: {doc_id}")
        doc = documents.setdefault(doc_id, raw.decode("utf-8"))
        contexts[qid] = selected_context(doc, spans[(qid, "attn_para")]["spans"])
    records = []
    for r in source_rows:
        statement = r["standalone"].strip()
        if not statement:
            raise ValueError("Empty standalone statement")
        records.append({"statement": statement, "gold": r["claude_label"] == "right",
                        "context_id": r["qid"], "qid": r["qid"], "idx": r["idx"],
                        "document_group": questions[r["qid"]]["qid"], "task": "grounded"})
    if len({r["statement"] for r in records}) != len(records):
        raise ValueError("ReCCon would collapse duplicate statements")
    docs = sorted({r["document_group"] for r in records})
    if len(qids) != 125 or len(docs) != 53:
        raise ValueError("The corrected LongBench question/document cohort changed")
    # Pilot selection sees document IDs only; it never uses labels or native scores.
    pilot_docs = set(sorted(docs, key=lambda d: sha256(d.encode()).hexdigest())[:pilot_documents])
    for name, selected in (("full", records),
                           ("pilot", [r for r in records if r["document_group"] in pilot_docs])):
        destination = out / name
        selected_qids = sorted({r["qid"] for r in selected})
        write_json(destination / "records.json", selected)
        write_json(destination / "contexts.json", [{"_id": qid, "context": contexts[qid]}
                                                    for qid in selected_qids])
        with (destination / "joint_inputs.jsonl").open("w") as handle:
            for r in selected:
                handle.write(json.dumps({"statement": r["statement"], "root_gold": r["gold"],
                    "evidence": contexts[r["qid"]]}, ensure_ascii=False) + "\n")
        summary = {"upstream_manifest_sha256": sha256((base / "manifest.json").read_bytes()).hexdigest(),
                   "source_sha256": sha256(source.read_bytes()).hexdigest(),
                   "records_sha256": sha256((destination / "records.json").read_bytes()).hexdigest(),
                   "contexts_sha256": sha256((destination / "contexts.json").read_bytes()).hexdigest(),
                   "joint_inputs_sha256": sha256((destination / "joint_inputs.jsonl").read_bytes()).hexdigest(),
                   "panel": "attn_para_sample0", "label_source": "first_pass_claude_sentence_labels",
                   "sentences": len(selected), "questions": len(selected_qids),
                   "documents": len({r["document_group"] for r in selected}),
                   "labels": dict(Counter("right" if r["gold"] else "wrong" for r in selected)),
                   "selection_policy": "all default-paragraph sample0 sentences" if name == "full"
                     else "eight documents by hash before looking at labels"}
        write_json(destination / "manifest.json", summary)
        print(name, json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot-documents", type=int, default=8)
    args = parser.parse_args()
    build(args.upstream, args.out, args.pilot_documents)


if __name__ == "__main__":
    main()
