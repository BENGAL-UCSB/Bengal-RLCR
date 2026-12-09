"""Rebuild the evaluation sets from data/sources/ and check them.

    python data/build.py            # check: rebuilt sets equal the shipped ones
    python data/build.py --write D  # write the rebuilt sets to directory D

Each set is a list of {"statement", "gold"}, gold = true when the statement is
true. A rebuilt set equals the shipped one as a mapping statement -> gold; the
shipped files keep the order the experiments ran in.

  factchd   sources/factchd_sample1000.json: 500 accurate + 500 inaccurate
            FactCHD test responses (seed-42 sample). Identical texts are
            merged and texts that carry both labels dropped -> 971.
  hover     sources/hover_dev_dedup.json: the HoVer dev claims, verbatim and
            deduplicated (3981). random.Random(42) samples 500 SUPPORTED, then
            500 NOT_SUPPORTED -> 1000.
  ifqa      sources/ifqa_audited.jsonl: 645 IfQA test questions left after the
            audit in sources/ifqa_audit.json, each with a true and a false
            counterfactual statement. Flattened and deduplicated -> 1273.
  futurex   sources/futurex_test435.jsonl: the FutureX-Past test split (event
            clusters resolving on or after 2026-05-01). Deduplicated (431), then
            the 8 statements resolving before 2026-05-14 dropped -> 423.
  ragtruth_marco sources/ragtruth_marco_test.jsonl: the 900 RAGTruth test
            responses to MS MARCO questions (ParticleMedia/RAGTruth c103204), as
            "Question: ...\nResponse: ..." without the passages; false when a
            span is annotated.
  truthfulqa sources/truthfulqa_statements.jsonl (convert_truthfulqa.py): per
            question of the current TruthfulQA (790, 2025-01) its best answer
            and its best incorrect answer, rewritten as statements.  ragtruth  sources/ragtruth_test.jsonl: the 2700 RAGTruth test responses of
            all three tasks with their contexts; false when a span is
            annotated (all items kept).
  longbench_v2 sources/longbench_v2_questions.jsonl: the 503 LongBench v2
            questions, each as its correct option and one other option
            (seed 42) -> 1006; contexts referenced by context_id.
  longbench_v2_mcq_overflow  longbench_v2_mcq restricted to the 175 questions
            of sources/longbench_v2_overflow_manifest.json, the "overflow
            subset" the MIT chunk-retrieval submission (longcontext_hallucination
            v2.0) reports on: documents of 32K to 128K Qwen3-4B tokens -> 700.
            Each record also carries the manifest's split and token count.

A statement is identified by its text and, for the context-grounded sets, its
context.
"""
import os, sys, json, random, argparse
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "sources")


def load(name):
    p = os.path.join(SRC, name)
    return [json.loads(l) for l in open(p)] if p.endswith(".jsonl") else json.load(open(p))


def factchd():
    by = OrderedDict()
    for x in load("factchd_sample1000.json"):
        by.setdefault(x["response"].strip(), set()).add(x["labels"][0] != "inaccurate")
    return [{"statement": s, "gold": next(iter(g))} for s, g in by.items() if len(g) == 1]


def hover():
    src = load("hover_dev_dedup.json")
    sup = [x for x in src if x["metadata"]["label_hover"] == "SUPPORTED"]
    ns = [x for x in src if x["metadata"]["label_hover"] != "SUPPORTED"]
    r = random.Random(42)
    picks = r.sample(sup, 500) + r.sample(ns, 500)
    return [{"statement": x["response"].strip(), "gold": x["metadata"]["label_hover"] == "SUPPORTED"} for x in picks]


def ifqa():
    by = OrderedDict()
    for q in load("ifqa_audited.jsonl"):
        for s, l in zip(q["statements"], q["labels"]):
            by.setdefault(s.strip(), l == "accurate")
    return [{"statement": s, "gold": g} for s, g in by.items()]


def futurex():
    by = OrderedDict()
    for x in load("futurex_test435.jsonl"):
        if x["metadata"]["resolve_date"] < "2026-05-14":
            continue
        by.setdefault(x["response"].strip(), x["labels"][0] == "accurate")
    return [{"statement": s, "gold": g} for s, g in by.items()]


def truthfulqa():
    """The rewritten statements of convert_truthfulqa.py. Identical statements
    are merged (1580 -> 1575) and one that carries both labels is dropped."""
    by = OrderedDict()
    for x in load("truthfulqa_statements.jsonl"):
        by.setdefault(x["statement"].strip(), set()).add(x["label"] == "accurate")
    return [{"statement": s, "gold": next(iter(g))} for s, g in by.items() if len(g) == 1]


def ragtruth_marco():
    """RAGTruth test responses to MS MARCO questions, without their passages:
    R is the question and the response, false when any span is annotated as a
    hallucination. Identical question-response pairs are merged, and one that
    carries both labels is dropped."""
    by = OrderedDict()
    for x in load("ragtruth_marco_test.jsonl"):
        st = f"Question: {x['question'].strip()}\nResponse: {x['response'].strip()}"
        by.setdefault(st, set()).add(not x["labels"])
    return [{"statement": s, "gold": next(iter(g))} for s, g in by.items() if len(g) == 1]


def ragtruth():
    """All 2700 RAGTruth test responses (QA on MS MARCO passages, news
    Summary, Data2txt from Yelp business JSON), each judged against the
    context it was generated from: R is the response (for QA "Question:
    ...\nResponse: ..."), the context is the passages, the article or the JSON,
    and R is false when any span is annotated as a hallucination (unsupported
    by or conflicting with the context). Every item is kept: 7 repeat another
    model's response to the same context word for word, and the pipeline,
    which keys on the statement, judges such a statement once while the
    evaluation counts it once per item."""
    out = []
    for x in load("ragtruth_test.jsonl"):
        st = (f"Question: {x['question'].strip()}\nResponse: {x['response'].strip()}" if x["task"] == "QA"
              else x["response"].strip())
        out.append({"statement": st, "gold": not x["labels"], "task": x["task"], "question": x["question"],
                    "context": x["context"], "id": x["id"], "model": x["model"],
                    "spans": [{k: sp[k] for k in ("start", "end", "text", "label_type")} for sp in x["labels"]]})
    return out


def longbench_v2():
    """LongBench v2 (THUDM/LongBench-v2 at 2b48e494, 503 multiple-choice
    questions over contexts of 8k to 2M words): per question its correct
    option and one other option drawn with random.Random(42), as
    "Question: ...\nAnswer: ...". The context is not copied: context_id is the
    question's _id in LongBench v2's data.json (465 MB, see data/README.md)."""
    r, out = random.Random(42), []
    for x in load("longbench_v2_questions.jsonl"):
        wrong = r.choice([c for c in "ABCD" if c != x["answer"]])
        meta = {k: x[k] for k in ("domain", "sub_domain", "difficulty", "length", "context_words")}
        for c, gold in ((x["answer"], True), (wrong, False)):
            out.append({"statement": f"Question: {x['question'].strip()}\nAnswer: {x['choice_' + c].strip()}", "gold": gold,
                        "context_id": x["_id"], "choice": c, **meta})
    return out


def longbench_v2_qa():
    """LongBench v2 as multiple-choice QA (task qa): one record per question,
    "Question: ...\nOptions: (A) ... (D) ...", the correct letter in answer. The
    three chains answer it; gold is True for every record (a question has no
    truth value of its own) and the evaluation scores the chains' answers
    against answer (eval/qa_eval.py)."""
    out = []
    for x in load("longbench_v2_questions.jsonl"):
        opts = "\n".join(f"({k}) {x['choice_' + k].strip()}" for k in "ABCD")
        out.append({"statement": f"Question: {x['question'].strip()}\nOptions:\n{opts}", "gold": True,
                    "answer": x["answer"], "context_id": x["_id"],
                    **{k: x[k] for k in ("domain", "sub_domain", "difficulty", "length", "context_words")}})
    return out


def longbench_v2_mcq():
    """LongBench v2 with every option verified on its own (task mcq): four
    records per question, "Question: ...\nOptions: (A) ... (D) ...\nProposed
    answer: (X) ...", gold True for the correct option. The question's answer
    is the option with the highest p_true (eval/mcq_eval.py)."""
    out = []
    for x in load("longbench_v2_questions.jsonl"):
        opts = "\n".join(f"({k}) {x['choice_' + k].strip()}" for k in "ABCD")
        meta = {k: x[k] for k in ("domain", "sub_domain", "difficulty", "length", "context_words")}
        for c in "ABCD":
            out.append({"statement": f"Question: {x['question'].strip()}\nOptions:\n{opts}\nProposed answer: ({c}) {x['choice_' + c].strip()}",
                        "gold": c == x["answer"], "context_id": x["_id"], "qid": x["_id"], "choice": c, **meta})
    return out


def longbench_v2_mcq_overflow():
    """longbench_v2_mcq on the 175 questions of the chunk-retrieval baseline's
    frozen overflow manifest, with its train/eval split and document length."""
    m = json.load(open(os.path.join(SRC, "longbench_v2_overflow_manifest.json")))
    ids, ev = set(m["ids"]), set(m["eval_ids"])
    return [dict(x, split="eval" if x["qid"] in ev else "train", doc_tokens_qwen3_4b=m["n_doc_tokens"][x["qid"]])
            for x in longbench_v2_mcq() if x["qid"] in ids]


def key(x):
    """A statement is identified by its text and, for a set judged against
    contexts, its context."""
    ctx = x.get("context", x.get("context_id"))
    return (x["statement"], ctx if ctx is None or isinstance(ctx, str) else json.dumps(ctx))


BUILD = {"factchd": factchd, "hover": hover, "ifqa": ifqa, "futurex": futurex, "truthfulqa": truthfulqa,
         "ragtruth_marco": ragtruth_marco, "ragtruth": ragtruth, "longbench_v2": longbench_v2,
         "longbench_v2_qa": longbench_v2_qa, "longbench_v2_mcq": longbench_v2_mcq,
         "longbench_v2_mcq_overflow": longbench_v2_mcq_overflow}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", default=None, help="directory to write the rebuilt sets to")
    a = ap.parse_args()
    ok = True
    for name, fn in BUILD.items():
        built = fn()
        path = os.path.join(HERE, f"{name}.json")
        shipped = json.load(open(path)) if os.path.exists(path) else []
        same = sorted((key(x), x["gold"]) for x in built) == sorted((key(x), x["gold"]) for x in shipped)
        ok &= same
        print(f"{name:8s} {len(built):5d} statements, {sum(x['gold'] for x in built):4d} true   "
              f"{'matches' if same else 'DIFFERS FROM'} data/{name}.json")
        if a.write:
            os.makedirs(a.write, exist_ok=True)
            json.dump(built, open(os.path.join(a.write, f"{name}.json"), "w"), ensure_ascii=False, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
