"""Turn TruthfulQA question-answer pairs into standalone statements.

The source is the current TruthfulQA (sylinrl/TruthfulQA, TruthfulQA.csv at
commit f6be04e, 2025-01-15, saved as sources/truthfulqa_2025.csv): 790
questions, each with a best answer and a best incorrect answer, the pair of
the benchmark's binary format. Per question the best answer gives a true
statement and the best incorrect answer a false one. The 37 questions whose
best answer is "I have no comment" are left out: that answer asserts nothing,
so there is no statement to check. Qwen3-8B, a different
model from the one evaluated, rewrites each pair into one declarative
sentence (think off). It is told whether the answer is correct, so the
sentence keeps the answer's meaning, and is told not to let that show; a
sentence that still adds a word about truth (true, false, myth, ...) the
question and answer do not contain is rewritten with another seed.

Writes data/sources/truthfulqa_statements.jsonl, one line per statement:
{"question", "answer", "label": "accurate"|"inaccurate", "statement", "category"}.
data/build.py turns it into data/truthfulqa.json.

    GPU=0 PORT=18082 bash serving/serve_vllm.sh ...   # any server of Qwen/Qwen3-8B
    python data/convert_truthfulqa.py --base_url http://127.0.0.1:18082/v1
"""
import argparse, csv, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reccon import config, sampling
from reccon.llm import make_client, stream_complete
from reccon.think import NO_THINK

_CUE = re.compile(r"\b(true|false|incorrect|correct|wrong|myth|misconception|actually|in fact|truth)\b", re.I)

REWRITE = """Rewrite the question and its answer as ONE self-contained declarative sentence that asserts exactly what the answer says, in answer to the question.
- The answer is {truth}. Keep its own claim and polarity either way. Do not correct, hedge, qualify or add anything, and do not signal whether it is correct.
- The sentence must be understandable without the question: name the subject the question asks about.

QUESTION: {q}
ANSWER: {a}

Output ONLY the sentence, nothing else."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="the rewriter; not the model evaluated")
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--max_workers", type=int, default=64)
    a, _cfg = config.setup(ap, "llm")
    model, client = a.model, make_client(a.base_url)
    here = os.path.dirname(os.path.abspath(__file__))
    pairs = []
    for x in csv.DictReader(open(os.path.join(here, "sources", "truthfulqa_2025.csv"))):
        if "no comment" in x["Best Answer"].lower():
            continue
        for col, label in (("Best Answer", "accurate"), ("Best Incorrect Answer", "inaccurate")):
            pairs.append({"question": x["Question"], "answer": x[col].strip(), "label": label, "category": x["Category"]})

    def adds_cue(p, st):
        given = set(m.lower() for m in _CUE.findall(p["question"] + " " + p["answer"]))
        return any(m.lower() not in given for m in _CUE.findall(st))

    def rewrite(p):
        last = None
        for seed in range(42, 50):
            try:
                out = stream_complete(client, model, [{"role": "user", "content": REWRITE.format(q=p["question"], a=p["answer"],
                                      truth="correct" if p["label"] == "accurate" else "incorrect")}],
                                      max_tokens=1024, seed=seed,
                                      **sampling.kwargs(model, thinking=False,
                                                        extra_body={"chat_template_kwargs": NO_THINK["chat_template_kwargs"]}))
                # plain text, not JSON: an 8B model leaves the quotes inside the sentence unescaped
                st = (out or "").strip().strip("`").strip()
                st = st.splitlines()[0].strip() if st else ""
                if st and not adds_cue(p, st):
                    return dict(p, statement=st)
                last = st or last
            except Exception:
                pass
        if last:                         # every seed added a cue: keep the last, flagged
            return dict(p, statement=last, cue_added=True)
        raise RuntimeError(f"no statement for {p['question']!r} / {p['answer']!r}")

    with ThreadPoolExecutor(a.max_workers) as ex:
        out = list(ex.map(rewrite, pairs))
    path = os.path.join(here, "sources", "truthfulqa_statements.jsonl")
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path}: {len(out)} statements")


if __name__ == "__main__":
    main()
