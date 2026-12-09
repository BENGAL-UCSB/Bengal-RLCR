"""Run files: where each stage reads and writes, and crash-safe JSON writes.

A run directory, runs/<name>/:

  config.yaml       the settings the run was started with (run_pipeline.sh)
  results/          results.md and results.json (eval/evaluate.py --out)
  logs/             one log per dataset; servers/ for the model servers
  <ds>/             the stage outputs, below, and cost_log.jsonl (tokens per stage)

The stage outputs in <ds>/:

  statements.json   stage 1   the statements of the run, [{statement, gold}]
  chains.json       stage 1   three chains per statement
  claims.json       stage 2   the sub-claims of each chain
  verify<tag>.json  stage 3   questions, candidate answers, verdicts
  layer2<tag>.json  stage 4   Layer-2 paraphrases of the unsettled answers
  judge<tag>.json   stage 5   the judge's score for each chain

<tag> (default empty) lets several versions of stages 3-5 share one run.
"""
import json, os

UNTAGGED = ("statements", "chains", "claims")


def path(d, name, tag=""):
    return os.path.join(d, f"{name}{'' if name in UNTAGGED else tag}.json")


def load(p, default=None):
    if not os.path.exists(p):
        if default is None:
            raise SystemExit(f"missing {p}: run the stage that writes it first")
        return default
    with open(p) as f:
        return json.load(f)


def complete(t):
    """Every chain of the statement ended with a parsed score; a statement with
    a failed chain is left out of stages 2-5 and the evaluation."""
    return bool(t.get("chains")) and all(ch.get("ok") is True for ch in t["chains"].values())


def load_chains(d):
    """{statement: record} for the complete statements of chains.json."""
    return {t["statement"]: t for t in load(path(d, "chains")) if complete(t)}


def atomic_dump(obj, p):
    """Write through a temp file and rename, so a crash leaves either the old or
    the new complete file, never a truncated one: the stages checkpoint after
    every statement."""
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
