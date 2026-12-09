"""Per-stage cost accounting for the efficiency study.

Every pipeline stage wraps its work in `meter(out_dir, stage)`; on exit the
context manager appends one record to `<out_dir>/cost_log.jsonl`:

    {"stage": "1_chains", "llm_calls": 4211, "prompt_tokens": ...,
     "completion_tokens": ..., "total_tokens": ..., "tool_calls": 3990,
     "wall_s": 812.4, "ts": "..."}

Token counts come from the serve's own usage blocks (see
`reccon.llm.usage_snapshot`), so they are exact rather than estimated —
a stage that runs against a serve which does not report usage records zeros
instead of a guess. Tool calls are supplied by the caller because only the
caller knows what counts as one (a retrieval, not an LLM turn).

Appending rather than overwriting matters: stages are resumable, so a stage
re-run after an interruption adds a second record and the totals stay honest
about what was actually spent.
"""
import json, os, time
from contextlib import contextmanager

from reccon.llm import usage_snapshot


@contextmanager
def meter(out_dir, stage, tool_calls_fn=None):
    """tool_calls_fn: optional zero-arg callable evaluated on exit, returning
    the number of retrieval calls the stage issued."""
    before = usage_snapshot()
    t0 = time.time()
    try:
        yield
    finally:
        after = usage_snapshot()
        rec = {"stage": stage,
               "llm_calls": after["calls"] - before["calls"],
               "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
               "completion_tokens": after["completion_tokens"] - before["completion_tokens"],
               "total_tokens": after["total_tokens"] - before["total_tokens"],
               "tool_calls": (tool_calls_fn() if tool_calls_fn else 0),
               "wall_s": round(time.time() - t0, 1),
               "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "cost_log.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass
        print(f"[meter] {stage}: {rec['llm_calls']} llm calls, "
              f"{rec['total_tokens']:,} tokens "
              f"({rec['prompt_tokens']:,} in / {rec['completion_tokens']:,} out), "
              f"{rec['tool_calls']} tool calls, {rec['wall_s']}s", flush=True)
