"""Direct-ask baseline: the judge model scores R from its own knowledge, with
no tools and no evidence, once per seed in baselines.direct_ask.seeds.

The prompt is the chain prompt's no-tool twin (reccon/prompts/chains.py
NOSEARCH), with the same visible-rationale contract and final
{"p_true": 0.XX} line; a reply whose score does not parse is asked for its
final answer again, up to format_retries times, and a statement that still
has none is recorded as failed, never scored 0.5.

Reads : <run>/<ds>/statements.json (stage 1)
Writes: <run>/<ds>/direct_ask_s<seed>.json   {statement: {"p_true", "ok", "raw", "attempts", ...}}

    python baselines/direct_ask.py hover --run runs/myrun
"""
import argparse, importlib.util, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from reccon import config, io, sampling
from reccon.llm import endpoint_client, stream_chat
from reccon.prompts import chains as P
from reccon.stage_meter import meter

_spec = importlib.util.spec_from_file_location("stage1", os.path.join(config.REPO, "stages", "1_chains.py"))
S1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S1)
_spec = importlib.util.spec_from_file_location("evaluate", os.path.join(config.REPO, "eval", "evaluate.py"))
EV = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(EV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    a, cfg = config.setup(ap, "baselines")
    s = a.direct_ask
    task = config.task_of(cfg, a.ds)
    d = os.path.join(a.run, a.ds)
    ep = cfg["endpoints"]["judge"]
    model, client = ep["model"], endpoint_client(ep, timeout=1800)
    statements = io.load(io.path(d, "statements"))

    def one(stmt, seed):
        messages = [{"role": "user", "content": P.NOSEARCH[task].format(stmt=stmt) + P.VISIBLE_RATIONALE}]
        attempts = []
        for attempt in range(s["format_retries"] + 1):
            msg = None
            for i in range(s["max_retries"] + 1):
                try:
                    msg = stream_chat(client, model, messages, max_tokens=s["max_tokens"], seed=seed,
                                      **sampling.kwargs(model, thinking=True))
                    break
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    time.sleep(min(40, 2 ** (i + 1)))
            if msg is None:
                return {"p_true": None, "ok": False, "error": err, "attempts": attempts}
            p, ok = S1.parse_ptrue(msg.content)
            attempts.append({"raw": msg.content, "reasoning": msg.reasoning, "finish_reason": msg.finish_reason, "ok": ok})
            if ok:
                return {"p_true": p, "ok": True, "raw": msg.content, "attempts": attempts}
            messages += [{"role": "assistant", "content": msg.content or "(pending)"},
                         {"role": "user", "content": P.FINAL_ANSWER}]
        return {"p_true": None, "ok": False, "error": "parse_fail", "attempts": attempts}

    for seed in s["seeds"]:
        out_path = os.path.join(d, f"direct_ask_s{seed}.json")
        done = io.load(out_path, {})
        todo = [r["statement"] for r in statements if not (done.get(r["statement"]) or {}).get("ok")]
        print(f"[direct_ask] {a.ds} seed {seed}: {len(todo)} statements to ask")
        lock = threading.Lock()
        with meter(d, f"direct_ask_s{seed}"):
            with ThreadPoolExecutor(max_workers=s["max_workers"]) as ex:
                futs = {ex.submit(one, st, seed): st for st in todo}
                for f in as_completed(futs):
                    with lock:
                        done[futs[f]] = f.result()
                        io.atomic_dump(done, out_path)
        io.atomic_dump(done, out_path)
        rows = [(done[r["statement"]]["p_true"], r["gold"]) for r in statements if (done.get(r["statement"]) or {}).get("ok")]
        p, g = np.array([x for x, _ in rows]), np.array([y for _, y in rows])
        print(f"[direct_ask] {a.ds} seed {seed}: {len(rows)}/{len(statements)} answered; "
              + "  ".join(f"{k} {v:.2f}" for k, v in zip(EV.METRICS, EV.metrics(p, g))))


if __name__ == "__main__":
    main()
