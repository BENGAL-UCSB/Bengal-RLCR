"""Gated universal self-consistency (USC, Chen et al. 2023) baseline.

Same gate as ReCCon: only the divergent statements (spread above the config's
spread) go to the judge model, once each; every other statement keeps the
chain mean. The model sees the chains' final answers (shuffled, unlabelled)
and, with USC's prompt, picks the most consistent one; the statement's score
is that chain's p_true. A reply without a parsable choice keeps the chain mean.

Reads : <run>/<ds>/chains.json (stage 1)
Writes: <run>/<ds>/usc.json   {statement: {"pick", "p_true", "parsed"}}

    python baselines/usc_gated.py hover --run runs/myrun
"""
import argparse, importlib.util, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from reccon import config, io, sampling
from reccon.llm import endpoint_client, stream_complete
from reccon.stage_meter import meter

_spec = importlib.util.spec_from_file_location("evaluate", os.path.join(config.REPO, "eval", "evaluate.py"))
EV = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(EV)

USC = ("I have generated the following responses to the question: Is the following statement true or false?\n"
       "Statement: {R}\n\n{responses}\n\nEvaluate these responses.\n"
       "Select the most consistent response based on majority consensus.\n"
       'Start your answer with "The most consistent response is Response X" (without quotes).')
_PICK = re.compile(r"most consistent response is Response\s*(\d)", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--run", required=True)
    a, cfg = config.setup(ap, "baselines")
    s = a.usc
    d = os.path.join(a.run, a.ds)
    ep = cfg["endpoints"]["judge"]
    model, client = ep["model"], endpoint_client(ep, timeout=1800)
    tr = [t for t in io.load(io.path(d, "chains"))
          if t.get("gold") is not None and all((t["chains"].get(v) or {}).get("p_true") is not None for v in EV.VS)]
    ps = {t["statement"]: {v: float(t["chains"][v]["p_true"]) for v in EV.VS} for t in tr}
    mean = {k: float(np.mean(list(p.values()))) for k, p in ps.items()}
    divergent = {k for k, p in ps.items() if max(p.values()) - min(p.values()) > cfg["spread"]}
    out_path = os.path.join(d, "usc.json")
    done = io.load(out_path, {})

    def one(t):
        st, p = t["statement"], ps[t["statement"]]
        order = list(EV.VS); random.Random(st).shuffle(order)
        resp = "\n\n".join(f"Response {i}: {(t['chains'][v].get('raw') or '').strip()}" for i, v in enumerate(order))
        err = ""
        for i in range(s["max_retries"] + 1):
            try:
                txt = stream_complete(client, model, [{"role": "user", "content": USC.format(R=st.strip(), responses=resp)}],
                                      max_tokens=s["max_tokens"], **sampling.kwargs(model, thinking=True))
                m = _PICK.search(txt)
                if m and int(m.group(1)) < len(order):
                    v = order[int(m.group(1))]
                    return {"pick": v, "p_true": p[v], "parsed": True}
                return {"pick": None, "p_true": mean[st], "parsed": False, "tail": txt[-300:]}
            except Exception as e:
                err = str(e)[:200]
                time.sleep(min(40, 2 ** (i + 1)))
        return {"pick": None, "p_true": mean[st], "parsed": False, "error": err}

    todo = [t for t in tr if t["statement"] in divergent and t["statement"] not in done]
    print(f"[usc] {a.ds}: {len(todo)} divergent statements to judge")
    lock = threading.Lock()
    with meter(d, "usc"):
        with ThreadPoolExecutor(s["max_workers"]) as ex:
            futs = {ex.submit(one, t): t["statement"] for t in todo}
            for f in as_completed(futs):
                with lock:
                    done[futs[f]] = f.result()
                    io.atomic_dump(done, out_path)
    io.atomic_dump(done, out_path)
    g = np.array([bool(t["gold"]) for t in tr])
    base = np.array([mean[t["statement"]] for t in tr])
    usc = np.array([done[t["statement"]]["p_true"] if t["statement"] in done else mean[t["statement"]] for t in tr])
    sp = np.array([t["statement"] in divergent for t in tr])
    for name, m in (("full", np.ones(len(tr), bool)), ("divergent", sp)):
        print(f"[usc] {a.ds} {name:9s} chain mean " + " ".join(f"{x:6.2f}" for x in EV.metrics(base[m], g[m]))
              + " | USC " + " ".join(f"{x:6.2f}" for x in EV.metrics(usc[m], g[m])) + f"   ({'/'.join(EV.METRICS)})")


if __name__ == "__main__":
    main()
