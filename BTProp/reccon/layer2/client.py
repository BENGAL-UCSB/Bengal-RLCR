"""Layer-2 client: expands one statement H into paraphrases and scores them.

    Layer2Client(judge_ep, gen_ep, s).calibrate(H) ->
        {"statement", "evidence", "variants": [{"statement", "relation", "truthfulness"}], "gen_attempts"}

  1. paraphrase  n_paraphrases paraphrases of H from the RL generator
                 (RyanFoxW/btprop-rl-w26-qwen3-8b, its own sampling: temperature
                 gen_temperature, as it was trained), its budget raised once
                 when it runs out
  2. retrieve    BM25 evidence for H and for each paraphrase, interleaved by
                 rank into one block of evidence_chars
  3. label       the relation of each paraphrase to H (synonym / support /
                 contradict / unrelated), by the judge
  4. score       each paraphrase's truthfulness against that evidence, by the judge

H itself is not scored here: its prior is the verifier's truthfulness b(a),
and answer_scores.py combines prior and paraphrases with layer2/hmm.py.
s is the layer2 section of the config.
"""
import hashlib
import json
import re
import threading
import time

from reccon import context_search, sampling, think, wiki_search
from reccon.llm import endpoint_client, stream_chat
from reccon.prompts import layer2 as P

_JSON_RE = re.compile(r"\{[\s\S]*\}")
RELATIONS = ("synonym", "support", "contradict", "unrelated")


def strip_to_json(text):
    """The JSON value of a reply: the text after </think> first, then the whole
    text; a top-level list is kept, stray backslashes are escaped."""
    if not text:
        return None
    cands = ([text.rsplit("</think>", 1)[-1]] if "</think>" in text else []) + [text]
    for cand in cands:
        cand = re.sub(r"```(?:json)?", "", cand)
        clean = cand.strip()
        for blob in (clean, re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', clean)):
            try:
                value = json.loads(blob)
                if isinstance(value, (dict, list)):
                    return value
            except (ValueError, TypeError):
                pass
        m = _JSON_RE.search(cand)
        if not m:
            continue
        for blob in (m.group(), re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', m.group())):
            try:
                return json.loads(blob)
            except Exception:
                pass
    return None


def evidence_block(hit_lists, cap):
    """One evidence block from several ranked hit lists, interleaved by rank so
    that every query's top hit survives the cut at `cap`; duplicate chunks are
    dropped on their text."""
    seen, blocks = set(), []
    lists = [hl or [] for hl in hit_lists]
    for rank in range(max((len(hl) for hl in lists), default=0)):
        for hl in lists:
            if rank >= len(hl):
                continue
            h = hl[rank]
            txt = h.get("contents") or h.get("text") or ""
            key = hashlib.md5(txt.encode("utf-8", "ignore")).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            blocks.append(f"[{h.get('title') or h.get('docid') or ''}] {txt}".strip())
    return ("\n\n".join(blocks))[:cap] if blocks else "(no evidence retrieved)"


class Layer2Client:
    def __init__(self, judge_ep, gen_ep, s):
        self.s = s
        self.judge = endpoint_client(judge_ep, timeout=s["timeout"])
        self.judge_model = judge_ep["model"]
        self.gen = endpoint_client(gen_ep, timeout=s["timeout"])
        self.gen_model = gen_ep["model"]
        self._tls = threading.local()   # the generator calls of this thread's last calibrate()
        self.n_retrievals = 0            # BM25 queries, for the stage's cost log
        self._count = threading.Lock()

    def _chat(self, client, model, messages, max_tokens, **kw):
        """Transport retries on the same request."""
        for attempt in range(self.s["transport_retries"] + 1):
            try:
                return stream_chat(client, model, messages, max_tokens=max_tokens, **kw)
            except Exception:
                if attempt == self.s["transport_retries"]:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))

    def _judge_json(self, prompt):
        """A judge call on the think ladder (reccon/think.py), parsed as JSON."""
        for budget, body in think.ladder(self.s["judge_max_tokens"]):
            out = self._chat(self.judge, self.judge_model, [{"role": "user", "content": prompt}],
                             max_tokens=budget, seed=self.s["seed"],
                             **sampling.kwargs(self.judge_model, thinking=body is None,
                                               extra_body=body and {"chat_template_kwargs": body["chat_template_kwargs"]}))
            o = strip_to_json(out.content or "")
            if o is not None:
                return o
        return None

    def paraphrases(self, statement):
        n = self.s["n_paraphrases"]
        word = "ONE PARAPHRASE" if n == 1 else f"{'TWO' if n == 2 else str(n)} DIFFERENT PARAPHRASES"
        tpl = P.PARAPHRASE.replace("<<NWORD>>", word)
        if n > 1:
            tpl = tpl.replace("✅ DO reword genuinely",
                              "✅ DO make the paraphrases differ from EACH OTHER, not just from H.\n"
                              "✅ DO reword genuinely")
        prompt = tpl.replace("<<STATEMENT>>", statement.strip())
        attempts, o = [], None
        for budget in self.s["gen_budgets"]:
            t0 = time.time()
            out = self._chat(self.gen, self.gen_model, [{"role": "user", "content": prompt}],
                             max_tokens=budget, temperature=self.s["gen_temperature"], seed=self.s["seed"])
            o = strip_to_json(out.content or "") or strip_to_json(out.reasoning or "")
            attempts.append({"budget": budget, "finish_reason": out.finish_reason,
                             "reasoning_chars": len(out.reasoning or ""), "content_chars": len(out.content or ""),
                             "parsed": o is not None, "elapsed_s": round(time.time() - t0, 1)})
            if o is not None or out.finish_reason != "length":
                break
        self._tls.gen_attempts = attempts
        vs = [str(v.get("statement", "")).strip() for v in (o if isinstance(o, dict) else {}).get("variants", [])
              if isinstance(v, dict)]
        return [v for v in vs if v and v != statement.strip()]

    def relations(self, statement, variants):
        block = "\n".join(f"{i+1}. {v}" for i, v in enumerate(variants))
        o = self._judge_json(P.RELATION.replace("<<STATEMENT>>", statement.strip()).replace("<<VARIANTS_BLOCK>>", block))
        # the judge answers {"relations": [...]} or a bare list
        rels = o if isinstance(o, list) else ((o or {}).get("relations", []) or [])
        out = []
        for i in range(len(variants)):
            r = rels[i].get("relation") if i < len(rels) and isinstance(rels[i], dict) else None
            out.append(r if r in RELATIONS else "unrelated")
        return out

    def score(self, text, evidence):
        o = self._judge_json(P.SCORE.replace("<<EVIDENCE_BLOCK>>", evidence)
                             + " " + text.strip() + '\nOutput ONLY JSON {"p_true": 0.XX}:')
        try:
            return float(o["p_true"]) if o and "p_true" in o else None
        except (TypeError, ValueError):
            return None

    def calibrate(self, statement, scope=None):
        self._tls.gen_attempts = None
        vs = self.paraphrases(statement)       # the generator reads H alone
        hit_lists = [wiki_search.retrieve(statement, self.s["retrieval_topk"], scope)]
        for v in vs:
            try:
                hit_lists.append(wiki_search.retrieve(v, self.s["retrieval_topk"], scope))
            except Exception:
                hit_lists.append([])
        with self._count:
            self.n_retrievals += len(hit_lists)
        cap = self.s["evidence_chars"]
        if context_search.full():                   # context_full: the whole context, uncut
            cap = max(cap, context_search.result_chars())
        ev = evidence_block(hit_lists, cap)
        recs = []
        if vs:
            rels = self.relations(statement, vs)
            for v, rel in zip(vs, rels):
                c = self.score(v, ev)
                if c is not None:
                    recs.append({"statement": v, "relation": rel, "truthfulness": c})
        return {"statement": statement, "evidence": ev, "variants": recs,
                "gen_attempts": self._tls.gen_attempts}
