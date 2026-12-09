"""Retrieval over the contexts a context-grounded set gives its statements
(search.backend), built like the Wikipedia retrieval of serving/bm25/server.py:
one context is one page, a search picks a page and returns the best passages
inside it.

  context_all   pick the page: BM25 over whole contexts (a query that contains
                a page's title prefers that page, as pick_page does), then
                re-rank the page's passages
  context_own   the page is the statement's own context; only the re-rank
  context_full  no retrieval: the statement's own context is given whole in
                the prompt of the chains and the verifier (document()), and
                Layer 2's evidence is the whole context

The passages of a page are its paragraphs, whatever their length: blocks
between blank lines. A page with no blank line (a RAGTruth article, a LongBench
dialogue or JSON record list) is cut into windows of consecutive lines of about
search.line_window_chars characters, so a record stays with its neighbours (a
many-shot example with its answer line); 0 gives one passage per line, the
behaviour of the runs before this setting. A RAGTruth QA passage is one paragraph, the
business JSON one per field and per review. Only a paragraph too long for the
model's context (above max_paragraph_chars; none in RAGTruth, under 1% of
LongBench v2's) is split further, at line breaks, then sentence ends, then
hard; nothing is cut off. The re-rank is the server's bm25_rank: plain BM25
over the page's passages with the same light stemming, returning topk passages
(all of them when the page has fewer) in page order.

attach(run_dir) takes the run's statements (<run_dir>/statements.json) and finds
each one's context in data/<ds>.json, whose records carry it or a context_id
(LongBench v2: the question's _id in search.longbench_contexts).

    search(query, topk, scope) -> [{"title", "text"}, ...]

scope is the statement R being judged; context_own needs it, context_all
ignores it.
"""
import json
import math
import os
import re
import threading
from collections import Counter, OrderedDict

import numpy as np
from scipy import sparse

_SETTINGS = {"backend": "wiki", "max_paragraph_chars": 12000, "line_window_chars": 0, "context_result_chars": 30000, "longbench_contexts": "",
             "full_context_chars": 110000,
             "bm25_k1": 1.2, "bm25_b": 0.75}
_STATE = {"key_of": {}, "pages": {}, "level1": None, "passages": OrderedDict()}
_lock = threading.Lock()
_tok = re.compile(r"[A-Za-z0-9]+")
_split = re.compile(r"\n(?==+ )|\n\s*\n")            # paragraphs: headings and blank lines
_line = re.compile(r"\n+")
_sentence = re.compile(r"(?<=[.!?])\s+")
_PASSAGE = re.compile(r"(?:^|\n)\s*passage \d+\s*:", re.I)
CACHE = 256              # pages whose passages are kept tokenized


def configure(**settings):
    _SETTINGS.update({k: v for k, v in settings.items() if k in _SETTINGS})


def active():
    return _SETTINGS["backend"] in ("context_all", "context_own", "context_full")


def full():
    """The context is given whole, with no search tool."""
    return _SETTINGS["backend"] == "context_full"


def _stem(w):
    for suf in ("ies", "ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[:-len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokens(s):
    return [_stem(w) for w in _tok.findall(s.lower())]


# ---- pages and their passages ----

def _page(rec, longbench):
    """(title, paragraphs) of one statement's context."""
    if "context_id" in rec:
        return "Document", _paragraphs(longbench[rec["context_id"]])
    ctx = rec.get("context")
    if isinstance(ctx, str) and ctx.lstrip().startswith("{"):
        try:
            ctx = json.loads(ctx)
        except json.JSONDecodeError:
            pass
    if isinstance(ctx, dict):                       # RAGTruth Data2txt: field by field, review by review
        parts = []
        for k, v in ctx.items():
            if isinstance(v, list):
                parts += [f"{k}: {json.dumps(x, ensure_ascii=False)}" for x in v]
            else:
                parts.append(f"{k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v}")
        return str(ctx.get("name") or "Structured data"), parts
    if isinstance(ctx, list):
        return "Passages", [f"Passage {i}: {p}" for i, p in enumerate(ctx, 1)]
    text = str(ctx or "")
    parts = [p.strip() for p in _PASSAGE.split(text) if p.strip()]
    if len(parts) > 1:                              # RAGTruth QA: "passage 1:... passage 2:..." in one string
        return "Passages", [f"Passage {i}: {p}" for i, p in enumerate(parts, 1)]
    return "Document", _paragraphs(text)


def _paragraphs(text):
    ps = [b.strip() for b in _split.split(text) if b.strip()]
    if len(ps) <= 1:                                # no blank line: windows of lines
        ps = _windows([b.strip() for b in _line.split(text) if b.strip()], _SETTINGS["line_window_chars"])
    return ps or [text]


def _windows(lines, n):
    """Consecutive lines joined until a window reaches n characters (0: one line each)."""
    if not n:
        return lines
    out, cur, size = [], [], 0
    for line in lines:
        cur.append(line)
        size += len(line) + 1
        if size >= n:
            out.append("\n".join(cur))
            cur, size = [], 0
    if cur:
        out.append("\n".join(cur))
    return out


def _capped(part):
    """A paragraph, or the pieces of one too long for the model's context:
    split at line breaks, then sentence ends, then hard; nothing is dropped."""
    cap = _SETTINGS["max_paragraph_chars"]
    part = part.strip()
    if len(part) <= cap:
        return [part]
    out, cur = [], ""
    for s in (x for line in _line.split(part) for x in _sentence.split(line) if x.strip()):
        while len(s) > cap:                         # a single sentence longer than the cap
            if cur:
                out.append(cur); cur = ""
            out.append(s[:cap]); s = s[cap:]
        if cur and len(cur) + 1 + len(s) > cap:
            out.append(cur); cur = ""
        cur = f"{cur}\n{s}".strip()
    if cur:
        out.append(cur)
    return out


def _passages(key):
    """The page's passages and their tokens (cached)."""
    with _lock:
        if key in _STATE["passages"]:
            _STATE["passages"].move_to_end(key)
            return _STATE["passages"][key]
    title, parts = _STATE["pages"][key]
    ps = [p for part in parts for p in _capped(part)] or [""]
    entry = (title, ps, [tokens(p) for p in ps])
    with _lock:
        _STATE["passages"][key] = entry
        while len(_STATE["passages"]) > CACHE:
            _STATE["passages"].popitem(last=False)
    return entry


def bm25_rank(query, ps, toks, k):
    """serving/bm25/server.py's in-page re-rank: the k best passages in page order."""
    q = tokens(query)
    if not ps or not q:
        return ps[:k]
    k1, b = _SETTINGS["bm25_k1"], _SETTINGS["bm25_b"]
    n = len(toks)
    avgdl = sum(len(d) for d in toks) / max(n, 1)
    df = Counter(t for d in toks for t in set(d))
    scores = []
    for i, d in enumerate(toks):
        tf, dl, s = Counter(d), len(d), 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / max(avgdl, 1)))
        scores.append((s, i))
    scores.sort(key=lambda si: (-si[0], si[1]))
    return [ps[i] for i in sorted(i for _, i in scores[:k])]


# ---- the first level: picking the page ----

class PageIndex:
    """BM25 over whole pages (sparse), for context_all's page choice."""

    def __init__(self, keys):
        self.keys = keys
        vocab, rows, cols, vals, lens = {}, [], [], [], []
        for i, key in enumerate(keys):
            title, parts = _STATE["pages"][key]
            tf = Counter(tokens(title + " " + " ".join(parts)))
            lens.append(sum(tf.values()))
            for t, c in tf.items():
                rows.append(i); cols.append(vocab.setdefault(t, len(vocab))); vals.append(c)
        self.vocab, n = vocab, len(keys)
        tf = sparse.coo_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(n, max(1, len(vocab))))
        df = np.bincount(np.asarray(cols, np.int64), minlength=tf.shape[1])
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        lens = np.asarray(lens, np.float32)
        k1, b = _SETTINGS["bm25_k1"], _SETTINGS["bm25_b"]
        norm = k1 * (1 - b + b * lens / max(1e-9, lens.mean()))
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.w = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        self.titles = [" ".join(_tok.findall(_STATE["pages"][k][0].lower())) for k in keys]

    def pick(self, query, cand=100):
        """The page for a query: among the cand best, the one whose full title
        the query contains (longest first), else the best (server's pick_page)."""
        ids = [self.vocab[t] for t in set(tokens(query)) if t in self.vocab]
        if not ids:
            return None
        scores = np.asarray(self.w[:, ids] @ self.idf[ids]).ravel()
        k = min(cand, int((scores > 0).sum()))
        if k == 0:
            return None
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        q = " ".join(_tok.findall(query.lower()))
        generic = {"document", "passages", "structured data"}
        titled = [(len(self.titles[i]), i) for i in top if self.titles[i] and self.titles[i] not in generic
                  and self.titles[i] in q]
        return self.keys[max(titled)[1] if titled else top[0]]


def _level1():
    with _lock:
        if _STATE["level1"] is None:
            _STATE["level1"] = PageIndex(list(_STATE["pages"]))
        return _STATE["level1"]


# ---- attaching a run, searching ----

def _key(rec):
    if "context_id" in rec:
        return rec["context_id"]
    c = rec.get("context")
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False, sort_keys=True)


def attach(run_dir):
    """Read the statements of a run's dataset and their contexts."""
    path = os.path.join(run_dir, "statements.json")
    if not active() or not os.path.exists(path):      # stage 1 attaches once it has written it
        return
    ds = os.path.basename(os.path.normpath(run_dir))
    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", f"{ds}.json")
    run_rows = json.load(open(path))
    if run_rows and all("context" in row for row in run_rows):
        recs = run_rows
    else:
        full = {r["statement"].strip(): r for r in json.load(open(data))}
        recs = [full[r["statement"].strip()] for r in run_rows if r["statement"].strip() in full]
    if not any("context" in r or "context_id" in r for r in recs):
        raise SystemExit(f"search.backend {_SETTINGS['backend']}: data/{ds}.json gives its statements no context")
    longbench = {}
    if any("context_id" in r for r in recs):
        lb = _SETTINGS["longbench_contexts"]
        if not lb or not os.path.exists(lb):
            raise SystemExit(f"search.longbench_contexts must point to LongBench v2's data.json (got {lb!r})")
        want = {r["context_id"] for r in recs if "context_id" in r}
        longbench = {x["_id"]: x["context"] for x in json.load(open(lb)) if x["_id"] in want}
    key_of, pages = {}, {}
    for r in recs:
        key = _key(r)
        key_of[r["statement"].strip()] = key
        if key not in pages:
            pages[key] = _page(r, longbench)
    _STATE.update(key_of=key_of, pages=pages, level1=None, passages=OrderedDict())


def search(query, topk, scope=None):
    if _SETTINGS["backend"] == "context_all":
        key = _level1().pick(query)
        if key is None:
            return []
    else:
        key = _STATE["key_of"].get((scope or "").strip())
        if key is None:
            raise KeyError(f"no context for statement {str(scope)[:80]!r}")
    title, ps, toks = _passages(key)
    if full():                                       # the whole context, in page order
        return [{"title": title, "text": p} for p in ps]
    return [{"title": title, "text": p} for p in bm25_rank(query, ps, toks, topk)]


def full_chars():
    return _SETTINGS["full_context_chars"]


def longest_chars():
    """The length of the longest context attached, in characters."""
    return max((sum(len(p) for p in parts) for _, parts in _STATE["pages"].values()), default=0)


_TOK = {}


def _tokenizer(name):
    with _lock:
        if name not in _TOK:
            from transformers import AutoTokenizer
            _TOK[name] = AutoTokenizer.from_pretrained(name)
        return _TOK[name]


def document(scope, cap=None, max_tokens=None, tokenizer=None):
    """The statement's own context, whole, as the prompt shows it under context_full.
    With max_tokens and a tokenizer, a longer context keeps its first and last
    max_tokens/2 tokens, LongBench v2's own truncation (pred.py:
    input_ids[:max_len//2] + input_ids[-max_len//2:]); otherwise the head and tail
    halves of cap characters (default search.full_context_chars, 0 = no cap)."""
    key = _STATE["key_of"].get((scope or "").strip())
    if key is None:
        raise KeyError(f"no context for statement {str(scope)[:80]!r}")
    title, ps, _ = _passages(key)
    text = "\n\n".join(ps) if title in ("Document", "Passages") else f"{title}\n\n" + "\n\n".join(ps)
    if max_tokens and tokenizer:
        tok = _tokenizer(tokenizer)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) > max_tokens:
            h = max_tokens // 2
            text = (tok.decode(ids[:h]) + "\n\n[... the middle of the document is omitted ...]\n\n"
                    + tok.decode(ids[-h:]))
        return text
    cap = cap or _SETTINGS["full_context_chars"]
    if cap and len(text) > cap:                       # LongBench's rule: keep the head and the tail
        text = text[:cap // 2] + "\n\n[... the middle of the document is omitted ...]\n\n" + text[-(cap // 2):]
    return text


def result_chars():
    return _SETTINGS["context_result_chars"]


def corpus_name():
    """How the prompts name the corpus the tool searches."""
    return {"context_all": "the documents of this benchmark (every context given for its statements)",
            "context_own": "the documents given for this statement",
            "context_full": "the documents given for this statement"}.get(_SETTINGS["backend"], "Wikipedia")
