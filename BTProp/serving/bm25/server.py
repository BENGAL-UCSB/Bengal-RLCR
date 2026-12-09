"""BM25 page retrieval + in-page passage selection. CPU only, no GPU, no embeddings.

The corpus is whole Wikipedia articles. A search picks the single best-matching
PAGE with Lucene BM25, then re-ranks that page's own paragraphs and returns the
`topk` best ones, so topk=3 means "the 3 most relevant passages of the winning
page". The response is {"result": [[{id, title, text, contents}, ...]]}, one
list per query, which reccon/wiki_search.py reads.

The in-page re-rank is a plain BM25 over the page's own passages (no index, no
model) — a few milliseconds, so it costs nothing next to the Lucene lookup.

Env:
  BM25_INDEX_DIR   Lucene index built by build_index.sh
  BM25_PORT        default 8000
  BM25_PAGE_CAND   pages Lucene returns before pick_page chooses one (default 100).
                   Deep on purpose: a query naming a short article can rank it
                   far down when its terms are common ("1930 in Mandatory
                   Palestine" ranks 97th), and pick_page cannot prefer a title
                   it never sees. Costs ~4ms over a depth of 5 — the Lucene
                   query dominates, fetching the extra docs is nearly free.
  BM25_MAX_CHARS   cap on a single returned passage (default 900)

Run:
  BM25_INDEX_DIR=serving/bm25/data/wiki-2026-bm25 python serving/bm25/server.py
Test:
  curl -s -XPOST 127.0.0.1:8000/retrieve -H 'Content-Type: application/json' \
       -d '{"queries":["1709 in Scotland incumbents"],"topk":3}'
"""
import json
import math
import os
import re
from collections import Counter
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel

INDEX_DIR = os.environ.get("BM25_INDEX_DIR", "serving/bm25/data/wiki-2026-bm25")
PORT = int(os.environ.get("BM25_PORT", "8000"))
PAGE_CAND = int(os.environ.get("BM25_PAGE_CAND", "100"))
MAX_CHARS = int(os.environ.get("BM25_MAX_CHARS", "900"))

_searcher = None
_tok = re.compile(r"[A-Za-z0-9]+")
# Headings are emitted by the builder as "== Name ==" and are natural passage
# boundaries; blank lines split the rest.
_split = re.compile(r"\n(?==+ )|\n{2,}")


def _stem(w):
    """Cheap suffix strip so "matches"/"match" and "winning"/"win" collide.
    Lucene already stems at the page level; this is only for the in-page rerank."""
    for suf in ("ies", "ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[:-len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokens(s):
    return [_stem(w) for w in _tok.findall(s.lower())]


def page_passages(contents: str) -> List[str]:
    """Article text -> passages, each carrying its heading for context."""
    out, heading = [], ""
    for block in _split.split(contents):
        b = block.strip()
        if not b:
            continue
        m = re.match(r"^(=+)\s*(.+?)\s*\1$", b.split("\n")[0].strip())
        if m:
            heading = m.group(2)
            body = "\n".join(b.split("\n")[1:]).strip()
            if not body:
                continue
            b = body
        out.append((f"{heading} — {b}" if heading else b)[:MAX_CHARS])
    return out or [contents[:MAX_CHARS]]


def bm25_rank(query: str, passages: List[str], k=3, k1=1.2, b=0.75):
    """Plain BM25 over one page's passages. No index, no model."""
    q = tokens(query)
    if not passages or not q:
        return passages[:k]
    docs = [tokens(p) for p in passages]
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / max(N, 1)
    df = Counter(t for d in docs for t in set(d))
    scores = []
    for i, d in enumerate(docs):
        tf, dl, s = Counter(d), len(d), 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / max(avgdl, 1)))
        scores.append((s, i))
    scores.sort(key=lambda si: (-si[0], si[1]))
    # Always return k passages when the page has them. Scoring only ranks; it must
    # not shrink the answer, because we have already committed to this page and a
    # query term missing from a passage ("died" vs a "Deaths" heading) is a
    # vocabulary gap, not evidence the passage is irrelevant.
    keep = sorted(i for _, i in scores[:k])
    return [passages[i] for i in keep]


app = FastAPI()


class Query(BaseModel):
    queries: List[str]
    topk: int = 3
    return_scores: bool = False


@app.on_event("startup")
def _load():
    global _searcher
    from pyserini.search.lucene import LuceneSearcher
    _searcher = LuceneSearcher(INDEX_DIR)
    print(f"[bm25] index={INDEX_DIR} docs={_searcher.num_docs:,}", flush=True)


def pick_page(query: str, cands):
    """Choose the page among Lucene's top candidates.

    BM25 alone under-ranks short articles: "1113 in Italy" (375 chars, entirely
    list_item) scores 10.08 against 10.15 for a long biography that merely
    mentions the year, so a query naming the article exactly would return the
    wrong page. When the query CONTAINS a candidate's full title, that is a much
    stronger signal of intent than a 0.7% score gap, so prefer it — longest
    title first, since "1113 in Italy" beats a candidate merely titled "1113".
    Falls back to Lucene order when no title matches.
    """
    q = " ".join(_tok.findall(query.lower()))
    titled = []
    for raw in cands:
        t = " ".join(_tok.findall((raw.get("title") or "").lower()))
        if t and t in q:
            titled.append((len(t), raw))
    if titled:
        return max(titled, key=lambda x: x[0])[1]
    return cands[0]


def one(query: str, topk: int):
    hits = _searcher.search(query, k=PAGE_CAND)
    if not hits:
        return []
    raw = pick_page(query, [json.loads(_searcher.doc(h.docid).raw()) for h in hits])
    contents = raw.get("contents", "")
    title = raw.get("title") or contents.split("\n", 1)[0]
    best = bm25_rank(query, page_passages(contents), k=topk)
    return [{"id": raw.get("id", hits[0].docid), "title": title,
             "text": p, "contents": p, "url": raw.get("url", "")} for p in best]


@app.post("/retrieve")
def retrieve(req: Query):
    return {"result": [one(q, req.topk) for q in req.queries]}


@app.get("/healthz")
def healthz():
    return {"ok": _searcher is not None,
            "docs": int(_searcher.num_docs) if _searcher else 0, "index": INDEX_DIR}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
