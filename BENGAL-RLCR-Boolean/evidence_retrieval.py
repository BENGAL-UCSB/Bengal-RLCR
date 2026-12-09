"""BM25 evidence retrieval for the Phase-3 context-aware BTProp dataset.

Counterpart to BTProp's `pipeline_v3/layer2/client.py` (`retrieve` +
`evidence_block`, static method) and `src/rlcr_belief.evidence_block`.
Cross-repo import of BTProp is forbidden (no package, sys.path hacks banned),
so the retrieval call shape and evidence formatting are vendored here byte-
for-byte against `Layer2Client`: same `/retrieve` request body, same
`[title] text` join, same 6000-char cap, same empty-evidence sentinel. This
keeps the evidence a Phase-3 checkpoint trains on shaped exactly like the
evidence Phase 1/2 feed it at inference time -- the whole point of retraining
is to stop that context from being novel to the model.

Usage (see `data/creation_scripts/btprop.py --with_evidence`):
    from evidence_retrieval import fetch_evidence_map
    ev = fetch_evidence_map(statements, bm25_url="http://127.0.0.1:8321", topk=4)
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

EVIDENCE_CAP = 6000
_EMPTY_EVIDENCE = "(no evidence retrieved)"
DEFAULT_BM25_URL = os.environ.get("BM25_URL", "http://127.0.0.1:8000")
DEFAULT_TOPK = 4


def retrieve(statement: str, bm25_url: str, topk: int = DEFAULT_TOPK, timeout: float = 60.0):
    """One `/retrieve` call. Vendored from `Layer2Client.retrieve`."""
    r = requests.post(f"{bm25_url}/retrieve",
                      json={"queries": [statement], "topk": topk}, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data["result"][0] if "result" in data else data[0]


def evidence_block(hits, cap: int = EVIDENCE_CAP) -> str:
    """Vendored from `Layer2Client.evidence_block` (static method)."""
    blocks = []
    for h in hits or []:
        txt = h.get("contents") or h.get("text") or ""
        title = h.get("title") or (h.get("docid") or "")
        blocks.append(f"[{title}] {txt}".strip())
    return ("\n\n".join(blocks))[:cap] if blocks else _EMPTY_EVIDENCE


def fetch_evidence_map(statements, bm25_url: str = DEFAULT_BM25_URL,
                       topk: int = DEFAULT_TOPK, max_workers: int = 16,
                       cache_path: str | None = None) -> dict:
    """Retrieve + format evidence for every distinct statement.

    Resumable: `cache_path`, if given, is a flat statement -> evidence json
    that is loaded first and only extended for statements not already in it.
    A statement whose retrieval call raises is recorded as
    `"(retrieval error: ...)"` rather than dropped or silently retried forever
    -- the caller decides whether that is acceptable for a training row.
    """
    todo = sorted(set(statements))
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    todo = [s for s in todo if s not in cache]
    print(f"[evidence_retrieval] {len(cache)} cached, {len(todo)} to retrieve "
          f"(bm25_url={bm25_url}, topk={topk})")

    def one(s):
        try:
            return s, evidence_block(retrieve(s, bm25_url, topk=topk))
        except Exception as exc:  # noqa: BLE001 - record, don't drop or hang
            return s, f"(retrieval error: {type(exc).__name__}: {exc})"

    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(one, s) for s in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                s, ev = fut.result()
                cache[s] = ev
                if cache_path and i % 500 == 0:
                    with open(cache_path + ".tmp", "w") as f:
                        json.dump(cache, f)
                    os.replace(cache_path + ".tmp", cache_path)
    if cache_path:
        with open(cache_path + ".tmp", "w") as f:
            json.dump(cache, f)
        os.replace(cache_path + ".tmp", cache_path)
    return cache
