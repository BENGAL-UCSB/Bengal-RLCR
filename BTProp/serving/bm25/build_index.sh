#!/usr/bin/env bash
# =============================================================================
# Build a page-level BM25 index over wikimedia/structured-wikipedia. CPU only.
#
#   bash serving/bm25/build_index.sh              # full English wiki
#   SHARDS=1 bash serving/bm25/build_index.sh     # smoke test
#
# Stages (each is skipped if its output already exists, so re-running resumes):
#   1. corpus  parquet (5 columns, streamed) -> page-level JSONL
#   2. index   pyserini/Lucene BM25
#   3. verify  the acceptance checks that matter (see below)
#
# Requirements: pyserini, Java 21, pyarrow, huggingface_hub. No GPU.
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

DATA_DIR="${DATA_DIR:-serving/bm25/data}"
CORPUS="${CORPUS:-$DATA_DIR/wiki-2026.jsonl}"
INDEX_DIR="${INDEX_DIR:-$DATA_DIR/wiki-2026-bm25}"
SHARDS="${SHARDS:-0}"                 # 0 = all 86
THREADS="${THREADS:-$(nproc)}"
MIN_CHARS="${MIN_CHARS:-150}"
MAX_CHARS="${MAX_CHARS:-40000}"

command -v java >/dev/null || { echo "ERROR: java not on PATH (need 21+)"; exit 1; }
python -c "import pyserini, pyarrow, huggingface_hub" 2>/dev/null || {
  echo "ERROR: need pyserini + pyarrow + huggingface_hub in the active env"; exit 1; }

mkdir -p "$DATA_DIR"

# ── 1. corpus ────────────────────────────────────────────────────────────────
if [ -s "$CORPUS" ]; then
  echo "=== [1/3] corpus exists ($(du -h "$CORPUS" | cut -f1)), skipping ==="
else
  echo "=== [1/3] building page-level corpus -> $CORPUS ==="
  python serving/bm25/build_corpus.py --out "$CORPUS" \
    --min_chars "$MIN_CHARS" --max_chars "$MAX_CHARS" --limit_shards "$SHARDS"
fi

# ── 2. index ─────────────────────────────────────────────────────────────────
# Lucene wants a DIRECTORY of json files, not a file.
STAGE="$DATA_DIR/.corpus_stage"
if [ -d "$INDEX_DIR" ]; then
  echo "=== [2/3] index exists, skipping ==="
else
  echo "=== [2/3] indexing with $THREADS threads ==="
  mkdir -p "$STAGE"
  [ -e "$STAGE/corpus.jsonl" ] || ln -s "$(realpath "$CORPUS")" "$STAGE/corpus.jsonl"
  # -storeRaw keeps `contents`/`title`/`url` retrievable, which the server needs
  # to split the winning page into passages at query time.
  python -m pyserini.index.lucene \
    --collection JsonCollection \
    --input "$STAGE" \
    --index "$INDEX_DIR" \
    --generator DefaultLuceneDocumentGenerator \
    --threads "$THREADS" \
    --storeRaw
  rm -rf "$STAGE"
fi

# ── 3. acceptance checks ─────────────────────────────────────────────────────
# These are not decoration. The flattener must collect `list_item`, not just
# `paragraph`: year / list / incumbents articles are almost entirely list_item
# with a one-line abstract, and they are exactly the time-indexed, entity-dense
# material a fact-checker needs. If the corpus were built with a paragraph-only
# flattener these articles would silently shrink to their abstract, so the build
# is not considered done until they come back with real body text.
echo "=== [3/3] acceptance checks ==="
python - "$INDEX_DIR" <<'PY'
import sys, json, os
sys.path.insert(0, "serving/bm25")
from pyserini.search.lucene import LuceneSearcher
from server import pick_page, _tok, PAGE_CAND
s = LuceneSearcher(sys.argv[1])
print(f"  docs indexed: {s.num_docs:,}")
ok = True

# (1) COVERAGE — the property the flattener is responsible for: the article is in
# the index WITH its list_item body, not reduced to its abstract. Checked over the
# top candidates, not top-1: whether BM25 ranks a short list article first is a
# ranking question, checked separately below.
for q, title, must in [
        ("1113 in Italy", "1113 in Italy", ("Gaeta", "Montecascioli")),
        ("1709 in Scotland", "1709 in Scotland", ("Incumbent", "Event", "Birth", "Death")),
        ("1930 in Mandatory Palestine", "1930 in Mandatory Palestine", ("Incumbent",))]:
    # Deep candidate pool on purpose. Coverage asks whether the article is in the
    # index with its body; where raw BM25 ranks it is the separate question checked
    # below. '1930 in Mandatory Palestine' sits at rank 97 because its terms are
    # common, so a top-10 lookup fails an article that is present and complete —
    # and that is exactly the case pick_page and BM25_PAGE_CAND=100 exist to serve.
    raws = [json.loads(s.doc(h.docid).raw()) for h in s.search(q, k=PAGE_CAND)]
    match = next((r for r in raws if r.get("title") == title), None)
    if match is None:
        print(f"  FAIL coverage {title!r} absent from top-{PAGE_CAND}"); ok = False; continue
    body = match.get("contents", "")
    missing = [m for m in must if m.lower() not in body.lower()]
    if missing:
        print(f"  FAIL coverage {title!r} {len(body)}ch, MISSING {missing} "
              f"(flattener dropped list_item?)"); ok = False
    else:
        print(f"  ok   coverage {title!r} {len(body)}ch, all of {list(must)} present")

# (2) RANKING — the property the server's pick_page is responsible for: a query
# naming an article returns that article, even when a longer page outscores it.
for q, title in [("1113 in Italy", "1113 in Italy"),
                 ("1709 in Scotland", "1709 in Scotland")]:
    raws = [json.loads(s.doc(h.docid).raw()) for h in s.search(q, k=5)]
    got = pick_page(q, raws).get("title")
    if got != title:
        print(f"  FAIL ranking {q!r} -> {got!r}, wanted {title!r}"); ok = False
    else:
        print(f"  ok   ranking {q!r} -> {got!r}")

print("  ALL CHECKS PASSED" if ok else "  *** CHECKS FAILED — do not use this index ***")
sys.exit(0 if ok else 1)
PY

echo
echo "Serve it:"
echo "  BM25_INDEX_DIR=$INDEX_DIR python serving/bm25/server.py"
echo "Point the pipeline at it:"
echo "  export MCP_MODE=bm25 BM25_URL=http://127.0.0.1:8000"
