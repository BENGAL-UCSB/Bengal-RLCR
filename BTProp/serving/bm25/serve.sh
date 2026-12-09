#!/usr/bin/env bash
# Serve the wiki-2026 page-level BM25 index (built by build_index.sh) on
# BM25_PORT or $1 (default 8000). The pipeline reaches it through BM25_URL.
#
#   bash serving/bm25/serve.sh
#   BM25_INDEX_DIR=/path/to/wiki-2026-bm25 bash serving/bm25/serve.sh 28002
#
# Health:
#   curl -sf -XPOST http://127.0.0.1:8000/retrieve -H 'Content-Type: application/json' \
#        -d '{"queries":["1709 in Scotland incumbents"],"topk":3}'
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

PY="${PY:-python}"
if [ -z "${BM25_INDEX_DIR:-}" ] && [ ! -d serving/bm25/data/wiki-2026-bm25 ] && [ -d search/data/wiki-2026-bm25 ]; then
    BM25_INDEX_DIR=search/data/wiki-2026-bm25      # where the index of the reported runs was built
fi
export BM25_INDEX_DIR="${BM25_INDEX_DIR:-serving/bm25/data/wiki-2026-bm25}"
export BM25_PORT="${1:-${BM25_PORT:-8000}}"

if [ ! -d "$BM25_INDEX_DIR" ]; then
    echo "ERROR: BM25 index not found at $BM25_INDEX_DIR"
    echo "Build it first: bash serving/bm25/build_index.sh"
    exit 1
fi

echo "[$(date)] wiki-2026 BM25  index=$BM25_INDEX_DIR  port=$BM25_PORT  host=$(hostname)"
exec "$PY" serving/bm25/server.py
