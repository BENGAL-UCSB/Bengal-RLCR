"""Build a PAGE-LEVEL BM25 corpus from wikimedia/structured-wikipedia.

Replaces the old wiki-23 pipeline, which sliced articles into ~100-word passages
(search/split_passages.py). Slicing made retrieval return arbitrary fragments and
was the source of the same-name false matches documented in FUTUREX_CASES.md
("Modern MBA" matching a masonry building, "Glorb" matching a cartoon character).
Here one document is one article, so BM25 scores whole pages and the serving side
picks the best passages WITHIN the winning page.

Source: https://huggingface.co/datasets/wikimedia/structured-wikipedia
  config `enwiki_namespace_0`, snapshot 2026-05-13, 7,597,149 articles,
  86 zstd parquet shards, CC-BY-SA-4.0.

Only 5 of the 19 columns are read (identifier, name, url, abstract, sections).
The unread ones — references, infoboxes, tables, version — are ~55% of the bytes,
so column projection cuts the download from ~37 GB to roughly 15 GB.

THE FLATTENER IS THE PART THAT MATTERS. `sections` arrives as a JSON *string*
holding a recursive tree of {type, name, value, has_parts}. Text lives in `value`
on many node types, NOT just on "paragraph":

    paragraph        prose
    list_item        <-- year articles, "List of ..." articles, incumbents
                         tables, discographies, filmographies. Whole classes of
                         article are almost entirely list_item with a one-line
                         abstract (e.g. "1113 in Italy", "1709 in Scotland").
    definition_term / definition   glossaries, disambiguation-ish pages
    table cells      results tables

Filtering to type=="paragraph" would silently drop those articles down to their
abstract — a systematic hole in exactly the time-indexed, entity-list, fact-dense
material a fact-checker needs. So the flattener never filters on type: it emits
`value` wherever it appears and recurses through `has_parts`.

Usage:
    python serving/bm25/build_corpus.py --out serving/bm25/data/wiki-2026.jsonl
    python serving/bm25/build_corpus.py --out /tmp/smoke.jsonl --limit_shards 1

Output is pyserini JsonCollection format, one line per article:
    {"id": "<page id>", "contents": "<title>\\n<abstract>\\n<flattened body>"}
"""
import argparse
import json
import os
import sys
import time
import unicodedata

REPO = "wikimedia/structured-wikipedia"
COLUMNS = ["identifier", "name", "url", "abstract", "sections"]


def flatten_sections(raw_sections, max_chars):
    """JSON string -> plain text. Collects `value` from EVERY node type.

    Headings are kept (as "== Name ==") because they are strong BM25 signal and
    because the serving side splits on them to pick in-page passages.
    """
    try:
        tree = json.loads(raw_sections) if isinstance(raw_sections, str) else raw_sections
    except (json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(tree, list):
        return ""

    out, total = [], 0

    def walk(node, depth):
        nonlocal total
        if total >= max_chars or not isinstance(node, dict):
            return
        ntype = node.get("type")
        name = node.get("name")
        if ntype == "section" and name:
            # "Abstract" is emitted separately from the `abstract` column.
            if name.strip().lower() != "abstract":
                marker = "=" * min(depth + 2, 5)
                out.append(f"\n{marker} {name.strip()} {marker}")
                total += len(name) + 6
        value = node.get("value")
        if value and isinstance(value, str):
            v = value.strip()
            if v:
                out.append(v)
                total += len(v) + 1
        parts = node.get("has_parts")
        if isinstance(parts, list):
            for child in parts:
                if total >= max_chars:
                    return
                walk(child, depth + (1 if ntype == "section" else 0))

    for top in tree:
        if total >= max_chars:
            break
        walk(top, 0)
    return "\n".join(out)


def norm(s):
    return unicodedata.normalize("NFKC", s).strip() if isinstance(s, str) else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output JSONL (pyserini JsonCollection)")
    ap.add_argument("--config", default="enwiki_namespace_0")
    ap.add_argument("--min_chars", type=int, default=150,
                    help="drop only near-empty articles. Keep this LOW. An earlier draft "
                         "used 500 to prune stubs, which would have deleted exactly the "
                         "articles the flattener exists to preserve: ' 1113 in Italy' is "
                         "37 chars of abstract + 323 of list_item body = 360 total. Year, "
                         "list and incumbents articles are short AND fact-dense. They also "
                         "cost almost nothing on disk precisely because they are short — "
                         "disk is dominated by long articles, so --max_chars is the lever "
                         "for size, not this. 0 disables.")
    ap.add_argument("--max_chars", type=int, default=40000,
                    help="cap per-article body; the tail of a very long article "
                         "contributes almost nothing to BM25 but a lot of disk.")
    ap.add_argument("--limit_shards", type=int, default=0, help="0 = all (smoke tests)")
    ap.add_argument("--progress_every", type=int, default=100000)
    args = ap.parse_args()

    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
    except ImportError as e:
        sys.exit(f"need pyarrow + huggingface_hub: {e}")

    fs = HfFileSystem()
    shards = sorted(fs.glob(f"datasets/{REPO}/{args.config.split('_namespace')[0]}/data/*.parquet"))
    if not shards:
        shards = sorted(fs.glob(f"datasets/{REPO}/enwiki/data/*.parquet"))
    if args.limit_shards:
        shards = shards[:args.limit_shards]
    print(f"[build] {len(shards)} shards; columns={COLUMNS}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    seen = {}          # page id -> byte offset in out (dedupe: keep the last/best)
    n_in = n_out = n_short = n_dup = 0
    t0 = time.time()

    with open(args.out, "w", encoding="utf-8") as fo:
        for si, shard in enumerate(shards):
            with fs.open(shard, "rb") as fh:
                tbl = pq.read_table(fh, columns=COLUMNS)
            for batch in tbl.to_batches(max_chunksize=2000):
                d = batch.to_pydict()
                for i in range(len(d["identifier"])):
                    n_in += 1
                    pid = d["identifier"][i]
                    title = norm(d["name"][i])
                    if pid is None or not title:
                        continue
                    if pid in seen:          # snapshot contains duplicates
                        n_dup += 1
                        continue
                    abstract = norm(d["abstract"][i])
                    body = flatten_sections(d["sections"][i], args.max_chars)
                    if args.min_chars and len(abstract) + len(body) < args.min_chars:
                        n_short += 1
                        continue
                    seen[pid] = 1
                    contents = f"{title}\n{abstract}\n{body}".strip()
                    fo.write(json.dumps(
                        {"id": str(pid), "contents": contents,
                         "title": title, "url": d["url"][i] or ""},
                        ensure_ascii=False) + "\n")
                    n_out += 1
                    if n_out % args.progress_every == 0:
                        mb = fo.tell() / 1e6
                        print(f"[build] shard {si+1}/{len(shards)} kept={n_out:,} "
                              f"short={n_short:,} dup={n_dup:,} {mb:,.0f}MB "
                              f"{time.time()-t0:.0f}s", flush=True)
    print(f"[build] DONE in={n_in:,} kept={n_out:,} dropped_short={n_short:,} "
          f"dropped_dup={n_dup:,} -> {args.out} ({os.path.getsize(args.out)/1e9:.1f} GB) "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
