# Page-level Wikipedia BM25 retrieval (CPU only)

How to rebuild the retrieval corpus this project searches against. No GPU, no
embedding model, no vector index — Lucene BM25 over whole Wikipedia pages.

## What changed, and why

The previous corpus (`wiki-23`) sliced every article into ~100-word passages and
indexed the slices. Two problems followed from that, both visible in the FutureX
case studies:

- **Fragments, not pages.** A search returned three ~100-word slices that were
  often from three unrelated articles which merely shared a surface string.
  `Modern MBA` matched a masonry building and an Asian MBA programme; `Glorb`
  matched a cartoon character. The chains read that noise as evidence about the
  world and concluded the entity did not exist.
- **No page identity.** Nothing in a slice said which article it came from, so
  there was no way to tell "this passage is about the thing you asked about"
  from "this passage shares a word with your query".

Now: **one document is one article.** Lucene scores whole pages, and the server
picks the best passages *inside* the winning page. A search therefore answers
"which article is this about, and what does it say about your query" instead of
"which fragments contain your words".

## Source dataset

[`wikimedia/structured-wikipedia`](https://huggingface.co/datasets/wikimedia/structured-wikipedia),
config `enwiki_namespace_0` — a pre-parsed document tree from the Wikimedia
Enterprise Structured Contents API, not raw wikitext.

| | |
|---|---|
| snapshot | 2026-05-13 |
| articles | 7,597,149 (English, mainspace) |
| files | 86 zstd parquet shards |
| size | 37.2 GB compressed / 162.6 GB uncompressed |
| license | CC-BY-SA-4.0 (attribution required if you surface snippets) |

Only 5 of its 19 columns are read — `identifier, name, url, abstract, sections`.
The rest (`references` 24% of bytes, `infoboxes` 15%, `tables` 10%, `version` 5%)
are never touched, so column projection cuts the transfer to roughly 15 GB.

## The one thing to get right: the flattener

`sections` arrives as a **JSON string** holding a recursive tree of
`{type, name, value, has_parts}`. Text lives in `value` on many node types:

```
paragraph                     prose
list_item                     <-- load-bearing, see below
definition_term / definition  glossaries
table cells                   results tables
```

**Collect `value` from every node type. Do not filter to `type == "paragraph"`.**

Whole classes of article — "1113 in Italy", "1709 in Scotland", "List of ...",
incumbents tables, discographies, filmographies — carry a one-line abstract and
put *everything else* in `list_item`. A paragraph-only flattener silently
reduces them to their abstract. That is a systematic hole in precisely the
time-indexed, entity-dense material a fact-checker needs. Concretely:

```
1113 in Italy   abstract  37 chars   "Events during the year 1113 in Italy."
                body     323 chars   == Events == Republic of Florence conquers Montecascioli.
                                     == Deaths == Andrew of Gaeta | Gregory of San Grisogono
```

The build script's stage 3 asserts this — it fails the build if those articles
come back without their body text.

The same fact drives the length filter: `--min_chars` defaults to **150**, not
500. Short articles are short, so they cost almost nothing on disk, and pruning
them would delete exactly the articles the flattener exists to preserve. Disk is
dominated by long articles, so `--max_chars` (default 40000) is the size lever.

## Build

```bash
conda activate btprop        # needs pyserini, pyarrow, huggingface_hub, Java 21

bash serving/bm25/build_index.sh          # full English wiki
SHARDS=1 bash serving/bm25/build_index.sh # smoke test, one shard
```

Each stage skips if its output exists, so an interrupted build resumes.

| stage | output | notes |
|---|---|---|
| 1 corpus | `serving/bm25/data/wiki-2026.jsonl` | streamed; parquet is never fully stored |
| 2 index | `serving/bm25/data/wiki-2026-bm25/` | `pyserini.index.lucene`, `--threads $(nproc)`, `--storeRaw` |
| 3 checks | — | fails the build if year/list articles lost their bodies |

`--storeRaw` is required: the server re-reads `contents` at query time to split
the winning page into passages.

Rough disk: ~35-45 GB corpus + ~20 GB index. Tune with `MIN_CHARS`, `MAX_CHARS`,
or `SHARDS`.

## Serve

```bash
BM25_INDEX_DIR=serving/bm25/data/wiki-2026-bm25 python serving/bm25/server.py
export MCP_MODE=bm25 BM25_URL=http://127.0.0.1:8000
```

`/retrieve` takes and returns the same shape as the old dense server, so
`reccon/wiki_search.py` and every pipeline stage work unchanged.

**What `topk` now means.** One search resolves to the single best-matching page,
then that page's own paragraphs are re-ranked (plain BM25, no index, no model,
a few ms) and the top `topk` are returned. So `topk=3` means *the 3 most
relevant passages of the winning page*, not 3 arbitrary fragments. Headings are
kept on each passage (`Deaths — Andrew of Gaeta ...`) so the model can see where
in the article the text came from.

The in-page re-rank ranks but never shrinks: if the page has enough passages you
always get `topk` of them. A query term missing from a passage ("died" against a
"Deaths" heading) is a vocabulary gap, not evidence of irrelevance — and we have
already committed to this page.

```bash
curl -s -XPOST 127.0.0.1:8000/retrieve -H 'Content-Type: application/json' \
     -d '{"queries":["who died in 1113 in Italy"],"topk":3}'
```

## Knobs

| env | default | |
|---|---|---|
| `BM25_INDEX_DIR` | `serving/bm25/data/wiki-2026-bm25` | |
| `BM25_PORT` | 8000 | |
| `BM25_PAGE_CAND` | 100 | pages Lucene returns before `pick_page` chooses one. Deep because a short article whose terms are common can rank ~100th for a query naming it exactly; costs ~4ms. |
| `BM25_MAX_CHARS` | 900 | cap per returned passage |

Passage budget: the pipeline truncates any tool result to 4000 characters
(stages 1, 3 and 4), so 3 × 900 leaves headroom for the
titles. Raising `BM25_MAX_CHARS` past ~1300 starts losing the third passage.

## Gotchas from the dataset card

- The snapshot contains **duplicate and deleted articles**; the builder dedupes
  on `identifier`.
- Deeply nested structures are flattened or JSON-encoded upstream to stay inside
  columnar recursion limits, so a few very deep articles may be lossy. The
  flattener is defensive about missing `value` / `has_parts` / unknown `type`.
- It is a **static snapshot and a beta release**; the repo has been re-released
  before (Sept 2024 -> May 2026) and that release changed both the config names
  and the file format. Pin the config name if you care about reproducibility.

