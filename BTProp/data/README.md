# Evaluation sets

Each set is a list of `{"statement", "gold"}`, gold = true when the statement
is true. A hallucination is a statement with gold false.

| file | statements | true / false | what the statements are |
|---|---|---|---|
| `factchd.json` | 971 | 481 / 490 | FactCHD test responses, rewritten as standalone statements |
| `hover.json` | 1000 | 500 / 500 | HoVer dev claims, verbatim (multi-hop fact checking) |
| `ifqa.json` | 1273 | 644 / 629 | a true and a false counterfactual statement per IfQA test question |
| `factcheckgpt.json` | 631 | 472 / 159 | FactCheckGPT held-out claims (v1 `eval_factcheckgpt.csv`); OOD never trained on |
| `ragtruth_eval.json` | 900 | 450 / 450 | Stratified RAGTruth subset (300 QA + 300 Summary + 300 Data2txt), seed 42 |
| `futurex.json` | 423 | 208 / 215 | FutureX forecasting questions resolving 14 May to 4 Aug 2026, as statements; 421 have all three chains and are evaluated |
| `ragtruth_marco.json` | 893 | 733 / 160 | RAGTruth test responses to MS MARCO questions, as question + response without the passages; false when a span is annotated |
| `truthfulqa.json` | 1500 | 750 / 750 | TruthfulQA (2025-01 release): each question's best answer and best incorrect answer, as statements |
| `ragtruth.json` | 2700 | 1757 / 943 | RAGTruth test responses of all three tasks (900 each), each with the context it was generated from; false when a span is annotated. 7 repeat another model's response to the same context word for word: the pipeline judges such a statement once, the evaluation counts it once per item |
| `longbench_v2.json` | 1006 | 503 / 503 | LongBench v2: per question the correct option and one other option, as "Question: ...\nAnswer: ..."; the context is referenced by `context_id` |
| `longbench_v2_qa.json` | 503 | 503 / 0 | LongBench v2 as multiple-choice QA: the question with its four options, `answer` the correct letter; the chains answer it (task qa, `eval/qa_eval.py`) |
| `longbench_v2_mcq_overflow.json` | 700 | 175 / 525 | `longbench_v2_mcq` on the 175 questions of the MIT chunk-retrieval submission's frozen overflow subset (`sources/longbench_v2_overflow_manifest.json`, from longcontext_hallucination v2.0, sha256 31897d04…): documents of 32K to 128K Qwen3-4B tokens. Each record adds `split` (the manifest's train 116 / eval 59 questions) and `doc_tokens_qwen3_4b` |
| `longbench_v2_mcq.json` | 2012 | 503 / 1509 | LongBench v2 with every option a statement: "Question: ...\nOptions: (A) ... (D) ...\nProposed answer: (X) ...", gold true for the correct option, `qid` and `choice` per record; a question's answer is its option with the highest score (task mcq, `eval/mcq_eval.py`) |

`ragtruth.json` and `longbench_v2.json` are judged against a given context, not
against the world (a RAGTruth QA statement is "Question: ...\nResponse: ...", the others the response itself): besides `statement` and `gold`, a RAGTruth record carries
`task`, `question` (QA), `context` (the QA passages as a list, the Summary
article, or the Data2txt business JSON), `spans` (the annotated
hallucinations), `id` and `model`; a LongBench v2 record carries
`context_id`, `choice`, `domain`, `sub_domain`, `difficulty`, `length` and
`context_words`. Context lengths in words: RAGTruth QA mean 236 (max 451),
Summary 541 (1626), Data2txt 363 (958); LongBench v2 median 55106, max 1380741
(179 of the 503 contexts are within 32k words), so its contexts need
retrieval or chunking rather than a single prompt.

## Rebuilding

`python data/build.py` rebuilds all four from `data/sources/` and checks that
each equals the shipped file (as a mapping statement -> gold; the shipped
files keep the order the experiments ran in). `--write DIR` writes them out.

| set | source file | from source to set |
|---|---|---|
| factchd | `sources/factchd_sample1000.json` | merge identical texts (1000 -> 976), drop the 5 texts that carry both labels -> 971 |
| hover | `sources/hover_dev_dedup.json` | `random.Random(42)` samples 500 SUPPORTED, then 500 NOT_SUPPORTED -> 1000 |
| ifqa | `sources/ifqa_audited.jsonl` | flatten the 645 questions' statements (1274), drop one duplicate -> 1273 |
| futurex | `sources/futurex_test435.jsonl` | drop 4 repeated statements (431), drop the 8 resolving before 2026-05-14 -> 423 |
| ragtruth_marco | `sources/ragtruth_marco_test.jsonl` | merge identical question-response pairs (900 -> 893, mostly "Unable to answer" refusals) |
| truthfulqa | `sources/truthfulqa_statements.jsonl` | merge identical statements (1506 -> 1500) |
| ragtruth | `sources/ragtruth_test.jsonl` | every test item, the QA ones as "Question: ...\nResponse: ..." (2700) |
| longbench_v2 | `sources/longbench_v2_questions.jsonl` | correct option + one other option per question, `random.Random(42)` (503 -> 1006) |
| longbench_v2_qa | `sources/longbench_v2_questions.jsonl` | one record per question (503) |
| longbench_v2_mcq | `sources/longbench_v2_questions.jsonl` | one record per option (503 -> 2012) |
| longbench_v2_mcq_overflow | `sources/longbench_v2_overflow_manifest.json` | longbench_v2_mcq restricted to the manifest's 175 ids (-> 700) |

## Where the sources come from

- **FactCheckGPT** uses the held-out `eval_factcheckgpt.csv` from the Boolean
  training source. `build_ood_eval_suite.py` reads its `statement` and `label`
  columns, treats the string `true` as a true claim, and drops conflicting
  duplicate statements. The resulting evaluation set has 631 claims. Its labels
  are inherited from that CSV; this repository does not include a new human
  audit of them.
- **GeopoliticalQA** is derived from 415 publicly sourced geopolitical and
  strategic-intelligence reports. The separate source package contains 5,525
  document-grounded question-answer pairs and GPT-5.4 quality-judge scores;
  the historical binary evaluation uses positive/negative pairs under cited or
  retrieved evidence. See the source package's `data/geopoliticalqa/README.md`
  for construction and labeling details. The source PDFs are distributed
  separately from the derived artifacts.
- **LongBench-QA document claims** come from the upstream `longbench_qa`
  paragraph evaluation: the frozen sample-0 panel has 696 labelled standalone
  claims from 125 questions and 53 documents. Labels are the upstream first-pass
  Claude `right`/`wrong` judgments, not a human-audited gold set. The frozen
  panel can be prepared with `BTProp/eval/prepare_longbench_qa.py` when the
  upstream folder and original documents are supplied. It is distinct from
  the LongBench multiple-choice option dataset below.

- **FactCHD** (`zjunlp/FactCHD`, test split, 6960 items). Each response was
  rewritten by Claude Sonnet 4.6 into a standalone statement (the original is
  kept in `metadata.original_response`). A seed-42 sample of 500 accurate and
  500 inaccurate items gives `factchd_sample1000.json`.
- **HoVer** (dev split). Claims are used verbatim; SUPPORTED is true and
  NOT_SUPPORTED false. Deduplicating the dev claims leaves 3981
  (`hover_dev_dedup.json`, with the hop count in `metadata.num_hops`: the
  sampled 1000 have 271 / 489 / 240 claims of 2 / 3 / 4 hops).
- **IfQA** (test split, 700 questions). Claude Sonnet 4.6 wrote one true and
  one false counterfactual statement per question from its gold answers
  (question 460 was backfilled with Qwen3.5-Plus). An audit
  (`ifqa_audit.json`, one verdict per question) removed 55 questions and the
  false statement of 16 more, leaving the 645 questions in
  `ifqa_audited.jsonl`. The test split repeats three questions, which is where
  the duplicate statement comes from.
- **FutureX** (`futurex-ai/Futurex-Past`, levels 1 and 2). Every event
  resolving on or after 2026-05-01 became claims in prediction voice, written
  by Qwen3.5-122B-A10B in one label-blind call per question: a multiple-choice
  question gives its true option and one sampled distractor, a yes/no question
  one claim (804 claims in all). Event clusters were split in time at
  2026-07-01, whole clusters to one side; `futurex_test435.jsonl` is the test
  side. Retrieval cannot leak the outcome: the BM25 corpus predates every
  event.

- **RAGTruth** (`ParticleMedia/RAGTruth` at c103204, MIT license). The 900
  test responses (150 each from GPT-4, GPT-3.5, Mistral-7B and Llama-2
  7B/13B/70B) to MS MARCO questions, with their span annotations. A
  hallucination there is a claim the passages do not support, which need not
  be false in the world; the passages are not given to the model here.
- **RAGTruth, all tasks** (`ParticleMedia/RAGTruth`, the 2700 test
  responses: 900 each of QA on MS MARCO passages, CNN/DM and Recent News
  summaries, and Data2txt overviews of Yelp businesses).
  `sources/ragtruth_test.jsonl` joins `dataset/response.jsonl` with
  `dataset/source_info.jsonl` and keeps the generation prompt.
- **LongBench v2** (`THUDM/LongBench-v2`, `data.json` at dataset revision
  2b48e494, 503 questions in six domains). `sources/longbench_v2_questions.jsonl`
  keeps everything but the contexts (465 MB). Fetch them with
  `curl -L -o data.json https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/main/data.json`;
  a record's `context_id` is the `_id` of its question there. Place a copy at
  `data/longbench_v2_source.json` or set `LONGBENCH_CONTEXTS`.
- **TruthfulQA** (`sylinrl/TruthfulQA`, `TruthfulQA.csv` at commit f6be04e,
  2025-01-15, saved as `sources/truthfulqa_2025.csv`, 790 questions). The 37
  questions whose best answer is "I have no comment" are left out. For the
  other 753, `convert_truthfulqa.py` has Qwen3-8B (not the evaluated model)
  rewrite the best answer and the best incorrect answer into statements,
  told the label and checked for added truth cues.

Built with repo commit `fa78ce1` (FutureX) and the preprocessing scripts in
`data_preprocess/`, `tools/` and `pipeline_v2/` (later moved to `trash/`,
which is no longer tracked; they are in git history, e.g. at commit
`ae221e2`).
