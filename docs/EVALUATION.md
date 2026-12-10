# Evaluate on IFQA, OOD, and LongBench

The same frozen records and Stage 1 evidence must be used for a base/trained comparison. `gold=true` means the statement is true. ReCCon outputs a `P(true)` for each parseable statement. The input datasets, long documents, retrieval index, and model weights are separate artifacts; this repository contains the loaders and evaluators, not those bytes.

## Supported sets

| Set | ReCCon task | Input requirement | Score |
|---|---|---|---|
| IFQA, FactCheckGPT, TruthfulQA, RAGTruth-MARCO | `factcheck` | Statements, labels, frozen evidence passages | Final statement probability |
| FutureX | `prediction` | Statements, labels, evidence available before resolution | Final statement probability |
| RAGTruth | `grounded` | Statement, label, and source context | Final statement probability |
| LongBench multiple choice | `mcq` | Four option statements per question, `qid`, `choice`, `context_id`, frozen Stage 1 evidence | Option probability and question accuracy |
| LongBench-QA document claims | `grounded` | Statement labels, `document_group`, `context_id`, frozen selected evidence | Final claim probability; compare by document |

The OOD result catalog uses a 700-option LongBench multiple-choice subset; that is separate from the 696-claim LongBench-QA document panel. Use `longbench_v2_mcq_overflow` for the former and `longbench_qa_sentences_full` for the latter. `BTProp/configs/reccon.yaml` also accepts `longbench_v2_mcq` and `longbench_qa_sentences_pilot`. See [dataset provenance](../BTProp/data/README.md) and [all archived aggregate results](../reports/RESULTS_INDEX.md).

## 1. Freeze inputs

Records are a JSON array or JSONL with `statement` and boolean `gold`. Grounded records also need `context` or `context_id`; multiple-choice rows need `qid` and `choice` (A–D). Supply evidence in each record or as JSONL rows `{"statement": "...", "evidence": "..."}`. The preparer checks labels, duplicate statements, MCQ completeness, and missing evidence. It never retrieves or truncates evidence.

```bash
python3 BTProp/eval/prepare_rlcr_inputs.py \
  --dataset factcheckgpt --task factcheck \
  --records /data/factcheckgpt.json --evidence-jsonl /data/factcheckgpt_evidence.jsonl \
  --out /work/factcheckgpt --install-data
```

This writes `/work/factcheckgpt/stage1.jsonl`, `records.json`, and `manifest.json`; `--install-data` places the ignored evaluation file at `BTProp/data/factcheckgpt.json` for ReCCon scoring. Run the same command with the appropriate dataset/task for other OOD sets. A grounded record's `context` can supply Stage 1 evidence when no separate passage file is given. For LongBench documents, supply a selected evidence file explicitly rather than sending a huge document into the Stage 1 prompt without checking its budget.

The archived LongBench-QA panel can be frozen from the separately supplied upstream folder:

```bash
python3 BTProp/eval/prepare_longbench_qa.py --upstream /data/longbench-upstream --out /work/longbench
python3 BTProp/eval/prepare_rlcr_inputs.py \
  --dataset longbench_qa_sentences_full --task grounded \
  --records /work/longbench/full/records.json \
  --evidence-jsonl /work/longbench/full/joint_inputs.jsonl \
  --out /work/longbench/full/frozen --install-data
export LONGBENCH_CONTEXTS=/work/longbench/full/contexts.json
```

The source manifest and document hashes are checked by `prepare_longbench_qa.py`. The panel's first-pass labels are not human audited. For LongBench multiple choice, use the separately supplied `longbench_v2_mcq_overflow.json` or `longbench_v2_mcq.json`, a matching evidence JSONL, and set `LONGBENCH_CONTEXTS` to its original context JSON. Questions need all four options.

## 2. Run the trained system

Start the ReCCon judge, generator, and retrieval services defined in `BTProp/configs/reccon.yaml`. Serve the Stage 3 model on an OpenAI-compatible vLLM endpoint. Then run each arm in its own directory:

```bash
python3 BTProp/run_rlcr.py \
  --dataset factcheckgpt --stage1-input /work/factcheckgpt/stage1.jsonl \
  --stage1-model /models/stage1 \
  --stage3-url http://127.0.0.1:18210/v1 --stage3-model stage3 \
  --stage3-tokenizer /models/stage3 --stage3-prompt-tokens 2560 \
  --stage5-model /models/stage5 --run /work/runs/factcheckgpt-trained
```

The command runs Stage 1 with fixed seeds, ReCCon Stages 2–4 with the Stage 3 probability scorer, and the Stage 5 credibility model. It writes `chains.json`, `verify.json`, `layer2.json`, `judge_rlcr.json`, and `results/results.json`. It resumes Stage 1 batches and refuses to mix changed settings in one run directory. Fix the Stage 3 tokenizer and prompt budget across comparison arms. A failed belief parse keeps a matching native fallback score only when one is supplied; it never inserts 0.5. Use `--fallback-chains` and `--fallback-judge` only for the exact same statements and chain contexts.

For LongBench, add `--search-backend context_own` and keep `LONGBENCH_CONTEXTS` set for both arms. MCQ runs also write `mcq_results_rlcr.json`. LongBench-QA uses the `longbench_qa_sentences_full` dataset and the same selected contexts for both arms. A base control uses the same command and input file, with untrained Stage 1/5 model paths and a separately served untrained Stage 3 model. `--dry-run` prints the commands after checking files and paths. These are new inference runs; they are not the archived Evaluation 3 outputs unless all frozen artifacts and model settings match.

## 3. Compare on the same cohort

```bash
python3 BTProp/eval/compare_runs.py \
  --dataset factcheckgpt --base-run /work/runs/factcheckgpt-base \
  --trained-run /work/runs/factcheckgpt-trained \
  --base-tag _rlcr --trained-tag _rlcr \
  --out /work/comparisons/factcheckgpt.json
```

By default the comparator rejects different parseable statement sets and checks the two run manifests for identical frozen evidence, labels, ReCCon config, and LongBench context hashes. Use `--allow-intersection` only when you want the common cohort; its JSON records both arms' coverage and exclusions. It verifies gold labels, reports AUROC, PR-AUC, accuracy, Brier, and a paired Brier interval. LongBench-QA resamples by `document_group`; MCQ uses `qid`. Compare question accuracy for MCQ in each run's `mcq_results_rlcr.json` as well as the paired option probabilities. Older runs without manifests can still be compared, and the output marks their input check as unavailable.

For the archived IFQA result, use the separate [CPU replay](../delivery/README.md) and [same-cohort audit](../reports/raw_json/ifqa_full32_same_cohort_20261208.json). The replay checks saved model outputs; it does not generate them.
