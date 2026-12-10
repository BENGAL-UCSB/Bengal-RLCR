# ReCCon code release note

This public Evaluation 3 snapshot contains pipeline source and configuration, not the input datasets, retrieval index, model weights, or archived per-statement outputs. Provision those artifacts separately before using the commands below. The default `configs/reccon.yaml` is newer than the historical all-native setup in the Evaluation 3 report; use the pinned archived outputs and `pipeline_v2/111_ifqa_same_cohort_report.py` to verify that report. The [RLCR evaluation guide](../docs/EVALUATION.md) covers IFQA, OOD, and LongBench with trained Stage 1/3/5 models. The replay container is documented at `../delivery/README.md`.

# ReCCon

Hallucination detection for a statement R from the disagreements of independent
reasoning chains. Three search-augmented chains judge R. When their estimates
diverge, the pipeline finds the facts they disagree on, verifies those facts
with targeted retrieval, and asks a judge, one chain at a time, how likely that
chain's verdict is to be right given what verification found.

Every score in the pipeline is a **truthfulness**, the probability that
something is true: a chain's p_true, the verifier's score for a candidate
answer, a Layer-2 paraphrase's score, the judge's output.

## Quick start

```bash
uv venv .venv && source .venv/bin/activate && uv pip install -r requirements.txt
                                         # the pipeline and serving/; vLLM goes in its own environment (VLLM_PY)
bash reproduce.sh                        # serve the models, run all four sets, evaluate
DATASETS=hover SAMPLE=20 bash reproduce.sh   # a quick end-to-end check
```

`reproduce.sh` starts every server it needs (below), runs `run_pipeline.sh`
on each dataset and writes the results table to `runs/reproduce/results/results.md`
(and `results.json`).
Its header lists the GPU layout and how to point it at servers that already
run, such as OpenRouter.

## Layout

```
configs/reccon.yaml   every setting: models and servers, each stage's hyperparameters, evaluation
data/                 the evaluation sets ([{statement, gold}]), their sources and build.py
stages/               the pipeline, one script per stage (below)
reccon/               the library the stages share
  config.py             loads the config; a stage's section becomes its command-line flags
  io.py                 the files of a run
  prompts/              every prompt, one module per stage
  verifier.py           the search loop that verifies the candidate answers of one question (stage 3)
  layer2/               Layer-2 client and HMM
  answer_scores.py      the score of each verified answer (verifier or Layer 2)
  llm.py, sampling.py, think.py, format_retry.py, wiki_search.py, stage_meter.py
eval/evaluate.py      the paper's metrics and bootstrap significance
eval/mcq_eval.py      LongBench v2 multiple choice (longbench_v2_mcq): one statement per option, accuracy and AUROC per question
baselines/            Direct ask and gated universal self-consistency
serving/              vLLM servers, the load balancer, the BM25 index and server
run_pipeline.sh       stages 1-5 and the evaluation on one dataset
reproduce.sh          servers + run_pipeline.sh on every dataset + evaluation
runs/                 experiment outputs (not in git)
```

## Stages

| stage | what it does | writes |
|---|---|---|
| `1_chains.py` | three search-augmented chains s1, s2, s3 per statement (Wikipedia, or the statement's own context, below) (Qwen3.6-35B-A3B for s1 and s3, gpt-oss-20b for s2) | `statements.json`, `chains.json` |
| `2_claims.py` | the sub-claims each chain's conclusion rests on | `claims.json` |
| `3_verify.py` | on statements whose chains spread by more than 0.25 (and, with `verify.gate: spread+contradiction`, those below it whose chains contradict each other): (1) group the sub-claims into inconsistencies, (2) add crux facts no chain settled, (3) merge subjects that are the same fact, (4) write one question with candidate answers per subject, (5) one search loop per question gives every candidate a verdict and a truthfulness | `verify.json` |
| `4_layer2.py` | for each candidate answer the verifier left unsettled: rewrite it as a statement H, generate paraphrases with the RL generator, label their relation to H and score them | `layer2.json` |
| `5_judge.py` | one judge call per chain, every call with the same context (each chain's verdict and rationale, every question with its answers, their scores and who gave them): the chain's truthfulness, the probability that its verdict is right, used as its weight | `judge.json` |

Each stage writes `runs/<run>/<ds>/`, resumes where it stopped, and is run as
`python stages/<stage>.py <ds> --run runs/<run>`. Stages 3-5 take `--tag` to
keep several versions in one run.

An answer's truthfulness (`reccon/answer_scores.py`) is the verifier's when its
question was settled, and otherwise q_H: the HMM posterior (`layer2/hmm.py`)
over the paraphrases, with the verifier's truthfulness b(a) as the prior. A
chain's sub-claim has the score of the answer it gave, so the judge reads
answers and who gave them, not the sub-claims.

## Configuration

`configs/reccon.yaml` holds every setting, one section per stage. Every key of
a stage's section is also a flag of that stage (`--max_workers 8` overrides
`verify.max_workers`), and `--config` picks another file. Server addresses
read the environment: `JUDGE_URL`, `GPTOSS_URL`, `GEN_URL` and `BM25_URL`, with
`JUDGE_API_KEY` and so on for servers that need a key.

## Evaluation

`eval/evaluate.py` scores a run. The final estimate (`reccon` row) of a
statement stage 3 audited (chains spread by more than 0.25, and with
`verify.gate: spread+contradiction` also those below it whose chains
contradict each other) is the chains' own estimates weighted by the judge's
score for each chain, p̂ = Σ w_i p_i / Σ w_i; every other statement keeps the
chain mean.

It reports the paper's four metrics (x100) on the full, divergent and
contradiction-only sets: AUROC and PR-AUC with a hallucination (gold false) as
the positive class, Acc at p >= 0.5, and Brier. `--bootstrap 10000` adds the
paired bootstrap of ReCCon against the chain mean (95% interval, p-value);
several datasets at once also give the mean AUROC and a macro bootstrap:
```bash
python eval/evaluate.py factchd hover ifqa futurex --run runs/myrun --bootstrap 10000
```

## Sets with a context: RAGTruth and LongBench v2

These sets give each statement a context (`data/README.md`), and the pipeline
judges against it, never against Wikipedia. `search.default_backends` in
`configs/reccon.yaml` sets how each set reads its context:

| set | task | search backend | evaluation |
|---|---|---|---|
| `ragtruth` | grounded | `context_full`: the whole context in the prompt, no search | `eval/evaluate.py` |
| `longbench_v2_mcq` | mcq: LongBench v2's multiple choice, every option a statement, the answer the option with the highest score | chains `context_full`, stages 2-5 `context_own`: BM25 over the question's own document (below) | `eval/mcq_eval.py` |
| `longbench_v2_mcq_overflow` | the same, on the 175 questions (documents of 32K-128K tokens) the MIT chunk-retrieval baseline reports on | as `longbench_v2_mcq` | `eval/mcq_eval.py` |

```bash
bash run_pipeline.sh ragtruth runs/rt                                 # whole contexts
SEARCH_BACKEND=context_own bash run_pipeline.sh ragtruth runs/rt_rag   # the RAG setting
bash run_pipeline.sh longbench_v2_mcq runs/lb                         # judge MAX_LEN=262144, gpt-oss 131072
DATASETS="ragtruth longbench_v2_mcq" bash reproduce.sh
```

- `SEARCH_BACKEND` overrides the default for every stage of every set
  (`wiki`, `context_all`, `context_own`, `context_full`). A set with contexts
  refuses `wiki`, a set without refuses the others.
- `run_pipeline.sh` records each set's backend in `RUN/<ds>/search_backend`:
  a set goes on with the backend it started with, and refuses another.
- `run_pipeline.sh` evaluates an mcq set with `eval/mcq_eval.py` (results in
  `RUN/<ds>/mcq_results.json`), any other with `eval/evaluate.py`.
- **Documents longer than a model's window.** LongBench v2 documents run from
  about 10k to 4.5M tokens. Under `context_full` a document longer than the
  model's budget (`chains.full_context_tokens`: 225000 tokens for Qwen3.6,
  94000 for gpt-oss) keeps its first and last halves, LongBench v2's own rule
  (`pred.py`: `input_ids[:max_len//2] + input_ids[-max_len//2:]`, there on the
  whole prompt, here on the document, so the question and options stay whole).
  116 of the 502 documents exceed the Qwen3.6 budget, 259 the gpt-oss one. In
  `longbench_v2_mcq` only the chains read this way. The verifier and Layer 2
  (stages 3 and 4) search the whole document (`context_own`), so the audit can
  reach the omitted middle.
- Stage 1 checks under `context_full` that each server's window
  (vLLM's `max_model_len`) holds the documents at their budget, and stops if
  not. `ALLOW_SHORT_WINDOW=1` lets it cut them shorter instead.
  `reproduce.sh` starts the servers with the long windows when a set needs them.
- `SAMPLE` is a seeded random sample (`chains.sample_seed`). On an mcq set it
  samples questions, each with all four options.

## Servers

`reproduce.sh` starts these; to run them yourself:
- the judge, Qwen3.6-35B-A3B FP8 with tool calling, one replica per GPU behind a load balancer:
  ```bash
  GPU=0 PORT=18120 bash serving/serve_vllm.sh judge      # and so on per GPU
  python serving/lb_proxy.py --port 18097 --backend http://127.0.0.1:18120=1 ...
  ```
- gpt-oss-20b for chain s2: `GPU=2 PORT=18098 bash serving/serve_vllm.sh gptoss`
- the Layer-2 generator RyanFoxW/btprop-rl-w26-qwen3-8b at its pinned revision:
  `GPU=3 PORT=18081 bash serving/serve_vllm.sh generator`
- BM25 on port 8000: `bash serving/bm25/serve.sh` (building the index: `serving/bm25/README.md`)

The reported chains ran on OpenRouter (`JUDGE_URL` and `GPTOSS_URL` set to
`https://openrouter.ai/api/v1`); every later stage ran on the local judge.
