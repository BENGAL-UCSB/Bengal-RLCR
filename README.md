# BENGAL RLCR

Training, inference, and ReCCon integration for three probability interfaces: **Stage 1** chain truth, **Stage 3** candidate-answer truth, and **Stage 5** chain credibility. The editable [Evaluation 3 report](https://github.com/alexps9/Bengal-3nd-Eval) lives in its own Overleaf repository. Contact: s_peng@ucsb.edu.

| Task | Start here | Output |
|---|---|---|
| Train Stage 1/3/5 | [Training guide](BENGAL-RLCR-Boolean/README.md) | Exported model weights (hosted separately) |
| Run one model interface | [Component inference guide](delivery/INFERENCE.md) | ReCCon-compatible stage JSON |
| Prepare IFQA/OOD/LongBench and run all stages | [Evaluation guide](docs/EVALUATION.md) | Final ReCCon probabilities and metrics |
| Compare base and trained on one cohort | [Matched comparator](BTProp/eval/compare_runs.py) | Coverage, metrics, paired Brier interval |
| Replay archived IFQA result | [Delivery guide](delivery/README.md) | Same-cohort audit JSON |

The code is in [`BENGAL-RLCR-Boolean/`](BENGAL-RLCR-Boolean/) (GRPO training) and [`BTProp/`](BTProp/) (ReCCon stages, retrieval, and evaluation). [`delivery/`](delivery/) contains the inference/replay entry points, container recipes, and a weight manifest. [`reports/`](reports/RESULTS_INDEX.md) contains the compact result catalog and aggregate JSON evidence. Model weights, full datasets, archived generations, and retrieval indices are not committed.

## Minimal path through the code

1. Prepare the matching datasets, model weights, and ReCCon services. Use the [training preflight](BENGAL-RLCR-Boolean/scripts/check_train_setup.py) before a GPU training run.
2. Freeze an evaluation set with [`prepare_rlcr_inputs.py`](BTProp/eval/prepare_rlcr_inputs.py). The same records and evidence must be used for base and trained arms.
3. Run [`BTProp/run_rlcr.py`](BTProp/run_rlcr.py) once per arm with a separate run directory. It runs Stage 1, ReCCon Stages 2–4 with the Stage 3 probability scorer, then Stage 5 and the final evaluator.
4. Run [`compare_runs.py`](BTProp/eval/compare_runs.py) on those two runs. The comparator rejects different parseable statement sets unless `--allow-intersection` is explicit and records the exclusions.

The [IFQA audit](reports/raw_json/ifqa_full32_same_cohort_20261208.json) and [CPU replay code](BTProp/pipeline_v2/111_ifqa_same_cohort_report.py) verify archived outputs. That replay is different from new model inference. A full GPU ReCCon image has not been validated on the target environment; the [component image](delivery/Dockerfile.inference) runs one model interface at a time.
