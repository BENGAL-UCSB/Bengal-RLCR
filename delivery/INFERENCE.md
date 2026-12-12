# Stage 1, Stage 3, and Stage 5 model inference

This entry point runs one probability interface using locally mounted Qwen3-32B weights. It supports the untrained base and the trained Stage 1, Stage 3, and Stage 5 models on frozen IFQA, OOD, or LongBench inputs. It does not execute retrieval, claim extraction, or Layer 2. For the full ReCCon path, use the [integration guide](../docs/EVALUATION.md). The [archived-output replay](README.md) is a separate CPU-only check of the reported IFQA metrics.

## Weights

[`weights_manifest.json`](weights_manifest.json) lists the base, three selected trained weight sets, and the alternate Stage 5 model behind the second IFQA row. The labels are `base`, `stage1`, `stage3`, `stage5`, and `stage5_alternate`. It pins the Hugging Face repositories and revisions and records every file's size and SHA-256. Weight files are separate from GitHub and from the inference image. After downloading them into a model transfer folder, verify the files with:

```bash
python3 delivery/verify_weights.py --root /path/to/Models
```

The verifier expects the base files under `Models/base_qwen3_32b` and the trained files under `Models/trained`, using the paths in the manifest. Each model is approximately 65.5 GB. `build_weights_manifest.py` regenerates the manifest from the pinned source definitions when an intentional update is needed.

## Run one interface

Build from the repository root:

```bash
docker build --platform linux/amd64 -f delivery/Dockerfile.inference -t bengal-inference:3.0 .
```

Mount the verified weights read-only and a writable `/output` directory. Choose `INFER_STAGE=stage1`, `stage3`, or `stage5`; set `MODEL_PATH` to the local directory containing that model's `config.json`.

```bash
docker run --rm --platform linux/amd64 --gpus all --ipc=host \
  -e INFER_STAGE=stage1 -e MODEL_PATH=/models/stage1 -e TP=2 \
  -v /path/to/selected/model:/models/stage1:ro \
  -v /path/to/writable/output:/output bengal-inference:3.0
```

Run the same stage again with the untrained base path to make a component-level control. Use a fresh `/output/run` for each model so resumable batches and generated files cannot mix. Keep the frozen inputs, prompt settings, and evaluation cohort identical. In Stage 3, both models must read the same original verifier `verify.json`: the rescorer copies each input `truthfulness` into `truthfulness_orig` and retains the input value when a belief cannot be parsed. Do not use an already rescored `verify.json` as the base input. `TP` is the number of visible GPUs used for tensor parallelism; `GPU_UTIL` defaults to 0.80. The image runs as UID 1001 on `linux/amd64`. Two 80 GB GPUs and at least 160 GB host RAM are the intended starting resource envelope for one model. These resource and runtime estimates still require a GPU run on the target environment.

| Stage | Frozen input under `/output/input` | Output under `/output/run/$DATASET` |
|---|---|---|
| Stage 1 | `stage1.jsonl` or `$DATASET_joint.jsonl` (legacy Parquet also works), with `statement`, `root_gold`, and `evidence`; optional `native/chains.json` fallback | `statements.json`, `chains.json`, and generation manifest |
| Stage 3 | `run/$DATASET/verify.json` with questions, candidates, and evidence | `verify.json` and resumable batch files |
| Stage 5 | `run/$DATASET/{statements,chains,verify,layer2}.json`; optional `native/judge.json` fallback | `judge_model.json` and `/output/results/results.json` |

The frozen Stage 1 IFQA evidence input is `Data/v3.0/ifqa_stage1_input.parquet` in the transfer package, SHA-256 `f2168382d39cd763b15791de0c986d784088b8c676cbe4cfff383343293154c6`. It is the pinned Hub file `Alexps9yyy/rlcr4reccon/data/ifqa-joint-ctx/hf_files/test-00000-of-00001.parquet` at revision `9e8a3e1fde7ef381ed4f484601083c54c8f95c6e`. Copy it to `/output/input/ifqa_joint.parquet` before Stage 1 inference. For Stage 3 or Stage 5 on the archived IFQA outputs, first use `fetch_inputs.py` to download and verify the frozen files against the committed audit. Then prepare a fresh input directory:

```bash
python3 delivery/prepare_inference_inputs.py \
  --archive-root /path/to/verified/archive --arm full32 --stage stage3 \
  --out /path/to/writable/output/input/run/ifqa
```

Change `--stage` to `stage5` for the Stage 5 control. The Stage 3 helper restores the original verifier scores from `truthfulness_orig` before either model is run; the Stage 5 helper preserves the frozen verification context. Use [`prepare_rlcr_inputs.py`](../BTProp/eval/prepare_rlcr_inputs.py) to produce `stage1.jsonl` for other datasets. For Stage 5, supply a native fallback judge only if it was generated for these exact chains. The archive does not contain such a judge for every model arm.

The default dataset name is `ifqa`. `DATASET`, `INPUT_ROOT`, `RUN_ROOT`, `STAGE1_INPUT`, and `RESULT_DIR` can override the defaults; paths must remain under `/output`. `RESULT_DIR` is a directory containing `results.json` and `results.md`. A failed command exits nonzero. Stage 1 uses three fixed seeds and the same prompt/decoding for base and trained runs. Stage 3 and Stage 5 use their frozen candidate or chain context. All stages write resumable batches. When a score fails to parse, a configured native score is retained; no generic 0.5 is inserted.

The [same-cohort IFQA audit](../reports/raw_json/ifqa_full32_same_cohort_20261208.json) identifies the 1,262 complete claims used in the technical report. The direct model evaluator may cover a different number of claims; compare its generated `judge_model.json` with the archived result using [`111_ifqa_same_cohort_report.py`](../BTProp/pipeline_v2/111_ifqa_same_cohort_report.py) and `--base-cred-judge /path/to/judge_model.json` to enforce the matched cohort. Stage-specific base controls must report parse coverage. A fully untrained end-to-end system would also need to regenerate the downstream ReCCon stages from base Stage 1 chains. No new GPU result is asserted by this interface or its build checks.
