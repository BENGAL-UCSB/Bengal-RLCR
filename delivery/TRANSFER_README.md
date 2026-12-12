# BENGAL Evaluation 3 transfer

Contact: s_peng@ucsb.edu

Code: https://github.com/BENGAL-UCSB/Bengal-RLCR
Code commit in this package: `__CODE_COMMIT__`

This folder is the local T&E handoff. `Results/v3.0/` contains the report PDF and the matched IFQA audit. The PDF's §3.1 can be checked with the CPU replay. Its §3.2–3.4 summarize archived OOD and LongBench studies; the package does not include every raw generation needed to rerun those studies. `Data/v3.0/` contains the 11 checked IFQA replay JSON files and the frozen Stage 1 IFQA Parquet input. `Models/v3.0/` contains exact weight sources and SHA-256 checksums; the large weight bytes are hosted separately. `Containers/v3.0/` contains both Dockerfiles, a Compose file, and a source build context. Each folder has `SHA256SUMS.txt`. Verify checksums after transfer with `shasum -a 256 -c SHA256SUMS.txt` from the relevant folder.

## Build and run

From the transfer root, unpack the code snapshot and build both Linux AMD64 images:

```bash
mkdir -p Containers/v3.0/build-context
tar -xzf Containers/v3.0/build-context.tar.gz -C Containers/v3.0/build-context
docker build --platform linux/amd64 -f Containers/v3.0/build-context/delivery/Dockerfile.replay -t bengal-rlcr-replay:3.0 Containers/v3.0/build-context
docker build --platform linux/amd64 -f Containers/v3.0/build-context/delivery/Dockerfile.inference -t bengal-inference:3.0 Containers/v3.0/build-context
```

Extract `Data/v3.0/ifqa_replay_inputs_v3.0.tar.gz` under a writable host `output/input` directory. The replay requires no model weights:

```bash
mkdir -p output/input
tar -xzf Data/v3.0/ifqa_replay_inputs_v3.0.tar.gz -C output/input
chmod 777 output
docker run --rm --platform linux/amd64 -v "$PWD/output:/output" bengal-rlcr-replay:3.0
```

The replay writes `/output/ifqa_full32_same_cohort.json` and exits nonzero on a hash or metric mismatch. Compare it with `Results/v3.0/ifqa_full32_same_cohort_20261208.json`. `INPUT_ROOT` defaults to `/output/input`; `RESULT_FILE` defaults to the path above; `DOWNLOAD_INPUTS=0` uses the bundled input, while `1` downloads the pinned files.

For Stage 1 model inference, copy `Data/v3.0/ifqa_stage1_input.parquet` to `output/input/ifqa_joint.parquet`. Its SHA-256 is `f2168382d39cd763b15791de0c986d784088b8c676cbe4cfff383343293154c6`. Mount one verified 32B model directory read-only:

```bash
cp Data/v3.0/ifqa_stage1_input.parquet output/input/ifqa_joint.parquet
docker run --rm --platform linux/amd64 --gpus all --ipc=host \
  -e INFER_STAGE=stage1 -e DATASET=ifqa -e MODEL_PATH=/models/selected -e TP=2 \
  -v "$PWD/output:/output" -v /host/verified/stage1:/models/selected:ro \
  bengal-inference:3.0
```

This writes `/output/run/ifqa/statements.json`, `chains.json`, and `joint_generation_manifest.json`. Stage 3 accepts the frozen `/output/input/run/ifqa/verify.json` and writes `/output/run/ifqa/verify.json`; Stage 5 accepts `/output/input/run/ifqa/{statements,chains,verify,layer2}.json` and writes `/output/run/ifqa/judge_model.json` plus `/output/results/{results.json,results.md}`. Use `delivery/prepare_inference_inputs.py` in the extracted build context to stage archived inputs for Stage 3/5. Set `INFER_STAGE=stage3` or `stage5` and mount that model at `MODEL_PATH`. The full ReCCon stages also need the separately operated judge, generator, and retrieval endpoints in `BTProp/configs/reccon.yaml`; these two images do not run those services.

## Environment and resources

| Image | GPU | RAM | CUDA | `/output` space | Runtime | Between runs |
|---|---|---:|---|---:|---|---|
| `bengal-rlcr-replay:3.0` | None | 2 GiB | Not applicable | 500 MiB minimum | About 8 seconds after extraction on the measured CPU setup | Clean run; existing output can be overwritten |
| `bengal-inference:3.0` | 2 NVIDIA A100 80 GB per model; one node | 160 GiB minimum; 8 CPU cores suggested | 12.8.1 image base | 20 GiB planning allowance per arm, plus read-only model mount | Not measured on T&E hardware; reserve a long-running GPU slot | Use a fresh output directory per arm; Stage 1 can resume in the same directory |

The inference image uses the CUDA 12.8.1 base specified by the pinned [vLLM source Dockerfile](https://github.com/vllm-project/vllm/blob/v0.9.1/docker/Dockerfile). It runs as UID 1001. `/output` must be writable by that UID. The 32B models are about 65.5 GB each. `TP` defaults to 2, `GPU_UTIL` to 0.80, `BOOTSTRAP` to 10000, `DATASET` to `ifqa`, `INPUT_ROOT` to `/output/input`, `RUN_ROOT` to `/output/run`, and `RESULT_DIR` to `/output/results`. `STAGE1_INPUT` can select another frozen JSONL or Parquet file under `/output`. `MODEL_PATH` has no default: set it to the mounted local model directory containing `config.json`. For complete ReCCon runs, `JUDGE_URL`, `GPTOSS_URL`, `GEN_URL`, and `BM25_URL` override the configured service endpoints; the component image does not use them. These images do not accept `MODEL_NAME` or `API_BASE_URL` because they load local model weights.

The GPU entry point creates its home, temporary, Hugging Face, vLLM, and Torch compiler caches under `/output`. The build and code live under `/app`. No writable cache is intentionally placed elsewhere. This has been inspected in code but still needs a target GPU runtime check. The replay has no expected nonfatal warnings. The GPU image may print library deprecation or performance warnings; only a zero exit status with the expected output files counts as success. Missing scores, hash mismatches, and nonzero exits are failures, not expected warnings.

## Data and model provenance

Stage 1's IFQA evidence was retrieved in advance by BM25 from the Wikipedia index and frozen in the supplied Parquet. Native Stage 1 may search that index during generation, so a system-level IFQA difference does not isolate training. The Parquet is pinned to `Alexps9yyy/rlcr4reccon`, revision `9e8a3e1fde7ef381ed4f484601083c54c8f95c6e`, path `data/ifqa-joint-ctx/hf_files/test-00000-of-00001.parquet`. The `Models/v3.0/weights_manifest.json` lists the base model, trained Stage 1/3/5, and alternate Stage 5 model behind the second IFQA row. Run `python3 delivery/verify_weights.py --root /path/to/Models` from the extracted build context after downloading the weights. If only the selected IFQA setting is needed, verify the four corresponding labels; the alternate is optional.

The full evaluation record files are described in the extracted code's `BTProp/data/README.md`. The report's OOD and LongBench aggregate tables are contextual evidence; their source artifacts and long documents are not all present in this transfer.
