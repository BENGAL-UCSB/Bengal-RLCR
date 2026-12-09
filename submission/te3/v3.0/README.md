# Evaluation 3 submission handoff

**Point of contact:** s_peng@ucsb.edu  
**Version:** v3.0  
**Technical report:** [REPORT.md](REPORT.md)

## What can be verified now

The GitHub repository contains the [pipeline](../../../BTProp/), [training code](../../../BENGAL-RLCR-Boolean/), [same-cohort replay script](../../../BTProp/pipeline_v2/111_ifqa_same_cohort_report.py), and [reported result JSON](../../../reports/raw_json/ifqa_full32_same_cohort_20261208.json). The replay uses archived model outputs, so **no GPU or model weights are needed for this one result check**. It does not regenerate those outputs by inference.

The input files come from the `Alexps9yyy/rlcr4reccon` Hugging Face model repository's `eval_runs/` tree, pinned to revision `9e8a3e1fde7ef381ed4f484601083c54c8f95c6e`. Arrange them as follows; the expected SHA-256 of each file is recorded in the audit JSON above.

```text
native/
  statements.json  chains.json  verify.json  layer2.json  judge.json
full32/
  statements.json  chains.json  verify.json  layer2.json
  judge_32b_v5_s034.json  judge_32b_v5_s038.json
```

The native files correspond to `eval_runs/e1_native/run/ifqa/`, except `judge.json` from `eval_runs/e1e2e3/run/ifqa/`. Full 32B statements and chains come from `eval_runs/reccon_joint_32b/ifqa/`; `verify.json` comes from `eval_runs/ifqa_qa_32b/ifqa/verify.json`; `layer2.json` is the native Layer 2 output; the two judge files are the archived full 32B v5 checkpoint outputs. Verify against the recorded hashes before treating an assembly as equivalent.

From the repository root, run:

```bash
python3 BTProp/pipeline_v2/111_ifqa_same_cohort_report.py \
  --native /path/to/native --full32 /path/to/full32 \
  --out /path/to/output/ifqa_full32_same_cohort.json
```

The expected result file is `ifqa_full32_same_cohort.json`, containing cohort counts, metrics, paired Brier intervals, and input hashes. On the archived inputs, it must match the committed audit JSON byte for byte. The replay is CPU-only, uses Python 3.11 standard-library modules, and writes only to the path passed as `--out`. There are no expected non-fatal warnings. A missing or mismatched input is an error.

The [replay container recipe](Dockerfile.replay) provides a non-root `linux/amd64` path for the same check. Build from the repository root. The container can download the pinned public inputs itself; mount a writable `/output` volume for UID 1001:

```bash
docker build --platform linux/amd64 -f submission/te3/v3.0/Dockerfile.replay -t bengal-rlcr-replay:3.0 .
docker run --rm --platform linux/amd64 \
  -e DOWNLOAD_INPUTS=1 -v /writable/output:/output bengal-rlcr-replay:3.0
```

Alternatively, extract the separate `Data/v3.0/ifqa_replay_inputs_v3.0.tar.gz` archive into `/writable/output/input` and run the same command without `-e DOWNLOAD_INPUTS=1`. The container's entry point is `python3 /app/replay_entrypoint.py`. `INPUT_ROOT` defaults to `/output/input`, `RESULT_FILE` defaults to `/output/ifqa_full32_same_cohort.json`, and `DOWNLOAD_INPUTS` defaults to `0`. Both paths must remain under `/output`. It validates all 11 input SHA-256 hashes and the final JSON against the committed audit, returns exit code 0 on success, and returns non-zero on error. Download or checksum failures are fatal. This image does not use `MODEL_PATH`, `MODEL_NAME`, or `API_BASE_URL` because it performs no model inference.

The single expected result file is `/output/ifqa_full32_same_cohort.json`. With `DOWNLOAD_INPUTS=1`, the container also writes the 11 source files under `/output/input/`. There are no expected non-fatal warnings. A writable mount must allow UID 1001 to create these files. An `linux/amd64` build and full container run are checked by the [replay image workflow](../../../.github/workflows/replay-image.yml); the workflow archives the image and its SHA-256 checksum for transfer.

## Model and dataset information

- **Native reference:** ReCCon's archived three-chain pipeline. Its original inference setup uses Qwen3.6-35B-A3B, gpt-oss-20b, a Layer 2 generator, and retrieval services; see the [pipeline README](../../../BTProp/README.md).
- **Trained candidate:** Stage 1 `RLCR-JOINT-32B`, Stage 3 `RLCR-QA-32B`, Stage 5 `RLCR-CRED-32B-v5/checkpoint-34`, all based on Qwen3-32B. The saved outputs are sufficient for the matched replay; full inference needs the separate checkpoint weights and services.
- **Dataset:** IFQA factual statements with binary truth labels. The replay evaluates only the 1,262 statements shared by native and full 32B archives, with no label disagreements. It excludes 11 full-32B-only statements.

The selected trained checkpoints are hosted in the public Hugging Face repository `Alexps9yyy/rlcr4reccon` at revision `9e8a3e1fde7ef381ed4f484601083c54c8f95c6e`. The three subdirectories below each contain approximately 65.5 GB of model files. These are separate model artifacts; they are **not** inside the replay image or this GitHub repository.

| Interface | Hugging Face subdirectory |
|---|---|
| Stage 1 | `models/RLCR-JOINT-32B-opt` |
| Stage 3 | `models/RLCR-QA-32B-opt` |
| Stage 5 `s034` | `models/RLCR-CRED-32B-opt-s034` |

## LANL packaging status

The supplied code requirements call for an OCI container with `linux/amd64` architecture, non-root execution, a clean exit code, `/output` writes, documented environment variables, and hardware requirements. **The replay image is not an end-to-end inference submission. No Evaluation 3 inference image has been built or validated.** The published model repository and this GitHub repository should be checked for the exact checkpoint files and licenses before transfer.

| Replay resource | Declaration |
|---|---|
| GPU required / number | No / 0 |
| Minimum VRAM per GPU | Not applicable |
| Multi-node | No |
| CUDA and NVIDIA driver | Not applicable |
| System RAM | At least 2 GiB; the local replay peaked at 1.19 GB resident memory |
| Storage in `/output` | At least 500 MB for the extracted inputs and result; allow more for the optional downloaded archive |
| Model weights | None for replay; archived model outputs are the inputs |
| Expected runtime | About 8 seconds after inputs are present on the measured host; budget up to 15 minutes when downloading from the Hub |
| Stateless between runs | Yes, given the same pinned inputs |

Full inference GPU count, minimum VRAM, CUDA version, RAM, storage, runtime, and statelessness are **not yet validated on LANL's six A100 80 GB environment**. Do not fill these from the replay requirements.

The submission structure requested by LANL is `Models/v3.0/`, `Data/v3.0/`, `Containers/v3.0/`, and `Results/v3.0/`, with SHA-256 checksums alongside every uploaded artifact and a README listing expected output filenames. The report and audit JSON belong in `Results/v3.0/`; the 11 archived input files belong in a single `Data/v3.0/` archive, with SHA-256 manifests alongside both. These transfer artifacts are distributed separately from this public code repository. Model weights and a built, validated inference image still need to be supplied in `Models/v3.0/` and `Containers/v3.0/` before claiming a complete model submission.

After downloading or extracting the 11 verified replay inputs, prepare the versioned transfer folders with:

```bash
python3 submission/te3/v3.0/prepare_transfer.py \
  --inputs /path/to/replay-inputs --out /path/to/transfer
```

Optionally pass `--image-tar /path/to/bengal-rlcr-replay-3.0.tar` after downloading the GitHub Actions image artifact. The script checks every source hash before packaging and writes `SHA256SUMS.txt` beside the files in each versioned folder. The `Models/v3.0/` folder records the hosted weight locations; it contains no weights until they are transferred separately.

| Evaluation 3 item | Current state |
|---|---|
| GitHub code and README | Present in this repository |
| Five-section technical report and audit JSON | Present in `submission/te3/v3.0/REPORT.md` and `reports/raw_json/` |
| Archived-input replay | Python entry point verified locally; OCI image build and run are checked by GitHub Actions |
| Model weights | Exact hosted subdirectories identified above; transfer to `Models/v3.0/` remains separate |
| Full trained-model inference image | Not built or validated; the replay image is not a substitute |
| Drive upload and SHA-256 manifests | Prepare the `Data`, `Containers`, `Models`, and `Results` folders for the PI's shared Drive; no Drive upload is implied by this GitHub repository |
