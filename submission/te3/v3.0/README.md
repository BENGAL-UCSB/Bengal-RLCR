# Evaluation 3 handoff

**Contact:** s_peng@ucsb.edu

**Repository:** [alexps9/Bengal-RLCR](https://github.com/alexps9/Bengal-RLCR)

**Technical report:** [Overleaf source](https://github.com/alexps9/Bengal-3nd-Eval/tree/evaluation3-overleaf) (export the submission PDF from that project)

**Complete result catalog:** [IFQA, OOD, and LongBench](../../../reports/RESULTS_INDEX.md)

## What this repository delivers

- [ReCCon pipeline](../../../BTProp/) and [Stage 1/3/5 training code](../../../BENGAL-RLCR-Boolean/).
- [Matched IFQA replay code](../../../BTProp/pipeline_v2/111_ifqa_same_cohort_report.py) and [audit JSON](../../../reports/raw_json/ifqa_full32_same_cohort_20261208.json). The audit aligns 1,262 complete claims with identical gold labels and records every input SHA-256. The selected three-stage setting has Brier ×100 of 9.855 versus 10.381 for all native; its paired 95% interval crosses zero.
- A [CPU replay image](Dockerfile.replay) for verifying the archived result, plus a [real model inference entry point](INFERENCE.md) for Stage 1, Stage 3, or Stage 5 on frozen inputs. The latter accepts an untrained base or a trained model through `MODEL_PATH`.
- A [weight manifest](weights_manifest.json) with pinned sources and per-file checksums. The large weight files and archived generation files are separate artifacts.

The CPU replay verifies saved model outputs; it does not generate them. The model inference entry point runs one probability interface at a time. It does not run retrieval or Layer 2, so the repository does not yet provide a validated full ReCCon inference image. The untrained 32B control has a runnable interface, but no new GPU result is claimed here.

## Reproduce the reported IFQA result

Download the frozen inputs and verify them against the committed audit:

```bash
python3 submission/te3/v3.0/fetch_inputs.py \
  --out /path/to/input \
  --manifest reports/raw_json/ifqa_full32_same_cohort_20261208.json
python3 BTProp/pipeline_v2/111_ifqa_same_cohort_report.py \
  --native /path/to/input/native --full32 /path/to/input/full32 \
  --out /path/to/ifqa_result.json
```

The output should match the committed audit JSON. The replay uses Python 3.11 standard-library modules and needs no GPU. The [replay container](Dockerfile.replay) runs as UID 1001 on `linux/amd64`, writes under `/output`, and can download the pinned inputs with `DOWNLOAD_INPUTS=1`. Allow at least 2 GiB RAM and 500 MB writable storage; the measured CPU replay took about eight seconds after the inputs were present. The [replay workflow](../../../.github/workflows/replay-image.yml) checks the container build and run.

## Transfer status

| Item | Status |
|---|---|
| Code, README, result catalog, and IFQA audit | In this GitHub repository |
| Editable report | In the separate Overleaf report repository |
| Archived IFQA input files | Hosted separately; `fetch_inputs.py` verifies all 11 files |
| Trained and untrained weights | Hosted separately; exact files and SHA-256 values are in the manifest |
| CPU replay image | Build recipe and workflow in this repository; transfer the built image artifact separately |
| Stage 1/3/5 GPU inference image | Build recipe and entry point in this repository; target GPU build and run still require validation |
| Full ReCCon inference image | Requires retrieval, Layer 2, and integrated GPU validation |

The transfer layout is `Models/`, `Data/`, `Containers/`, and `Results/`, each under the evaluation folder. Export the report PDF from Overleaf, then run `prepare_transfer.py --inputs /path/to/input --out /path/to/transfer --report-pdf /path/to/report.pdf` to create the data archive, copy the PDF, add the audit and weight manifest, and write SHA-256 lists. Pass `--image-tar` to include a separately built replay image. The transfer script never places model weights into GitHub.
