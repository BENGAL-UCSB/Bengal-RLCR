# Evaluation 3 handoff

**Contact:** s_peng@ucsb.edu

**Repository:** [BENGAL-UCSB/Bengal-RLCR](https://github.com/BENGAL-UCSB/Bengal-RLCR)

**Technical report:** supplied as a PDF in the transfer package under `Results/v3.0/`.

**Complete result catalog:** [IFQA, OOD, and LongBench](../reports/RESULTS_INDEX.md)

## What this repository delivers

- [ReCCon pipeline](../BTProp/) and [Stage 1/3/5 training code](../BENGAL-RLCR-Boolean/).
- [Matched IFQA replay code](../BTProp/pipeline_v2/111_ifqa_same_cohort_report.py) and [audit JSON](../reports/raw_json/ifqa_full32_same_cohort_20261208.json). The audit aligns 1,262 complete claims with identical gold labels and records every input SHA-256. The selected three-stage setting has Brier ×100 of 9.855 versus 10.381 for all native; its paired 95% interval crosses zero.
- A [CPU replay image](Dockerfile.replay) for verifying the archived result, a [component inference entry point](INFERENCE.md), and a [full ReCCon integration guide](../docs/EVALUATION.md) for new IFQA, OOD, and LongBench runs.
- A [weight manifest](weights_manifest.json) with pinned sources and per-file checksums. The large weight files and archived generation files are separate artifacts.

The CPU replay verifies saved model outputs; it does not generate them. The component image runs one probability interface at a time. The integrated runner invokes retrieval and Layer 2 through the external ReCCon services, but has not been validated on the target GPU environment. The untrained base control has a runnable interface; no new GPU result is claimed here.

## Reproduce the reported IFQA result

Download the frozen inputs and verify them against the committed audit:

```bash
python3 delivery/fetch_inputs.py \
  --out /path/to/input \
  --manifest reports/raw_json/ifqa_full32_same_cohort_20261208.json
python3 BTProp/pipeline_v2/111_ifqa_same_cohort_report.py \
  --native /path/to/input/native --full32 /path/to/input/full32 \
  --out /path/to/ifqa_result.json
```

The output should match the committed audit JSON. The replay uses Python 3.11 standard-library modules and needs no GPU. The [replay container](Dockerfile.replay) runs as UID 1001 on `linux/amd64`, writes under `/output`, and can download the pinned inputs with `DOWNLOAD_INPUTS=1`. Allow at least 2 GiB RAM and 500 MB writable storage; the measured CPU replay took about eight seconds after the inputs were present. The [replay workflow](../.github/workflows/replay-image.yml) checks the container build and run.

## Transfer status

| Item | Status |
|---|---|
| Code, README, result catalog, and IFQA audit | In this GitHub repository |
| Editable report | In the separate Overleaf report repository |
| Archived IFQA input files | Hosted separately; `fetch_inputs.py` verifies all 11 files |
| Trained, untrained, and alternate Stage 5 weights | Hosted separately; exact files and SHA-256 values are in the manifest |
| CPU replay image | Build recipe and workflow in this repository; transfer the built image artifact separately |
| Stage 1/3/5 GPU inference image | Build recipe and entry point in this repository; target GPU build and run still require validation |
| Full ReCCon inference image | Requires the external judge, generator, and retrieval services plus integrated GPU validation |

The transfer layout is `Models/v3.0/`, `Data/v3.0/`, `Containers/v3.0/`, and `Results/v3.0/`, plus a root README. Run `prepare_transfer.py --inputs /path/to/verified/ifqa --stage1-input /path/to/ifqa_stage1_input.parquet --out /path/to/transfer --report-pdf /path/to/report.pdf` to write both container recipes and the source build context, the frozen inputs, report, audit, weight manifest, and SHA-256 lists. Optional `--report-docx`, `--report-tex`, `--image-tar`, and `--inference-image-tar` include the corresponding files when available. The transfer script never puts model weight bytes in GitHub.
