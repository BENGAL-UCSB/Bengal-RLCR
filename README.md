# BENGAL RLCR evaluation code

This repository contains the ReCCon fact verification pipeline and the RLCR training code for its three probability interfaces. The [IFQA, OOD, and LongBench results index](reports/RESULTS_INDEX.md) includes every archived result family in those evaluation areas, with the cohort and evidence level stated for each. The editable [Evaluation 3 report](https://github.com/alexps9/Bengal-3nd-Eval) is maintained in its own Overleaf repository. The [submission handoff](submission/te3/v3.0/README.md) identifies the exact result, input artifacts, and remaining packaging work. Contact: s_peng@ucsb.edu.

| Component | Location | Role |
|---|---|---|
| ReCCon pipeline and evaluation | [`BTProp/`](BTProp/) | Generates three chains, verifies disputed facts, judges chain credibility, and computes final statement probabilities. |
| RLCR training | [`BENGAL-RLCR-Boolean/`](BENGAL-RLCR-Boolean/) | Trains the Stage 1 chain, Stage 3 answer, and Stage 5 credibility models. |
| Matched IFQA analysis | [`BTProp/pipeline_v2/111_ifqa_same_cohort_report.py`](BTProp/pipeline_v2/111_ifqa_same_cohort_report.py) | Recomputes archived all native and full 32B results on the same statements. |
| Audit result | [`reports/raw_json/ifqa_full32_same_cohort_20261208.json`](reports/raw_json/ifqa_full32_same_cohort_20261208.json) | Metrics, input checksums, cohort fingerprint, and paired uncertainty interval. |
| Model inference | [`submission/te3/v3.0/INFERENCE.md`](submission/te3/v3.0/INFERENCE.md) | Runs an untrained base or a trained Stage 1, Stage 3, or Stage 5 model on frozen inputs. |
| Weight manifest | [`submission/te3/v3.0/weights_manifest.json`](submission/te3/v3.0/weights_manifest.json) | Pins separately hosted model files and checksums. |

The matched analysis is an **offline replay of archived model outputs**. A separate [inference container recipe](submission/te3/v3.0/Dockerfile.inference) invokes model weights for one probability interface at a time. Model weights, large evaluation outputs, and a validated full ReCCon inference image are separate submission artifacts; the GitHub code alone is not a complete LANL model submission.

## Verification

The archived IFQA replay reproduces `reports/raw_json/ifqa_full32_same_cohort_20261208.json` byte for byte. On the curated source snapshot, 28 ReCCon tests passed, and 201 RLCR tests passed with 21 dataset-dependent skips. The separate archived evaluation inputs are not committed to this public repository.

The [Evaluation 3 handoff](submission/te3/v3.0/README.md) gives the container entry point, environment variables, result filenames, resource estimate, and transfer layout. A successful replay verifies the reported metrics from frozen model outputs; a full model inference submission also needs trained weights and a separate, validated inference image.
