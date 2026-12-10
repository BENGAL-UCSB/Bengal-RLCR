# BENGAL Evaluation 3 Technical Report

**Program:** IARPA BENGAL / IBM  
**Submission:** Third test and evaluation round, v3.0  
**Date:** December 9, 2026  
**Point of contact:** s_peng@ucsb.edu

## 1. Technical Description of Research Innovation

ReCCon evaluates a factual claim through three reasoning chains, checks disputed facts against retrieved evidence, and produces a probability that the claim is true. Reinforcement Learning with Calibration Rewards (RLCR) trains Qwen3-32B models for three probability interfaces: Stage 1 estimates `P(claim true)` for each chain; Stage 3 estimates the truth of candidate answers to verification questions; Stage 5 estimates the probability that each chain's binary verdict is correct. Training uses group-relative policy optimization with probability-sensitive rewards, including Brier score. The selected configuration uses RLCR-JOINT-32B, RLCR-QA-32B, and RLCR-CRED-32B-v5 checkpoint 34 (`s034`).

When the three chain probabilities differ by more than 0.25, ReCCon uses the Stage 5 credibility weights to form `p_weighted = Σ(w_i p_i) / Σw_i`. Other pipeline components retain their native implementation. A failed probability parse retains the available native score rather than inserting 0.5.

## 2. Example use case

An IFQA claim asks whether adding 500 seats to Panther Field would bring its capacity to 2,000. ReCCon generates three assessments of the claim. If they disagree, it verifies the disputed capacity against retrieved evidence; Stage 3 scores candidate answers to that question, and Stage 5 estimates which chain verdicts are reliable. The output is a final truth probability with the chain and verification records available for review.

## 3. Experimental Results and Metrics

We recomputed final ReCCon scores for the **1,262 IFQA claims shared** by the all-native and three-stage 32B archives, with identical gold labels. The 32B archive has 11 additional claims, excluded here. Brier is `100 × mean((p_true − y)²)` (lower is better); AUROC and accuracy are percentages, with accuracy thresholded at `p_true = 0.5`.

| Configuration | Claims | Brier ×100 ↓ | AUROC ↑ | Accuracy ↑ |
|---|---:|---:|---:|---:|
| All-native ReCCon | 1,262 | 10.381 | 93.716 | 86.133 |
| Three-stage 32B `s034` | 1,262 | **9.855** | 94.078 | **87.401** |
| Three-stage 32B `s038` | 1,262 | 9.972 | **94.164** | 87.005 |

Relative to all-native, `s034` changes Brier by **−0.526** and AUROC by **+0.363 percentage points**. A 10,000-resample paired bootstrap over claims gives a 95% interval of **[−2.029, +0.983]** for the Brier change. The interval includes zero. `s034` is the lowest-Brier three-stage candidate in this matched comparison; `s038` has the highest AUROC point estimate. The input hashes, cohort fingerprint, and recomputed metrics are in `ifqa_full32_same_cohort_20261208.json`; the replay code is `BTProp/pipeline_v2/111_ifqa_same_cohort_report.py`.

## 4. Self-assessment of Progress Towards Goals

We trained models for all three interfaces and completed a same-cohort comparison of the integrated configuration. The observed Brier, AUROC, and accuracy favor `s034` over all-native ReCCon, but the Brier interval crosses zero. IFQA was also used during development, so this is a candidate result rather than independent confirmation.

The comparison changes both model family and RLCR training. It cannot attribute the observed difference to training alone. An untrained Qwen3-32B control on the same inputs is still needed. The archived-output replay reproduces these metrics; a GPU-validated, end-to-end inference container remains outstanding.

## 5. Plan for Next Period

Run the untrained Qwen3-32B control with the same prompts, decoding, and frozen IFQA cohort. Compare untrained and trained models at Stages 1, 3, and 5, then measure the integrated pipeline with parse coverage and paired uncertainty. Confirm the selected setting on a document-separated set not used for tuning.

Complete weight transfer and validate a non-root OCI inference image on the target six-A100 environment, including model loading, `/output` files, resource use, and successful exit. Update the submission only with results reproduced by that image.
