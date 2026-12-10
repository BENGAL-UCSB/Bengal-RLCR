# BENGAL Evaluation 3 Technical Report

**Program:** IARPA BENGAL / IBM  
**Submission:** Third test and evaluation round, v3.0  
**Date:** December 9, 2026  
**Point of contact:** s_peng@ucsb.edu  
**Repository:** https://github.com/alexps9/Bengal (submission tag `v3.0`)

## 1. Technical Description of Research Innovation

**Evaluation 3's core research contribution is an RLCR-trained model for each of ReCCon's three probability interfaces, evaluated together on a fixed, matched IFQA cohort.** ReCCon checks a factual claim through three reasoning chains and retrieved evidence. Stage 1 estimates `P(claim true)` for each chain; Stage 3 estimates the truth of candidate answers to verification questions; Stage 5 estimates the probability that each chain's binary verdict is correct. Training uses group-relative policy optimization with probability-sensitive rewards, including Brier score. The selected configuration uses RLCR-JOINT-32B, RLCR-QA-32B, and RLCR-CRED-32B-v5 checkpoint 34 (`s034`), all based on Qwen3-32B.

When the three chain probabilities differ by more than 0.25, ReCCon uses the Stage 5 credibility weights to form `p_weighted = Σ(w_i p_i) / Σw_i`. Other pipeline components retain their native implementation. A failed probability parse retains the available native score rather than inserting 0.5.

## 2. Example use case

One IFQA claim asks whether, without Shikoku, a **Portuguese vessel** carrying missionaries would have avoided a 1596 shipwreck there. The archived verification record identifies the vessel as the **Spanish galleon San Felipe**, contradicting that premise; the claim's gold label is false. The all-native final `P(true)` was **0.894**. In the selected `s034` run, the three chains assigned `P(true)` values of **0.00, 1.00, and 0.05**; Stage 5 assigned credibility weights of **0.95, 0.00, and 0.95**. Reweighting reduced the final `P(true)` to **0.025**. This archived example shows the credibility mechanism on one claim; the cohort-level result is reported below.

## 3. Experimental Results and Metrics

We recomputed final ReCCon scores for the **1,262 IFQA claims shared** by the all-native and three-stage 32B archives, with identical gold labels. The 32B archive has 11 additional claims, excluded here. Brier is `100 × mean((p_true − y)²)` (lower is better); AUROC and accuracy are percentages, with accuracy thresholded at `p_true = 0.5`.

| Configuration | Claims | Brier ×100 ↓ | AUROC ↑ | Accuracy ↑ |
|---|---:|---:|---:|---:|
| All-native ReCCon | 1,262 | 10.381 | 93.716 | 86.133 |
| Three-stage 32B `s034` | 1,262 | **9.855** | 94.078 | **87.401** |
| Three-stage 32B `s038` | 1,262 | 9.972 | **94.164** | 87.005 |

Relative to all-native, `s034` changes Brier by **−0.526** and AUROC by **+0.363 percentage points**. A 10,000-resample paired bootstrap over claims gives a 95% interval of **[−2.029, +0.983]** for the Brier change. The interval includes zero. `s034` is the lowest-Brier three-stage candidate in this matched comparison; `s038` has the highest AUROC point estimate. The input hashes, cohort fingerprint, and recomputed metrics are in `ifqa_full32_same_cohort_20261208.json`; the replay code is `BTProp/pipeline_v2/111_ifqa_same_cohort_report.py`.

## 4. Self-assessment of Progress Towards Goals

| Research objective | Progress at Evaluation 3 |
|---|---|
| Train probability models for all three ReCCon interfaces | Completed Stage 1, Stage 3, and Stage 5 Qwen3-32B checkpoints; the selected weights are hosted at a pinned Hugging Face revision. |
| Improve final probability quality on a matched cohort | `s034` reduced observed Brier from 10.381 to 9.855 on the same 1,262 claims; the paired 95% interval crosses zero. |
| Establish a training-specific and transferable benefit | Untrained Qwen3-32B controls and a document-separated confirmation set remain to be evaluated. |

The comparison changes both base model and training, and IFQA was used during development. It therefore does not isolate an RLCR effect or establish a generalizable improvement. The GitHub repository contains the README, audit JSON, and replay code. A replay OCI image passed the GitHub Actions build/run workflow, but its artifact is not yet in the transfer folder. The three checkpoint sets are hosted separately; no weight bytes have been transferred into `Models/v3.0/`. A full GPU inference image has not been built or validated.

## 5. Plan for Next Period

Run untrained Qwen3-32B controls with the same prompts, decoding, and frozen IFQA cohort. Compare trained and untrained models at Stages 1, 3, and 5; then measure the integrated pipeline with parse coverage and paired uncertainty. Confirm the chosen setting on a document-separated set not used for tuning.

Transfer the checkpoint weights and replay image artifact, then build and validate a non-root, end-to-end inference image on the target six-A100 environment. Check model loading, `/output` files, resource use, and successful exit before updating the submitted results.
