# BENGAL Evaluation 3 Technical Report

**Team:** BENGAL RLCR  
**Evaluation window:** 3, submission revision 0  
**Date:** December 9, 2026

This report evaluates whether reinforcement learning with a proper probability scoring objective improves a multi-stage fact verification system. The strongest **currently auditable end-to-end IFQA candidate** is a three-stage Qwen3-32B configuration. On 1,262 identical statements, its Brier score is 9.855 versus 10.381 for the native ReCCon pipeline. The paired uncertainty interval includes zero, so this is a promising point estimate rather than a confirmed calibration gain.

## 1. Technical Description of Research Innovation

ReCCon assesses a statement with three independently generated, evidence-seeking reasoning chains. Our RLCR models target three probability interfaces: **Stage 1**, each chain's probability that the statement is true; **Stage 3**, the truthfulness of candidate answers to disputed factual questions; and **Stage 5**, the probability that a chain's verdict is correct after reviewing the verification evidence. RLCR uses group-relative policy optimization with a Brier-based reward, which penalizes confident errors as well as incorrect binary decisions.

For chains whose truth probabilities differ by more than 0.25, the system combines them as \(p_{\mathrm{final}}=\sum_i w_i p_i / \sum_i w_i\), where \(p_i\) is a chain's estimate and \(w_i\) is its Stage 5 credibility weight. The pipeline also checks contradictions that occur without a large probability spread. The selected archived candidate uses `RLCR-JOINT-32B`, `RLCR-QA-32B`, and `RLCR-CRED-32B-v5/checkpoint-34` (`s034`). When a trained belief cannot be parsed, the integration retains the original verifier score rather than assigning 0.5.

## 2. Example use case

An archived IFQA item asks whether adding 500 seats to Panther Field would bring its capacity to 2,000. A verifier must establish the original capacity, check the arithmetic, and express its confidence in the resulting claim. Three chains first assess it independently. If they disagree, ReCCon retrieves evidence for the disputed premises, scores the competing answers, and estimates which chains are credible. The analyst receives a final probability and the chain and verification records needed to inspect the decision. This example illustrates the workflow; the aggregate experiment below measures its reliability.

## 3. Experimental results and metrics

The primary comparison uses the **same 1,262 IFQA statements with the same gold labels** for every row. The archived full 32B run contains 11 additional statements, which were excluded; there were no gold-label conflicts on the intersection. Brier is \(100\times\mathrm{mean}(p_{\mathrm{true}}-y)^2\), so lower is better. AUROC uses false statements as the positive class; accuracy uses a 0.5 truth threshold.

| Final ReCCon configuration | Matched statements | Brier ×100 ↓ | AUROC ↑ | Accuracy ↑ |
|---|---:|---:|---:|---:|
| All native | 1,262 | 10.381 | 93.716 | 86.133% |
| Full 32B `s034` | 1,262 | **9.855** | 94.078 | **87.401%** |
| Full 32B `s038` | 1,262 | 9.972 | **94.164** | 87.005% |

For `s034` versus all native, the paired Brier change is **−0.526** on the 0–100 scale; a 10,000-draw statement-level paired bootstrap gives a 95% interval of **[−2.029, +0.983]**. AUROC changes by +0.363 percentage points. We select `s034` by Brier because probability quality is the principal objective. The result is computed from archived per-statement chains, verification, Layer 2 and judge outputs using the final ReCCon scoring rule. The repository contains the recomputation code at `BTProp/pipeline_v2/111_ifqa_same_cohort_report.py`, the audit JSON at `reports/raw_json/ifqa_full32_same_cohort_20261208.json`, and the method note at `reports/ifqa-full32-same-cohort-2026-12-08.md`. They record input SHA-256 hashes and the matched cohort fingerprint.

As a separate task-level calibration check, an earlier Qwen3-8B Boolean RLCR model reduced expected calibration error on its own v1 test set from 0.210 to 0.048 under a Brier-only reward, and on a held-out FactCheckGPT set from 0.114 to 0.055. These are **standalone classifier results**, not final ReCCon scores. Their setup and results are in `BENGAL-RLCR-Boolean/README.md`.

## 4. Self-assessment of progress towards goals

We have trained models for all three probability interfaces and evaluated an integrated 32B configuration against the native pipeline on an exactly matched IFQA cohort. The 32B configuration has a lower observed Brier score and higher observed AUROC, but the paired Brier interval crosses zero. IFQA has also been used repeatedly during development, and the interval resamples statements rather than independent source documents. These facts limit any claim of generalizable calibration benefit. The earlier Boolean result demonstrates that the reward can improve calibration in a simpler setting; it does not establish the same magnitude of benefit for the integrated system.

## 5. Plan for next period

Freeze the `s034` configuration and the all-native comparator. Run both on a new document-separated evaluation set without tuning to its labels, and report final Brier, AUROC, accuracy, parse coverage, and confidence intervals clustered by source document. Audit individual regressions, then decide whether the trained stages justify replacing the native components. Package the selected inference workflow, weights, and datasets for the LANL Evaluation 3 container interface, including a non-root `linux/amd64` image that writes all results to `/output`.
