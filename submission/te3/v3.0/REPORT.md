# BENGAL Evaluation 3 Technical Report

**Program:** IARPA BENGAL / IBM
**Contract:** 56000026C0021
**Submission:** Third test and evaluation round
**Date:** December 10, 2026
**Point of contact:** s_peng@ucsb.edu
**Repository:** https://github.com/alexps9/Bengal-RLCR (tag `evaluation3-report-complete`)

## 1. Technical Description of Research Innovation

**Evaluation 3's core research contribution is an RLCR-trained model for each of ReCCon's three probability interfaces, evaluated together on a fixed, matched IFQA cohort.** ReCCon checks a factual claim through three reasoning chains and retrieved evidence. Stage 1 estimates `P(claim true)` for each chain; Stage 3 estimates the truth of candidate answers to verification questions; Stage 5 estimates the probability that each chain's binary verdict is correct. Training uses group-relative policy optimization with probability-sensitive rewards, including Brier score. The selected setting uses trained 32B models at Stages 1, 3, and 5.

When the three chain probabilities differ by more than 0.25, ReCCon uses the Stage 5 credibility weights to form `p_weighted = Σ(w_i p_i) / Σw_i`. Other pipeline components retain their native implementation. A failed probability parse retains the available native score rather than inserting 0.5.

## 2. Example use case

One IFQA claim asks whether, without Shikoku, a **Portuguese vessel** carrying missionaries would have avoided a 1596 shipwreck there. The archived verification record identifies the vessel as the **Spanish galleon San Felipe**, contradicting that premise; the claim's gold label is false. The all-native final `P(true)` was **0.894**. In the selected setting, the three chains assigned `P(true)` values of **0.00, 1.00, and 0.05**; Stage 5 assigned credibility weights of **0.95, 0.00, and 0.95**. Reweighting reduced the final `P(true)` to **0.025**. This archived example shows the credibility mechanism on one claim; the cohort-level result is reported below.

## 3. Experimental Results and Metrics

Results below separate final ReCCon scores, standalone probability interfaces, and context probes. Brier is `100 × mean((p_true − y)²)` unless a table explicitly says 0–1; lower is better. AUROC and accuracy are percentages. A comparison is paired only within its stated cohort. The [result catalog](../../../reports/RESULTS_INDEX.md) links complete aggregate JSON files and their source checksums.

### 3.1 Matched IFQA final system

We recomputed final ReCCon scores for the **1,262 IFQA claims shared** by the all-native and three-stage 32B archives, with identical gold labels. The 32B archive has 11 additional claims, excluded here. The two 32B settings share Stage 1 and Stage 3 outputs and differ at Stage 5.

| Configuration | Claims | Brier ×100 ↓ | AUROC ↑ | Accuracy ↑ |
|---|---:|---:|---:|---:|
| All-native ReCCon | 1,262 | 10.381 | 93.716 | 86.133 |
| Selected Stages 1, 3, and 5 | 1,262 | **9.855** | 94.078 | **87.401** |
| Alternative Stage 5 setting | 1,262 | 9.972 | **94.164** | 87.005 |

Relative to all-native, the selected setting changes Brier by **−0.526** and AUROC by **+0.363 points**. A 10,000-resample paired bootstrap over claims gives a 95% interval of **[−2.029, +0.983]** for Brier; it crosses zero. The [audit JSON](../../../reports/raw_json/ifqa_full32_same_cohort_20261208.json) records input hashes, the matched-cohort fingerprint, and replay results. Stage-local diagnostics have different meanings: Stage 1 chain-mean Brier was **11.234 → 8.978** (native to trained, 1,262 claims), but missed errors outside the disagreement route rose **64 → 92**. On 194 contradiction claims, Stage 3 verifier Brier was **14.08 → 18.54**. For 387 native-chain disagreement claims, native Stage 5 weighting improved Brier **22.27 → 19.54** over the chain mean; this last comparison shows the value of weighting, not the effect of Stage 5 training. These diagnostics are in the [IFQA archive](../../../reports/results/ifqa_all.json).

### 3.2 Out-of-distribution probability interfaces

The [six-domain standalone suite](../../../reports/results/ood_six_domain_all.json) contains all model settings, single- and three-sample metrics, and parse coverage. The dataset manifest reports zero exact normalized-statement overlap with the audited training pool. The tables show **32B, three-sample** base and trained comparisons; each cell is **Brier ×100 / AUROC %**. Stage 3 uses the earlier of its two recorded trained settings. These interface tests are separate from the selected IFQA final-system combination.

| Dataset | Records | Stage 1 base | Stage 1 trained |
|---|---:|---:|---:|
| FactCheckGPT | 631 | 26.54 / 79.90 | 26.24 / 81.41 |
| TruthfulQA | 1,500 | 20.12 / 82.28 | 19.98 / 82.34 |
| FutureX | 423 | 41.38 / 50.68 | 41.80 / 50.64 |
| RAGTruth | 900 | 22.65 / 78.58 | 22.09 / 79.76 |
| RAGTruth-MARCO | 893 | 44.12 / 52.74 | 43.33 / 50.84 |
| LongBench multiple choice | 700 option rows | 28.72 / 60.22 | 27.92 / 62.78 |
| Equal-domain macro mean | Six domains | 30.59 / 67.40 | 30.23 / 67.96 |

| Dataset | Records | Stage 3 base | Stage 3 trained |
|---|---:|---:|---:|
| FactCheckGPT | 631 | 21.61 / 81.02 | 21.38 / 82.01 |
| TruthfulQA | 1,500 | 16.75 / 84.66 | 16.97 / 84.39 |
| FutureX | 423 | 33.00 / 56.37 | 33.27 / 56.40 |
| RAGTruth | 900 | 25.76 / 76.74 | 25.55 / 77.21 |
| RAGTruth-MARCO | 893 | 36.01 / 52.46 | 35.44 / 52.70 |
| LongBench multiple choice | 700 option rows | 28.28 / 61.36 | 27.85 / 61.56 |
| Equal-domain macro mean | Six domains | 26.90 / 68.77 | 26.74 / 69.05 |

The gains are small and uneven: Stage 1 Brier worsens on FutureX, and Stage 3 Brier worsens on TruthfulQA and FutureX. The parallel 8B macro results were Stage 1 Brier **28.37 → 27.90**, AUROC **64.93 → 65.06**; Stage 3 Brier **26.82 → 25.90**, AUROC **67.47 → 67.86**. These are equal-domain point estimates without paired uncertainty intervals. A separate standalone 8B Boolean classifier and its reward ablation appear in Section 3.5.

On downstream ReCCon, the [archived OOD stage replacements](../../../reports/results/stage_replacements_all.json) used selected disagreement cases rather than representative full datasets. Stage 3 replacement moved RAGTruth Brier **19.196 → 18.710** on 169 cases, with paired 95% interval **[−1.666, +0.720]**; on 95 FactCheckGPT cases it was **30.921 → 30.928**. Stage 5 replacement moved RAGTruth **19.20 → 20.45** and FactCheckGPT **30.92 → 31.07**. No stable downstream gain follows from these selected slices.

The [GeopoliticalQA Stage 3 study](../../../reports/results/geopoliticalqa_all.json) evaluated base, control-training, and mixed-training arms on separate cited and retrieved evidence. Values are Brier ×100; the interval is mixed minus control, resampled by document.

| Split and evidence | Base | Control | Mixed | Mixed − control, 95% interval |
|---|---:|---:|---:|---:|
| Validation, cited | 4.467 | 5.563 | 3.700 | −1.863 [−4.806, +0.166] |
| Validation, retrieved | 4.070 | 4.330 | 4.728 | +0.397 [−1.723, +2.221] |
| Historical test, cited | 2.662 | 2.923 | 2.293 | −0.630 [−1.977, +0.100] |
| Historical test, retrieved | 1.504 | 2.465 | 2.934 | +0.468 [−0.537, +1.841] |

All displayed intervals cross zero. The historical test has 48 question pairs from 27 documents, **46 of them numeric-cloze**; its cited-evidence result does not establish benefit on ordinary natural questions. This is candidate scoring, not final ReCCon.

A [separate later OOD proxy](../../../reports/results/ood_later_matrix_all.json) had only 64 rows per source. Its selected Stage 1 arm reduced LongBench multiple-choice parse coverage **12/64 → 6/64**; on RAGTruth, Brier worsened by **0.1054** on just nine commonly parsed rows (0–1 scale). This small proxy does not support a broad OOD gain.

### 3.3 LongBench document-level evaluation

The [LongBench-QA archive](../../../reports/results/longbench_qa_all.json) uses 696 upstream-labelled claims from 53 documents. Each row below compares base and trained models on their common parseable statements; values are final-system Brier ×100 and AUROC %. The full 32B panel has **694 common statements, only 25 false**. Labels are first-pass annotations without a human audit. LongBench multiple choice in Section 3.2 is a separate 700-option task.

| System and panel | Common claims | Base AUROC | Trained AUROC | Base Brier | Trained Brier |
|---|---:|---:|---:|---:|---:|
| 8B all stages, pilot | 105 | 90.20 | 92.30 | 2.917 | 3.463 |
| 8B all stages, full | 684 | 72.18 | 59.10 | 5.303 | 4.861 |
| 32B Stages 1/3, 8B Stage 5, pilot | 107 | 72.82 | 76.82 | 2.900 | 2.555 |
| 32B Stages 1/3, 8B Stage 5, full | 694 | 73.55 | 81.27 | 5.343 | 5.422 |
| 32B all stages, pilot | 107 | 73.06 | 76.58 | 3.597 | 2.564 |
| 32B all stages, full | 694 | 73.51 | 82.80 | 5.571 | 5.447 |

For the full 32B system, trained minus base Brier is **−0.124**, with a document-bootstrap 95% interval **[−0.843, +0.597]**. On those same 694 statements, Stage 1 chain-mean AUROC rises **72.67 → 79.30** and Brier falls **5.275 → 4.789**; the later stages do not consistently improve final Brier. The full 8B system shows the opposite ranking direction: AUROC falls **72.18 → 59.10** while Brier falls **5.303 → 4.861**. Pilot panels have only four or five false examples. The LongBench 32B setting also differs from the IFQA-selected Stage 5 setting, so these results do not isolate its contribution.

### 3.4 Context and evidence-length experiments

The [context-probe catalog](../../../reports/results/context_probes.json) separates input visibility from model quality. These studies use different cohorts and cannot be pooled with the IFQA or LongBench final-system comparisons.

| Probe | Observed result | Interpretation |
|---|---|---|
| IFQA Stage 3 prompt budget, 143 prompts | Maximum prompt 2,168 tokens; 4K and 16K budgets produced identical inputs, candidate scores, and final scores | Extra budget had no exposure effect on this slice. |
| Ordinary development Stage 3, 474 rows | Short/long Brier 37.671 / 37.945; long minus short +0.274, 95% interval [−1.184, +1.768] | No demonstrated gain from longer context on ordinary rows. |
| Selected GeopoliticalQA evidence-recovery rows, 24 | Longer prompt retained previously omitted citations; Brier difference −22.99, 95% interval [−35.26, −11.53] | A conditional benefit when relevant evidence was missing. |
| Short/long evidence training, 24 GeopoliticalQA pairs | Brier 13.54 / 10.02; common-pair difference −3.16, 95% interval [−8.58, +0.76] | Training signal is suggestive but uncertain. |
| LongBench input clipping | 20/125 questions exceeded the character threshold; 132/696 claims belonged to affected documents | Exposure risk; these are not counts of lost supporting facts. |

### 3.5 Reward-objective comparison

The [reward comparison](../../../reports/results/reward_objective_ablation.json) is a **standalone 8B Boolean `P(true)` classifier**, separate from the three-stage ReCCon results. The two trained arms share the dataset and training setup: Brier-only uses `0.5·format − 0.5·(b−y)²`; Brier plus accuracy adds `0.5·I[(b≥0.5)=y]`. All three arms parsed every evaluation row. Brier and ECE in this table are on the **0–1 `P(true)` scale**; accuracy and AUROC are percentages.

| Evaluation set | Arm | Brier ↓ | ECE ↓ | AUROC ↑ | Accuracy ↑ |
|---|---|---:|---:|---:|---:|
| In-domain, 1,708 | Base | 0.2795 | 0.2105 | 66.45 | 62.06 |
| In-domain, 1,708 | Brier-only | 0.1925 | 0.0474 | 77.96 | 69.32 |
| In-domain, 1,708 | Brier + accuracy | 0.1961 | 0.0627 | 77.39 | 68.56 |
| FactCheckGPT OOD, 631 | Base | 0.1915 | 0.1290 | 73.23 | 73.38 |
| FactCheckGPT OOD, 631 | Brier-only | 0.1614 | 0.0777 | 74.78 | 75.59 |
| FactCheckGPT OOD, 631 | Brier + accuracy | 0.1576 | 0.0701 | 75.94 | 76.55 |

Both rewards improve on the base point estimates. The accuracy term has a small OOD advantage and a small in-domain disadvantage relative to Brier-only; no paired uncertainty interval is available for this contrast. Older notes quote a lower **derived-confidence ECE**, which is a different metric from the `P(true)` ECE shown here. These results do not identify the best reward for the selected 32B ReCCon system.

## 4. Self-assessment of Progress Towards Goals

| Research objective | Progress at Evaluation 3 |
|---|---|
| Train probability models for all three ReCCon interfaces | Completed Stage 1, Stage 3, and Stage 5 32B models; the selected weights are hosted at a pinned Hugging Face revision. |
| Improve final probability quality on a matched cohort | The selected setting reduced observed Brier from 10.381 to 9.855 on the same 1,262 claims; the paired 95% interval crosses zero. |
| Test transfer across datasets and document lengths | Six-domain standalone OOD gains are small and uneven. Full 32B LongBench AUROC improves, while its final Brier interval crosses zero. |
| Understand reward and evidence effects | Standalone 8B reward arms both improve over base; longer context helps selected missing-citation cases but has no general gain in the ordinary development probe. |
| Establish a training-specific and transferable benefit | Untrained 32B controls and a document-separated confirmation set remain to be evaluated. |

The IFQA comparison changes both base model and training, and IFQA was used during development. It therefore does not isolate an RLCR effect or establish a generalizable improvement. The GitHub repository contains the README, IFQA audit, replay code, and aggregate result catalog. The replay image and component inference image passed build checks, but the latter has not run on a target GPU. The replay image artifact and the custom weight bytes are not yet in the transfer folder. A complete GPU image including retrieval and Layer 2 has not been validated.

## 5. Plan for Next Period

Run untrained 32B controls with the same prompts, decoding, and frozen IFQA cohort. Compare trained and untrained models at Stages 1, 3, and 5; then measure the integrated pipeline with parse coverage and paired uncertainty. Confirm the chosen setting on a document-separated set not used for tuning. For long inputs, record whether decisive evidence survives clipping before spending compute on larger context windows.

Transfer the trained weights and replay image artifact, then build and validate a non-root, end-to-end inference image on the target six-A100 environment. Check model loading, `/output` files, resource use, and successful exit before updating the submitted results.
