# IFQA, OOD, and LongBench results

This index covers the completed, archived result families in these three evaluation areas. It includes improvements, regressions, small pilots, and incomplete coverage. The linked JSON files preserve every listed setting and the metrics available in its source; some older summary tables report fewer metrics than the newer audits. Training progress snapshots and repeated evaluations of the same output are not counted as new experiments.

**Read each cohort separately.** Brier is lower when better. The IFQA, six-domain OOD, and LongBench-QA tables use Brier ×100 and AUROC in percent. The later small OOD matrix and standalone Boolean classifier use 0–1 metrics. A comparison is paired only where the source report explicitly gives a common cohort. Aggregate JSON files outside the matched IFQA replay do not contain per-claim outputs and cannot regenerate model inference.

## IFQA

### Matched final ReCCon result

The [replay audit](raw_json/ifqa_full32_same_cohort_20261208.json) aligns 1,262 complete claims with identical gold labels; 11 claims found only in the 32B archive are excluded. The [CPU replay code](../BTProp/pipeline_v2/111_ifqa_same_cohort_report.py) checks input hashes and recomputes the results from separately hosted archived outputs.

| Final setting | Claims | Brier ×100 | AUROC | Accuracy |
|---|---:|---:|---:|---:|
| All native | 1,262 | 10.381 | 93.716 | 86.133% |
| Trained Stage 1, Stage 3, Stage 5; selected setting | 1,262 | 9.855 | 94.078 | 87.401% |
| Same Stage 1 and Stage 3, alternate Stage 5 | 1,262 | 9.972 | 94.164 | 87.005% |

Selected minus native Brier is −0.526, with a claim bootstrap 95% interval of [−2.029, +0.983]. This is a matched **system** comparison. The native system uses a different model family, and IFQA was examined during development, so it does not isolate a training effect or provide independent confirmation.

### Other completed IFQA results

The [IFQA aggregate file](results/ifqa_all.json) records all archived final-system settings, the matched Stage 1 chain-only comparison, Stage 3 verification results, Stage 5 fixed-chain comparisons, small confirmation cohorts, and the probability-interface pilot. These are distinct evaluation levels:

| Cohort and level | Result | Interpretation |
|---|---|---|
| 1,262 claims, Stage 1 chain mean | Native Brier 11.234 / AUROC 92.617; trained Stage 1 Brier 8.978 / AUROC 94.934 | Chain-only result; missed errors without a disagreement route rose from 64 to 92. |
| 387 native-chain disagreement claims, Stage 5 | Chain mean Brier 22.27 / AUROC 69.90; native weighting Brier 19.54 / AUROC 79.08 | Value of the original credibility mechanism, not a training effect. |
| The same 387 routed claims, split by chain verdict direction | 355 direction-conflict claims and 32 same-direction claims; the JSON gives native and trained Stage 5 results separately | The smaller same-direction slice must not stand in for the full routed cohort. |
| 194 contradictory claims, Stage 3 | Native verifier Brier 14.08 / AUROC 87.35; later trained 32B Brier 18.54 / AUROC 84.01 | Stage-local result; the trained setting is below native on this subset. |
| Historical final-system settings | 13 archived configurations with either 1,262 or 1,273 claims | The JSON preserves each cohort size; do not subtract scores across those cohorts. The matched table above supersedes the old cross-cohort comparison. |
| Small IFQA replacements and confirmations | Stage 1/3/5 replacements on 48 claims, plus separate 48- and 96-claim confirmation batches | Stage 5 candidates usually lost to native; individual improved examples are not aggregate wins. The [stage replacement file](results/stage_replacements_all.json) and IFQA aggregate include the final and chain-level diagnostics. |
| Gated probability pilot | Archive scans on 96 and 64 claims; live interface check on 16 | Mechanism and compute study, not a trained-model comparison. |

The IFQA 48-claim slice is historical and has been examined before. Its native Brier differs from the 1,262-claim cohort because the samples differ.

## OOD

### Six-domain standalone suite

The [complete six-domain file](results/ood_six_domain_all.json) contains **all 11 standalone model settings × all six datasets**, including per-dataset single- and three-sample metrics, parse coverage, and the 8B and 32B Stage 1 three-chain routing analyses. Its manifest reports zero exact normalized-statement overlap with the audited training pool. These are standalone probability tests, not final ReCCon scores.

| Dataset | Records | Evaluation type |
|---|---:|---|
| FactCheckGPT | 631 | Evidence-conditioned fact checking |
| TruthfulQA | 1,500 | Adversarial factual claims |
| FutureX | 423 | Future-event prediction |
| RAGTruth | 900 | Faithfulness to supplied context |
| RAGTruth-MARCO | 893 | Open-domain evidence stress test |
| LongBench multiple choice | 700 option rows | Long-document answer ranking; separate from LongBench-QA below |

The macro means below average the six dataset scores equally. Each cell comes from the three-sample setting; per-dataset values and single-sample values are in the JSON.

| Model setting | AUROC | Brier ×100 | ECE ×100 |
|---|---:|---:|---:|
| 8B base, Stage 1 interface | 64.93 | 28.37 | 25.10 |
| 8B trained, Stage 1 interface | 65.06 | 27.90 | 24.89 |
| 8B base, Stage 3 interface | 67.47 | 26.82 | 23.68 |
| 8B trained, Stage 3 earlier setting | 67.86 | 25.90 | 22.12 |
| 8B trained, Stage 3 later setting | 68.03 | 26.84 | 23.87 |
| 8B trained, closed-book reference | 64.56 | 25.71 | 18.82 |
| 32B base, Stage 1 interface | 67.40 | 30.59 | 29.04 |
| 32B trained, Stage 1 interface | 67.96 | 30.23 | 28.70 |
| 32B base, Stage 3 interface | 68.77 | 26.90 | 24.03 |
| 32B trained, Stage 3 earlier setting | 69.05 | 26.74 | 23.66 |
| 32B trained, Stage 3 later setting | 68.90 | 26.81 | 23.06 |

The Stage 1 routing report covers all six domains. Its full-cohort and disagreement-subset metrics are in the same JSON. Macro averages hide material regressions on individual datasets; use the per-dataset rows before drawing a generalization conclusion.

### OOD downstream stress slices and other studies

The [stage replacement file](results/stage_replacements_all.json) gives complete native, Qwen, and GPT-OSS Stage 3/5 results on **RAGTruth 169** and **FactCheckGPT 95**, plus the Stage 1 downstream summary. Both OOD slices were selected from archived disagreement cases; they are not representative samples of the full datasets.

| Stress slice and replacement | Native Brier ×100 | Candidate Brier ×100 | Paired 95% interval for difference |
|---|---:|---:|---:|
| RAGTruth 169, GPT-OSS Stage 1 | 19.20 | 34.36 | [+9.63, +21.05] |
| RAGTruth 169, Qwen Stage 3 | 19.196 | 18.710 | [−1.666, +0.720] |
| RAGTruth 169, GPT-OSS Stage 3 | 19.196 | 19.199 | [−0.065, +0.065] |
| RAGTruth 169, Qwen Stage 5 | 19.20 | 20.45 | [−1.68, +4.26] |
| RAGTruth 169, GPT-OSS Stage 5 | 19.20 | 32.25 | [+8.26, +17.98] |
| FactCheckGPT 95, GPT-OSS Stage 1 | 30.92 | 31.27 | [−5.30, +6.09] |
| FactCheckGPT 95, Qwen Stage 3 | 30.921 | 30.928 | [−0.482, +0.502] |
| FactCheckGPT 95, GPT-OSS Stage 3 | 30.921 | 30.846 | [−0.213, +0.022] |
| FactCheckGPT 95, Qwen Stage 5 | 30.92 | 31.07 | [−2.68, +2.83] |
| FactCheckGPT 95, GPT-OSS Stage 5 | 30.92 | 32.07 | [−2.67, +4.89] |

The [later OOD matrix](results/ood_later_matrix_all.json) preserves all three base families and both fixed 64-row proxies, with parsed and common-row counts. The only selected trained Stage 1 arm had LongBench multiple-choice parse coverage **12/64 → 6/64**; its paired result used only **5** rows. On RAGTruth, coverage was **9/64 → 35/64**, while the **9** common rows had a Brier increase of 0.1054 on the 0–1 scale. This is a direct-evidence Stage 1/3 proxy, not final ReCCon.

The [standalone Boolean classifier file](results/boolean_calibration.json) reports the same-base FactCheckGPT OOD result separately: `P(true)` ECE **0.129 → 0.078** and Brier **0.191 → 0.161** on 631 claims. Its in-domain test result is included as context. These are truth-probability metrics; older summaries quoting 0.114 → 0.055 use a different derived-confidence ECE.

The [reward-objective comparison](results/reward_objective_ablation.json) adds the accuracy-term arm on the same 1,708 in-domain and 631 FactCheckGPT OOD statements. On the OOD set, base / Brier-only / Brier-plus-accuracy give `P(true)` Brier **0.1915 / 0.1614 / 0.1576**, `P(true)` ECE **0.1290 / 0.0777 / 0.0701**, and accuracy **73.38% / 75.59% / 76.55%**. The in-domain results and source checksums are in the JSON. These are standalone 8B Boolean classifiers, not Stage 1/3/5 ReCCon scores; the small difference between the two reward arms is a point estimate without a paired uncertainty interval.

The [GeopoliticalQA archive](results/geopoliticalqa_all.json) includes the earlier pilot and the completed base/control/mixed comparisons under cited and retrieved evidence. The validation set has 72 positive/negative pairs; the historical test has 48 pairs from 27 documents. In that test, **46 pairs are numeric-cloze and only two use original questions**. All three arms parsed every test row. Brier values below use the 0–100 scale; intervals resample documents.

| Split and evidence | Base Brier | Control Brier | Mixed Brier | Mixed − control, 95% interval |
|---|---:|---:|---:|---|
| Validation, cited | 4.467 | 5.563 | 3.700 | −1.863 [−4.806, +0.166] |
| Validation, retrieved | 4.070 | 4.330 | 4.728 | +0.397 [−1.723, +2.221] |
| Historical test, cited | 2.662 | 2.923 | 2.293 | −0.630 [−1.977, +0.100] |
| Historical test, retrieved | 1.504 | 2.465 | 2.934 | +0.468 [−0.537, +1.841] |

The JSON also gives each arm's AUROC, parse coverage, pair ordering, comparisons against base, and separate numeric-cloze/original-question results. The cited test point estimate favors mixed training, while retrieved evidence favors base; all displayed intervals cross zero. This is Stage 3 candidate scoring, not final ReCCon. A separate 24-row evidence-recovery probe showed a Brier ×100 difference of −22.99 [−35.26, −11.53] when a longer prompt retained citations. That conditional probe is not an overall training result.

The [context-probe catalog](results/context_probes.json) records the other completed prompt-budget and evidence-position observations across IFQA, external evidence tasks, and LongBench-QA. In the historical IFQA slice, extending the Stage 3 budget changed no inputs or scores because all 143 prompts fit the shorter budget. In a separate ordinary development set, longer Stage 3 training had a Brier change of +0.274 with a 95% interval of [−1.184, +1.768]. These are mechanism checks; they should not be combined with the final-system cohorts above.

## LongBench-QA

The [complete LongBench-QA archive](results/longbench_qa_all.json) contains **all six full/pilot system comparisons, Stage 1-only reports, stagewise reports, and 8B-vs-32B common-cohort reports**. The full input has 696 labelled statements from 53 documents. The primary full 32B comparison has 694 common parseable statements, including only 25 false statements. Labels are upstream first-pass annotations without a human audit. Both arms use the same prompts, frozen inputs, and evaluation rules within each row.

| System and panel | Common statements | Base AUROC | Trained AUROC | Base Brier ×100 | Trained Brier ×100 |
|---|---:|---:|---:|---:|---:|
| 8B all stages, pilot | 105 | 90.20 | 92.30 | 2.917 | 3.463 |
| 8B all stages, full | 684 | 72.18 | 59.10 | 5.303 | 4.861 |
| 32B Stage 1/3 with 8B Stage 5, pilot | 107 | 72.82 | 76.82 | 2.900 | 2.555 |
| 32B Stage 1/3 with 8B Stage 5, full | 694 | 73.55 | 81.27 | 5.343 | 5.422 |
| 32B all stages, pilot | 107 | 73.06 | 76.58 | 3.597 | 2.564 |
| 32B all stages, full | 694 | 73.51 | 82.80 | 5.571 | 5.447 |

For the full 32B comparison, trained minus base Brier is −0.124, with a document bootstrap 95% interval of [−0.843, +0.597]. Stage 1 chain mean on the same 694 statements improves from AUROC **72.67 to 79.30** and Brier **5.275 to 4.789**. Stagewise analysis shows that training Stage 3 or Stage 5 does not consistently improve final Brier. The fully trained LongBench setting also differs from the selected IFQA setting; its result cannot explain the IFQA system difference causally. Pilot panels have too few false examples for model selection.

Two archived qualitative cases describe a Stage 1 correction on one treaty claim and a long-document case where the supporting passage was removed by input clipping. They illustrate mechanisms and failure modes, not additional aggregate evidence.

## Provenance and limits

Each aggregate JSON stores the SHA-256 of its local source report or snapshot. Model-specific version and checkpoint identifiers, internal paths, individual statements, and large model outputs are omitted from these public summaries. The matched IFQA replay is the only result here for which this GitHub repository provides both a replay program and a published input-hash audit. The other files preserve the archived aggregate results and coverage, but verifying their underlying generations requires the separate evaluation artifacts.
