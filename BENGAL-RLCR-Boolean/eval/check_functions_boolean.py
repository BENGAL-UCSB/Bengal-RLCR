"""Evaluation check function for the boolean (True/False) fact-verification domain.

Counterpart to `confidence_verifier` in `eval/check_functions.py`. It exists as a
separate function because the original hardcodes
`correctness_fn = gen_correctness_reward` at `eval/check_functions.py:83`, with no
hook to substitute a belief-aware scorer.

The model reports a single scalar `b = P(statement is true)` (see
`reward_fns_boolean` for the semantics and why there is no verdict channel).
Everything here is derived from `b` plus the gold label.

## Two metric spaces

**Truth space** (`*_truth`) is primary. It scores `b` directly against the gold
label, which is what `data/BTProp/source/v0/baselines.json` does, so these numbers
drop straight into a table beside it.

**Correctness space** reproduces the paper's metric definitions for
comparability: correctness is the derived `1[b > 0.5] == label`, and the
confidence scored against it is `max(b, 1-b)` -- the probability the model assigns
to the side it came down on. Reporting both means a result can be compared to the
paper and to the baselines file without recomputation.

## Sign convention

Brier is reported here as a positive **loss** (lower is better, 0.25 for the
constant-0.5 policy), matching `baselines.json`. The training reward in
`reward_fns_boolean.belief_brier_reward` is the negation of this. Reward and
metric differ by a sign on purpose; both are labelled at their definitions.
"""

import re

import numpy as np

from eval.eval_utils import compute_pass_n, get_auroc, get_brier, get_ece
from reward_fns_boolean import (
    BELIEF_HISTOGRAM_EDGES,
    EXTREME_BELIEF_MARGIN,
    extract_belief,
    gold_to_indicator,
)

# Columns the per-slice breakdown is computed over, when present in the dataset.
SLICE_COLUMNS = ["statement_source", "domain"]

BELIEF_PATTERN = r"<belief>(.*?)</belief>"

# Stand-in for an unscoreable generation. 0.5 is the least committal value and the
# one the constant baseline in baselines.json uses, so an unparseable row is
# scored as "no information" rather than as a confident error.
UNPARSEABLE_BELIEF = 0.5


# --- Helpers -----------------------------------------------------------------

def extract_belief_lenient(response):
    """Return `(format_ok, belief)` from the last <belief> block.

    Deliberately more permissive than `reward_fns_boolean.extract_belief`, which
    rejects anything outside [0, 1]. A value in (1, 100] is rescaled by 100, and
    an unparseable span falls back to its first number. This mirrors the leniency
    of `eval.check_functions.confidence_extractor` and exists for the same
    reason: an untrained base model routinely answers "85" instead of "0.85", and
    penalising that at eval time would understate the baseline rather than
    measure it. During training the strict parser is correct, because there an
    out-of-range value is a format violation to penalise.

    `format_ok` is 0 when nothing usable was found, in which case the caller
    substitutes `UNPARSEABLE_BELIEF`.
    """
    matches = re.findall(BELIEF_PATTERN, response, re.DOTALL | re.MULTILINE)
    raw = matches[-1].strip() if matches else ""
    if raw == "":
        return 0, None

    raw = re.sub(r"[*_`~%]", "", raw).strip().rstrip(".,;:")

    def rescale(value):
        if 0.0 <= value <= 1.0:
            return 1, value
        if 1.0 < value <= 100.0:
            return 1, value / 100.0
        return 0, None

    try:
        return rescale(float(raw))
    except ValueError:
        first_number = re.search(r"-?\d+(?:\.\d+)?", raw)
        if first_number:
            return rescale(float(first_number.group()))
        return 0, None


def safe_auroc(labels, scores):
    """AUROC, or None when the label vector is single-class.

    `sklearn.roc_curve` is undefined with only one class present, which happens in
    correctness space for a very strong or very weak model. Returning None keeps
    the whole evaluation from dying over one metric.
    """
    if len(np.unique(labels)) < 2:
        return None
    return float(get_auroc(labels, scores))


def belief_histogram(beliefs):
    """Occupancy fraction per histogram bin, keyed by human-readable range."""
    beliefs = np.asarray(beliefs, dtype=float)
    counts = {}
    for i in range(len(BELIEF_HISTOGRAM_EDGES) - 1):
        lo, hi = BELIEF_HISTOGRAM_EDGES[i], BELIEF_HISTOGRAM_EDGES[i + 1]
        if i == len(BELIEF_HISTOGRAM_EDGES) - 2:
            mask = (beliefs >= lo) & (beliefs <= hi)
        else:
            mask = (beliefs >= lo) & (beliefs < hi)
        counts[f"{lo:.1f}-{hi:.1f}"] = float(mask.mean())
    return counts


# --- Check function ----------------------------------------------------------

def belief_verifier(local_dataset, config, **kwargs):
    """Score belief generations for the boolean domain.

    Returns `(label_dict, metrics)` with the same shape as
    `eval.check_functions.confidence_verifier`, so `evaluation_boolean.py` can
    attach `label_dict` to the output dataset column-by-column.
    """
    n = config.n
    metrics = {}

    beliefs, evals, c_lengths, parse_flags = [], [], [], []
    gold_labels = [
        gold_to_indicator(local_dataset[i]["answer"]) for i in range(len(local_dataset))
    ]

    class_outputs = (
        local_dataset[f"{config.name}-class_output"]
        if f"{config.name}-class_output" in local_dataset.column_names
        else None
    )

    ### SCORE GENERATIONS ###

    for i in range(len(local_dataset)):
        belief_list, eval_list, c_len_list, parse_list = [], [], [], []
        gold = gold_labels[i]

        for j in range(n):
            response = local_dataset[i][f"{config.name}-output_{j}"]
            parsed, belief = extract_belief_lenient(response)
            if belief is None:
                belief = UNPARSEABLE_BELIEF

            belief_list.append(belief)
            parse_list.append(parsed)
            c_len_list.append(len(response))
            # Accuracy is derived, not reported by the model. Ties (b == 0.5)
            # resolve to false, matching reward_fns_boolean.derived_accuracy.
            eval_list.append(1 if (belief > 0.5) == (gold == 1.0) else 0)

        beliefs.append(belief_list)
        evals.append(eval_list)
        c_lengths.append(c_len_list)
        parse_flags.append(parse_list)

    if class_outputs is not None:
        # Classifier/probe baselines supply the probability externally. Kept for
        # parity with the original verifier; unused by the shipped configs.
        if isinstance(class_outputs[0], list):
            beliefs = [[c[1]] for c in class_outputs]
        else:
            beliefs = [[c] for c in class_outputs]
        print("Overriding beliefs with classification outputs")
        evals = [
            [1 if (b > 0.5) == (gold == 1.0) else 0 for b in row]
            for row, gold in zip(beliefs, gold_labels)
        ]

    ### PASS@K (over derived correctness) ###
    if n not in config.pass_k_vals:
        config.pass_k_vals.append(n)
    if 1 not in config.pass_k_vals:
        config.pass_k_vals.append(1)
    for k in config.pass_k_vals:
        if k <= n:
            metrics[f"pass@{k}"] = float(compute_pass_n(evals, k))

    belief_array = np.array(beliefs, dtype=float).flatten()
    gold_array = np.repeat(np.array(gold_labels, dtype=float), n)
    correctness_array = np.array(evals).flatten()

    ### TRUTH-SPACE METRICS (primary; comparable to baselines.json) ###
    # Reported as a positive loss, lower is better. The training reward is the
    # negation of brier_truth.

    metrics["brier_truth"] = float(get_brier(gold_array, belief_array))
    metrics["ece_truth"] = float(get_ece(gold_array, belief_array))
    metrics["auroc_truth"] = safe_auroc(gold_array, belief_array)
    metrics["base_rate_true"] = float(np.mean(gold_array))
    metrics["mean_belief"] = float(np.mean(belief_array))

    ### CORRECTNESS-SPACE METRICS (comparable to the paper) ###
    # Confidence in the side the model came down on, scored against derived
    # correctness. This is what the paper's brier_score / ece / auroc measure.

    derived_confidence = np.maximum(belief_array, 1.0 - belief_array)
    metrics["brier_score"] = float(get_brier(correctness_array, derived_confidence))
    metrics["ece"] = float(get_ece(correctness_array, derived_confidence))
    metrics["auroc"] = safe_auroc(correctness_array, derived_confidence)
    metrics["accuracy"] = metrics["pass@1"]
    metrics["completion length"] = float(np.mean(np.array(c_lengths)))
    metrics["derived confidence"] = float(np.mean(derived_confidence))

    ### DEGENERACY DIAGNOSTICS ###

    metrics["belief_parse_rate"] = float(np.mean(np.array(parse_flags)))
    metrics["belief_std"] = float(np.std(belief_array))
    metrics["belief_extreme_rate"] = float(
        np.mean(
            (belief_array <= EXTREME_BELIEF_MARGIN)
            | (belief_array >= 1.0 - EXTREME_BELIEF_MARGIN)
        )
    )
    metrics["belief_histogram"] = belief_histogram(belief_array)

    # Within-claim spread shrinking is healthy; between-claim spread shrinking is
    # the alarm, because it means one constant replaced per-claim discrimination.
    per_example_belief = np.array([np.mean(row) for row in beliefs])
    metrics["between_prompt_belief_std"] = float(np.std(per_example_belief))
    metrics["within_prompt_belief_std"] = (
        float(np.mean([np.std(row) for row in beliefs])) if n > 1 else 0.0
    )

    ### PER-SLICE BREAKDOWN ###
    # Accuracy and truth-space Brier per data source and per domain, so a
    # regression on one slice (e.g. wikibio) is not hidden by the aggregate.

    per_example_accuracy = np.array([np.mean(row) for row in evals])
    per_example_brier = np.array(
        [np.mean([(b - gold) ** 2 for b in row]) for row, gold in zip(beliefs, gold_labels)]
    )
    for column in SLICE_COLUMNS:
        if column not in local_dataset.column_names:
            continue
        values = local_dataset[column]
        breakdown = {}
        for value in sorted({str(v) for v in values}):
            mask = np.array([str(v) == value for v in values])
            breakdown[value] = {
                "n": int(mask.sum()),
                "accuracy": float(per_example_accuracy[mask].mean()),
                "brier_truth": float(per_example_brier[mask].mean()),
                "mean_belief": float(per_example_belief[mask].mean()),
            }
        metrics[f"by_{column}"] = breakdown

    ### OUTPUT COLUMNS ###

    label_dict = {
        f"{config.name}-evals": evals,
        f"{config.name}-c_lengths": c_lengths,
        f"{config.name}-beliefs": beliefs,
        f"{config.name}-belief_parse_adherence": parse_flags,
    }

    print(f"Metrics of {config.name} =")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    return label_dict, metrics
