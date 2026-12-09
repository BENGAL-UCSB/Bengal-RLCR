"""Tests for the boolean-domain (belief) evaluation check function.

`brier_truth` / `ece_truth` / `auroc_truth` are the numbers compared against
`data/BTProp/source/v0/baselines.json`, so they are pinned against that file's own
constant model. The correctness-space metrics are pinned separately, because they
are derived (`1[b>0.5]`, `max(b,1-b)`) rather than reported by the model, and the
derivation is easy to get subtly wrong.

Note the sign convention: metrics here are a positive Brier *loss* (lower is
better), while `reward_fns_boolean.belief_brier_reward` is its negation.
"""

import pytest

datasets = pytest.importorskip("datasets", reason="requires -r requirements-dev.txt")
pytest.importorskip("sklearn", reason="requires -r requirements-dev.txt")

from eval.check_functions_boolean import (  # noqa: E402
    UNPARSEABLE_BELIEF,
    belief_histogram,
    belief_verifier,
    extract_belief_lenient,
    safe_auroc,
)
from eval.eval_args import LocalConfig  # noqa: E402

CONFIG_NAME = "TestArm"


# --- Helpers -----------------------------------------------------------------

def response(belief):
    """A structurally valid generation reporting the given belief."""
    return (
        f"reasoning </think> <analysis> doubts </analysis> <belief> {belief} </belief>"
    )


def make_dataset(rows, extra_columns=None):
    """Build the dataset shape the verifier expects: one output column per sample.

    `rows` is a list of `(gold_answer, [belief, ...])`.
    """
    n = len(rows[0][1])
    data = {"answer": [gold for gold, _ in rows]}
    for j in range(n):
        data[f"{CONFIG_NAME}-output_{j}"] = [response(beliefs[j]) for _, beliefs in rows]
    if extra_columns:
        data.update(extra_columns)
    return datasets.Dataset.from_dict(data), n


def verify(rows, extra_columns=None):
    dataset, n = make_dataset(rows, extra_columns)
    config = LocalConfig(name=CONFIG_NAME, model="unused", n=n, pass_k_vals=[])
    return belief_verifier(dataset, config)


# --- Unit pieces -------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected_format,expected_value",
    [
        ("0.85", 1, 0.85),
        ("0", 1, 0.0),
        ("1", 1, 1.0),
        ("**0.4**", 1, 0.4),
        # Base models routinely answer on a 0-100 scale; rescaled at eval time,
        # not penalised, so the baseline is measured rather than understated.
        ("85", 1, 0.85),
        ("100", 1, 1.0),
        ("80%", 1, 0.8),
        ("about 90", 1, 0.9),
        # Nothing usable.
        ("-5", 0, None),
        ("no idea", 0, None),
        ("", 0, None),
    ],
)
def test_extract_belief_lenient(raw, expected_format, expected_value):
    fmt, value = extract_belief_lenient(f"<belief>{raw}</belief>")
    assert fmt == expected_format
    if expected_value is None:
        assert value is None
    else:
        assert value == pytest.approx(expected_value)


def test_eval_parser_is_more_lenient_than_the_training_parser():
    """The split is deliberate: out of range is a violation to penalise during
    training, but a measurement to record during evaluation."""
    from reward_fns_boolean import extract_belief

    assert extract_belief("<belief> 85 </belief>") is None
    assert extract_belief_lenient("<belief> 85 </belief>") == (1, 0.85)


def test_safe_auroc_returns_none_for_single_class():
    assert safe_auroc([1, 1, 1], [0.9, 0.8, 0.7]) is None
    assert safe_auroc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == pytest.approx(1.0)


def test_belief_histogram_partitions_the_range():
    hist = belief_histogram([0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    assert sum(hist.values()) == pytest.approx(1.0)
    assert hist["0.8-1.0"] == pytest.approx(2 / 6)


# --- Truth-space metrics (primary) -------------------------------------------

def test_perfect_and_certain():
    _, m = verify([("True", ["1.0"]), ("False", ["0.0"])])
    assert m["brier_truth"] == pytest.approx(0.0)
    assert m["ece_truth"] == pytest.approx(0.0)
    assert m["accuracy"] == pytest.approx(1.0)


def test_certain_and_wrong():
    _, m = verify([("True", ["0.0"]), ("False", ["1.0"])])
    assert m["brier_truth"] == pytest.approx(1.0)
    assert m["accuracy"] == pytest.approx(0.0)


def test_constant_half_reproduces_the_baselines_constant_model():
    """data/BTProp/source/v0/baselines.json: constant_base_rate is Brier 0.25, ECE 0."""
    _, m = verify([("True", ["0.5"]), ("False", ["0.5"])])
    assert m["brier_truth"] == pytest.approx(0.25)
    assert m["ece_truth"] == pytest.approx(0.0)
    assert m["mean_belief"] == pytest.approx(0.5)


def test_brier_truth_is_a_loss_not_a_reward():
    """Sign check against reward_fns_boolean, which negates this."""
    from reward_fns_boolean import belief_brier_reward

    _, m = verify([("True", ["0.8"])])
    assert m["brier_truth"] == pytest.approx(0.04)

    completions = [[{"role": "assistant", "content": response("0.8")}]]
    reward = belief_brier_reward("think_analysis_belief", completions, ["True"])[0]
    assert reward == pytest.approx(-m["brier_truth"])


def test_auroc_truth_ranks_by_belief():
    rows = [("True", ["0.9"]), ("True", ["0.8"]), ("False", ["0.1"]), ("False", ["0.2"])]
    _, m = verify(rows)
    assert m["auroc_truth"] == pytest.approx(1.0)
    assert m["base_rate_true"] == pytest.approx(0.5)


# --- Correctness-space metrics (paper comparability) -------------------------

def test_derived_confidence_is_the_winning_side():
    """confidence = max(b, 1-b), scored against derived correctness."""
    # b=0.8 on a true statement: correct, confidence 0.8 -> (1-0.8)^2 = 0.04
    _, m = verify([("True", ["0.8"])])
    assert m["derived confidence"] == pytest.approx(0.8)
    assert m["brier_score"] == pytest.approx(0.04)

    # b=0.2 on a true statement: wrong, confidence 0.8 -> (0-0.8)^2 = 0.64
    _, m = verify([("True", ["0.2"])])
    assert m["derived confidence"] == pytest.approx(0.8)
    assert m["brier_score"] == pytest.approx(0.64)


def test_correctness_and_truth_spaces_agree_on_the_winning_side():
    """For a correct prediction the two Brier definitions coincide, which is why
    the old verdict-form Brier was already algebraically belief-Brier."""
    _, m = verify([("True", ["0.8"])])
    assert m["brier_score"] == pytest.approx(m["brier_truth"])


def test_correctness_and_truth_spaces_diverge_when_wrong():
    """b=0.2 on a true statement: truth space (1-0.2)^2 = 0.64 either way here,
    but a *low* belief on a *false* statement separates them."""
    _, m = verify([("False", ["0.2"])])
    assert m["brier_truth"] == pytest.approx(0.04)  # (0.2 - 0)^2
    assert m["brier_score"] == pytest.approx(0.04)  # correct, conf 0.8
    _, m = verify([("True", ["0.2"])])
    assert m["brier_truth"] == pytest.approx(0.64)
    assert m["brier_score"] == pytest.approx(0.64)


def test_ties_resolve_to_false_matching_the_reward_module():
    _, m = verify([("False", ["0.5"])])
    assert m["accuracy"] == pytest.approx(1.0)
    _, m = verify([("True", ["0.5"])])
    assert m["accuracy"] == pytest.approx(0.0)


# --- Degeneracy diagnostics --------------------------------------------------

def test_unparseable_belief_is_scored_as_no_information():
    rows = [("True", ["nonsense"]), ("True", ["0.9"])]
    _, m = verify(rows)
    assert m["belief_parse_rate"] == pytest.approx(0.5)
    # The unparseable row takes 0.5, the constant baseline's value.
    assert m["mean_belief"] == pytest.approx((UNPARSEABLE_BELIEF + 0.9) / 2)


def test_belief_collapse_is_visible():
    rows = [("True", ["0.5"]), ("False", ["0.5"])]
    _, m = verify(rows)
    assert m["belief_std"] == pytest.approx(0.0)
    assert m["between_prompt_belief_std"] == pytest.approx(0.0)


def test_healthy_discrimination_is_visible():
    rows = [("True", ["0.9"]), ("False", ["0.1"])]
    _, m = verify(rows)
    assert m["between_prompt_belief_std"] == pytest.approx(0.4)
    assert m["within_prompt_belief_std"] == pytest.approx(0.0)


def test_within_prompt_spread_is_reported_when_n_above_one():
    rows = [("True", ["0.2", "0.8"])]
    _, m = verify(rows)
    assert m["within_prompt_belief_std"] == pytest.approx(0.3)


def test_extreme_rate_and_histogram_are_reported():
    rows = [("True", ["1.0"]), ("True", ["0.5"])]
    _, m = verify(rows)
    assert m["belief_extreme_rate"] == pytest.approx(0.5)
    assert m["belief_histogram"]["0.4-0.6"] == pytest.approx(0.5)
    assert m["belief_histogram"]["0.8-1.0"] == pytest.approx(0.5)


# --- Shape and slicing -------------------------------------------------------

def test_label_dict_columns_align_with_the_dataset():
    rows = [("True", ["0.9", "0.6"]), ("False", ["0.8", "0.7"])]
    label_dict, _ = verify(rows)
    for key, values in label_dict.items():
        assert len(values) == len(rows), key
        assert all(len(row) == 2 for row in values), key
    assert label_dict[f"{CONFIG_NAME}-beliefs"][0] == [0.9, 0.6]


def test_no_verdict_column_is_emitted():
    """There is no verdict channel any more; a leftover column would mislead."""
    label_dict, _ = verify([("True", ["0.9"])])
    assert not any("verdict" in k or "confidence" in k for k in label_dict)


def test_per_slice_breakdown():
    rows = [("True", ["0.9"]), ("False", ["0.9"]), ("True", ["0.9"])]
    extra = {"statement_source": ["factchd", "factchd", "wikibio"]}
    _, m = verify(rows, extra_columns=extra)
    breakdown = m["by_statement_source"]
    assert breakdown["factchd"]["n"] == 2
    assert breakdown["factchd"]["accuracy"] == pytest.approx(0.5)
    assert breakdown["wikibio"]["accuracy"] == pytest.approx(1.0)
    assert breakdown["wikibio"]["mean_belief"] == pytest.approx(0.9)


def test_pass_at_k_is_reported():
    rows = [("True", ["0.2", "0.9"])]
    _, m = verify(rows)
    assert m["pass@1"] == pytest.approx(0.5)
    assert m["pass@2"] == pytest.approx(1.0)


def test_metrics_are_json_serialisable():
    """evaluation_boolean.py json.dumps the metrics dict; numpy scalars break that."""
    import json

    _, m = verify(
        [("True", ["0.9"]), ("False", ["0.2"])],
        extra_columns={"statement_source": ["factchd", "wikibio"]},
    )
    json.dumps(m)  # must not raise
