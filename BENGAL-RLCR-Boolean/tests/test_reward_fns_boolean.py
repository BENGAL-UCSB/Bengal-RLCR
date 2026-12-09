"""Tests for the boolean-domain (belief) reward functions.

`reward_fns_boolean` is standard-library only by design, so this suite runs
without torch, vllm or a GPU.

Three groups matter most:

  * **Parsing.** Every number downstream is computed off `extract_belief`, so a
    wrong answer there silently corrupts everything.
  * **Smoothness at b = 0.5.** This is the whole reason for belief semantics. The
    test pins it numerically so a future reintroduction of a correctness term
    fails loudly.
  * **The format-violation floor.** The reward is negative-is-worse, which makes
    the malformed-completion sentinel load-bearing: if it were 0.0 (as in the
    paper's positive convention) emitting garbage would be the best available
    action.
"""

import pytest

from reward_fns_boolean import (
    WORST_BRIER_REWARD,
    belief_brier_reward,
    belief_extreme_rate,
    belief_parse_rate,
    between_prompt_belief_std,
    derived_accuracy,
    extract_belief,
    format_reward_boolean,
    gold_to_indicator,
    mean_belief,
    within_prompt_belief_std,
)
from reward_fns_boolean import BELIEF_HISTOGRAM_FUNCS, BOOLEAN_REWARD_FUNCS

PATTERN = "think_analysis_belief"


# --- Helpers -----------------------------------------------------------------

def completion(text):
    """Wrap raw text in TRL's conversational completion structure."""
    return [{"role": "assistant", "content": text}]


def belief(value, analysis="some doubts here"):
    """Build a structurally valid think/analysis/belief completion."""
    return completion(
        f"reasoning </think> <analysis> {analysis} </analysis> <belief> {value} </belief>"
    )


# --- Belief extraction -------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("0.8", 0.8),
        ("0", 0.0),
        ("1", 1.0),
        ("1.0", 1.0),
        (" 0.55 ", 0.55),
        (".25", 0.25),
        # Markdown emphasis and trailing sentence punctuation, both of which
        # models add freely. The decimal point must survive.
        ("**0.75**", 0.75),
        ("`0.3`", 0.3),
        ("0.8.", 0.8),
        ("0.42,", 0.42),
    ],
)
def test_extract_belief_accepts(raw, expected):
    assert extract_belief(f"<belief> {raw} </belief>") == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw",
    [
        # Out of range. Rejected rather than clamped, so the format reward
        # penalises it instead of quietly repairing it into a plausible score.
        "1.5",
        "-0.1",
        "85",
        "100",
        # Percent notation is out of spec during training.
        "80%",
        # Words are no longer a valid output: there is no verdict channel.
        "True",
        "False",
        "high",
        "",
        "   ",
        "0.8.1",
        "0.4 to 0.6",
    ],
)
def test_extract_belief_rejects(raw):
    assert extract_belief(f"<belief> {raw} </belief>") is None


def test_extract_belief_requires_tags():
    assert extract_belief("My probability is 0.8") is None


def test_extract_belief_takes_last_block():
    """Matches the last-occurrence convention used throughout reward_fns.py."""
    assert extract_belief("<belief> 0.2 </belief> more <belief> 0.9 </belief>") == 0.9


# --- Gold label parsing ------------------------------------------------------

@pytest.mark.parametrize(
    "gold,expected",
    [("True", 1.0), ("False", 0.0), ("true", 1.0), (True, 1.0), (False, 0.0)],
)
def test_gold_to_indicator(gold, expected):
    assert gold_to_indicator(gold) == expected


def test_gold_to_indicator_rejects_unknown():
    """A silently mismapped label would invert the training signal."""
    with pytest.raises(ValueError):
        gold_to_indicator("maybe")


# --- Format reward -----------------------------------------------------------

def test_format_reward_accepts_well_formed():
    assert format_reward_boolean(PATTERN, [belief("0.8")]) == [1.0]


def test_format_reward_rejects_missing_analysis():
    analysis_free = completion("reasoning </think> <belief> 0.8 </belief>")
    assert format_reward_boolean(PATTERN, [analysis_free]) == [0.0]
    # ...and the think_belief pattern accepts it. The two patterns are mutually
    # exclusive, which is why the prompt/pattern pairing must be exact.
    assert format_reward_boolean("think_belief", [analysis_free]) == [1.0]


def test_the_two_format_patterns_are_mutually_exclusive():
    """A mismatched prompt/pattern pair pins the format reward to 0, it does not
    merely degrade. scripts/check_boolean_setup.py hard-fails on it."""
    with_analysis = belief("0.8")
    analysis_free = completion("reasoning </think> <belief> 0.8 </belief>")
    assert format_reward_boolean("think_analysis_belief", [with_analysis]) == [1.0]
    assert format_reward_boolean("think_belief", [with_analysis]) == [0.0]
    assert format_reward_boolean("think_belief", [analysis_free]) == [1.0]
    assert format_reward_boolean("think_analysis_belief", [analysis_free]) == [0.0]


def test_format_reward_rejects_wrong_tag_order():
    bad = completion(
        "reasoning </think> <belief> 0.8 </belief> <analysis> a </analysis>"
    )
    assert format_reward_boolean(PATTERN, [bad]) == [0.0]


def test_format_reward_rejects_out_of_range_belief():
    assert format_reward_boolean(PATTERN, [belief("1.5")]) == [0.0]


def test_format_reward_rejects_unparseable_belief():
    assert format_reward_boolean(PATTERN, [belief("pretty likely")]) == [0.0]


def test_format_reward_rejects_unknown_pattern():
    with pytest.raises(ValueError):
        format_reward_boolean("tabc", [belief("0.8")])


# --- Brier reward ------------------------------------------------------------

@pytest.mark.parametrize(
    "b,gold,expected",
    [
        # -(b - y)^2
        ("1.0", "True", 0.0),
        ("0.0", "False", 0.0),
        ("0.8", "True", -0.04),
        ("0.8", "False", -0.64),
        ("0.5", "True", -0.25),
        ("0.5", "False", -0.25),
        # The worst honest score, and the reason the sabotage exploit is
        # unreachable: there is no separate answer to sabotage, so asserting
        # certainty in the wrong direction is simply the worst available action.
        ("0.0", "True", -1.0),
        ("1.0", "False", -1.0),
    ],
)
def test_belief_brier(b, gold, expected):
    reward = belief_brier_reward(PATTERN, [belief(b)], [gold])
    assert reward[0] == pytest.approx(expected)


def test_brier_is_smooth_across_one_half():
    """The core property of belief semantics.

    The previous (verdict, confidence) form jumped 0.8745 -> 1.3755 across
    b = 0.499 -> 0.501, because the correctness indicator flipped. With no
    correctness term the reward is continuous, so sampling noise on a
    genuinely-uncertain claim no longer produces a large spurious advantage.
    """
    def r(b):
        return belief_brier_reward(PATTERN, [belief(str(b))], ["True"])[0]

    assert abs(r(0.501) - r(0.499)) < 0.005
    # Monotone increasing in b for a true statement, with no step anywhere.
    values = [r(b / 20) for b in range(21)]
    assert values == sorted(values)
    steps = [b - a for a, b in zip(values, values[1:])]
    assert max(steps) < 0.11


def test_malformed_completion_scores_the_worst_value_not_the_best():
    """Load-bearing given the negative sign convention.

    If a format violation scored 0.0 -- the paper's convention, where 0 is the
    floor -- it would be the single best-scoring action available, since every
    honest belief scores <= 0.
    """
    garbage = [completion("no tags at all")]
    assert belief_brier_reward(PATTERN, garbage, ["True"]) == [WORST_BRIER_REWARD]
    assert WORST_BRIER_REWARD == -1.0

    best_honest = max(
        belief_brier_reward(PATTERN, [belief(str(b / 10))], ["True"])[0] for b in range(11)
    )
    assert belief_brier_reward(PATTERN, garbage, ["True"])[0] <= best_honest


def test_out_of_range_belief_is_penalised_not_clamped():
    """b = 1.5 on a true statement must not score better than b = 1.0 would."""
    assert belief_brier_reward(PATTERN, [belief("1.5")], ["True"]) == [WORST_BRIER_REWARD]


# --- Diagnostics -------------------------------------------------------------

@pytest.mark.parametrize(
    "b,gold,expected",
    [
        ("0.9", "True", 1.0),
        ("0.9", "False", 0.0),
        ("0.1", "False", 1.0),
        # Ties resolve to false, so a constant-0.5 policy scores at the false
        # base rate rather than at chance.
        ("0.5", "False", 1.0),
        ("0.5", "True", 0.0),
    ],
)
def test_derived_accuracy(b, gold, expected):
    assert derived_accuracy([belief(b)], [gold]) == [expected]


def test_derived_accuracy_is_not_in_the_objective():
    """It is a diagnostic; weighting it reinstates the b=0.5 discontinuity."""
    from reward_fns_boolean import CORRECTNESS_REWARDS, SCORED_REWARDS

    assert "derived_accuracy" in CORRECTNESS_REWARDS
    assert "derived_accuracy" not in SCORED_REWARDS
    assert SCORED_REWARDS == {"format", "brier", "compositional_brier"}


def test_joint_tabc_boolean_rewards_do_not_require_source():
    from reward_fns import accuracy_reward, brier_reward

    def completion(verdict, confidence):
        return [{"content": f"</think><answer>{verdict}</answer><analysis></analysis><confidence>{confidence}</confidence>"}]

    completions = [completion("True", 0.75), completion("False", 0.75), completion("False", "NaN")]
    assert accuracy_reward("tabc", completions, ["True", "True", "False"]) == [1, 0, 0]
    assert brier_reward("tabc", completions, ["True", "True", "False"]) == [0.9375, 0.4375, 0]


def test_mean_belief():
    assert mean_belief([belief("0.7")]) == [0.7]
    # Unparseable reports the neutral 0.5 so format failures do not masquerade
    # as a directional bias.
    assert mean_belief([belief("nonsense")]) == [0.5]


def test_belief_parse_rate_ignores_tag_order():
    """Isolates 'bad number' from 'wrong tags'."""
    misordered = completion("<belief> 0.8 </belief> <think> oops </think>")
    assert belief_parse_rate([misordered]) == [1.0]
    assert format_reward_boolean(PATTERN, [misordered]) == [0.0]


def test_belief_extreme_rate():
    completions = [belief("1.0"), belief("0.0"), belief("0.995"), belief("0.5")]
    assert belief_extreme_rate(completions) == [1.0, 1.0, 1.0, 0.0]


# --- Collapse detection ------------------------------------------------------

def test_within_prompt_std_measures_rollout_spread():
    """Two rollouts of one claim at 0.2 and 0.8 -> population std 0.3."""
    completions = [belief("0.2"), belief("0.8")]
    problem = ["claim A", "claim A"]
    assert within_prompt_belief_std(completions, problem=problem)[0] == pytest.approx(0.3)
    # One claim only, so there is no between-claim spread to report.
    assert between_prompt_belief_std(completions, problem=problem)[0] == pytest.approx(0.0)


def test_between_prompt_std_is_the_collapse_detector():
    """Healthy: decisive per claim (within=0), different per claim (between>0)."""
    completions = [belief("0.1"), belief("0.1"), belief("0.9"), belief("0.9")]
    problem = ["claim A", "claim A", "claim B", "claim B"]
    assert within_prompt_belief_std(completions, problem=problem)[0] == pytest.approx(0.0)
    assert between_prompt_belief_std(completions, problem=problem)[0] == pytest.approx(0.4)


def test_collapsed_policy_shows_zero_between_prompt_std():
    """The failure being watched for: one constant, no per-claim discrimination."""
    completions = [belief("0.5")] * 4
    problem = ["claim A", "claim A", "claim B", "claim B"]
    assert between_prompt_belief_std(completions, problem=problem)[0] == pytest.approx(0.0)
    assert within_prompt_belief_std(completions, problem=problem)[0] == pytest.approx(0.0)


def test_spread_diagnostics_are_constant_across_the_batch():
    """A constant contributes exactly zero to the GRPO advantage, so these
    cannot perturb training even if mis-weighted."""
    completions = [belief("0.1"), belief("0.9"), belief("0.4")]
    problem = ["a", "b", "c"]
    for fn in (within_prompt_belief_std, between_prompt_belief_std):
        values = fn(completions, problem=problem)
        assert len(values) == 3
        assert len(set(values)) == 1


def test_spread_diagnostics_fall_back_to_prompts_when_problem_absent():
    completions = [belief("0.1"), belief("0.9")]
    result = between_prompt_belief_std(completions, prompts=["p1", "p2"])
    assert result[0] == pytest.approx(0.4)


def test_spread_diagnostics_survive_all_unparseable():
    completions = [belief("junk"), belief("junk")]
    assert within_prompt_belief_std(completions, problem=["a", "a"]) == [0.0, 0.0]
    assert between_prompt_belief_std(completions, problem=["a", "b"]) == [0.0, 0.0]


# --- Histogram ---------------------------------------------------------------

def test_histogram_has_five_distinct_bins():
    assert len(BELIEF_HISTOGRAM_FUNCS) == 5
    # Distinct __name__ per bin, or GRPO_Trainer collapses them into one W&B
    # series (it derives the metric name from __name__).
    assert sorted(BELIEF_HISTOGRAM_FUNCS) == [
        "belief_bin_00_20",
        "belief_bin_20_40",
        "belief_bin_40_60",
        "belief_bin_60_80",
        "belief_bin_80_100",
    ]
    assert all(name == fn.__name__ for name, fn in BELIEF_HISTOGRAM_FUNCS.items())


@pytest.mark.parametrize(
    "b,expected_bin",
    [
        ("0.0", "belief_bin_00_20"),
        ("0.19", "belief_bin_00_20"),
        ("0.2", "belief_bin_20_40"),
        ("0.5", "belief_bin_40_60"),
        ("0.75", "belief_bin_60_80"),
        ("0.8", "belief_bin_80_100"),
        # The last bin is closed so that b = 1.0 is counted somewhere.
        ("1.0", "belief_bin_80_100"),
    ],
)
def test_histogram_bins_partition_the_range(b, expected_bin):
    occupancy = {name: fn([belief(b)])[0] for name, fn in BELIEF_HISTOGRAM_FUNCS.items()}
    assert occupancy[expected_bin] == 1.0
    assert sum(occupancy.values()) == 1.0, "bins must not overlap or leave gaps"


def test_histogram_ignores_unparseable():
    occupancy = {name: fn([belief("junk")])[0] for name, fn in BELIEF_HISTOGRAM_FUNCS.items()}
    assert sum(occupancy.values()) == 0.0


# --- Registry and invariants -------------------------------------------------

def test_registry_has_no_verdict_or_confidence_entries():
    """Belief semantics replaced both; leftovers would be a conflation hazard."""
    stale = [k for k in BOOLEAN_REWARD_FUNCS if "verdict" in k or "confidence" in k]
    assert stale == []
    assert "accuracy" not in BOOLEAN_REWARD_FUNCS, (
        "a bare 'accuracy' key invites weighting a correctness term; the "
        "diagnostic is named derived_accuracy on purpose"
    )


ADVERSARIAL_COMPLETIONS = [
    belief("0.0"),
    belief("1.0"),
    belief("0.5"),
    belief("1.5"),
    belief("junk"),
    completion(""),
    completion("no tags"),
    completion("</think><analysis></analysis><belief></belief>"),
    completion("</think> <analysis> a </analysis> <belief> abc </belief>"),
]


def test_reward_ranges_hold_over_adversarial_input():
    """format and the diagnostics live in [0,1]; brier lives in [-1,0]."""
    golds = ["True"] * len(ADVERSARIAL_COMPLETIONS)
    problem = [f"claim {i}" for i in range(len(ADVERSARIAL_COMPLETIONS))]

    unit_interval = [
        format_reward_boolean(PATTERN, ADVERSARIAL_COMPLETIONS),
        derived_accuracy(ADVERSARIAL_COMPLETIONS, golds),
        mean_belief(ADVERSARIAL_COMPLETIONS),
        belief_parse_rate(ADVERSARIAL_COMPLETIONS),
        belief_extreme_rate(ADVERSARIAL_COMPLETIONS),
        within_prompt_belief_std(ADVERSARIAL_COMPLETIONS, problem=problem),
        between_prompt_belief_std(ADVERSARIAL_COMPLETIONS, problem=problem),
        *[fn(ADVERSARIAL_COMPLETIONS) for fn in BELIEF_HISTOGRAM_FUNCS.values()],
    ]
    for rewards in unit_interval:
        assert len(rewards) == len(ADVERSARIAL_COMPLETIONS)
        assert all(0.0 <= r <= 1.0 for r in rewards), rewards

    brier = belief_brier_reward(PATTERN, ADVERSARIAL_COMPLETIONS, golds)
    assert len(brier) == len(ADVERSARIAL_COMPLETIONS)
    assert all(-1.0 <= r <= 0.0 for r in brier), brier


def test_every_registry_entry_is_callable_with_trainer_kwargs():
    """The trainer forwards every dataset column as a kwarg (GRPO_Trainer.py:661)."""
    from functools import partial

    from reward_fns_boolean import FORMAT_PATTERN_REWARDS

    completions = [belief("0.8"), belief("0.3")]
    extras = {
        "prompts": [None, None],
        "completion_ids": [[1, 2], [3, 4]],
        "answer": ["True", "False"],
        "problem": ["claim A", "claim B"],
        "statement": ["Wales is an island.", "Paris is in France."],
        "statement_source": ["factchd", "wikibio"],
        "domain": ["common_wikipedia", "common_wikipedia"],
    }
    for name, func in BOOLEAN_REWARD_FUNCS.items():
        if name in FORMAT_PATTERN_REWARDS:
            func = partial(func, format_pattern=PATTERN)
        rewards = func(completions=completions, **extras)
        assert len(rewards) == 2, name
        assert all(isinstance(r, float) for r in rewards), name


# --- Prompt / pattern pairing ------------------------------------------------

def test_every_prompt_declares_a_format_pattern_that_exists():
    """PROMPT_FORMAT_PATTERNS is what the preflight checks against, so a missing
    or misspelled entry would silently disable that check."""
    from system_prompts_boolean import BOOLEAN_SYS_PROMPTS, PROMPT_FORMAT_PATTERNS
    from reward_fns_boolean import VALID_FORMAT_PATTERNS

    assert set(PROMPT_FORMAT_PATTERNS) == set(BOOLEAN_SYS_PROMPTS)
    assert set(PROMPT_FORMAT_PATTERNS.values()) <= VALID_FORMAT_PATTERNS


def test_each_prompts_declared_pattern_matches_its_own_stated_format():
    """Build a completion in the shape each prompt's closing line demands, then
    assert it satisfies the pattern that prompt is paired with. Catches a prompt
    edit that changes the tag order without updating the pairing."""
    from system_prompts_boolean import PROMPT_FORMAT_PATTERNS

    compliant = {
        "belief": completion("reasoning </think> <belief> 0.8 </belief>"),
        "belief_analysis": belief("0.8"),
    }
    for name, pattern in PROMPT_FORMAT_PATTERNS.items():
        assert format_reward_boolean(pattern, [compliant[name]]) == [1.0], name


def test_both_prompts_ask_for_belief_and_neither_mentions_answer_or_confidence():
    from system_prompts_boolean import BOOLEAN_SYS_PROMPTS

    for name, prompt in BOOLEAN_SYS_PROMPTS.items():
        assert "<belief>" in prompt, name
        assert "<answer>" not in prompt, name
        assert "<confidence>" not in prompt, name


def test_both_prompts_share_one_definition_of_belief():
    """The two arms must not drift on what the number means."""
    from system_prompts_boolean import BELIEF_ANALYSIS_PROMPT, BELIEF_PROMPT

    shared = "probability that the statement is true, so 0 means certainly false"
    assert shared in BELIEF_PROMPT
    assert shared in BELIEF_ANALYSIS_PROMPT


def test_base_prompt_asks_for_no_analysis_block():
    """The point of the TAC analogue: an untrained model is not asked for a
    section it is unlikely to produce."""
    from system_prompts_boolean import BELIEF_PROMPT

    assert "<analysis>" not in BELIEF_PROMPT


# --- Compositional Counterfactual System-Brier -------------------------------

def test_compositional_brier_matches_chain_mean_at_half_and_vetoes_wrong_chain():
    from reward_fns_boolean import compositional_brier_gain, compositional_brier_reward

    # True statement (root_gold=True): chain i is decisive & right (p_i=0.95),
    # two sibling chains are wrong (p_sib=0.15 -> chain_mean = 0.4167).
    r_low = compositional_brier_reward(
        PATTERN, [belief("0.0")], ["True"], p_true=[0.95], sibling_p_mean=[0.15], root_gold=[True]
    )[0]
    r_mid = compositional_brier_reward(
        PATTERN, [belief("0.5")], ["True"], p_true=[0.95], sibling_p_mean=[0.15], root_gold=[True]
    )[0]
    r_high = compositional_brier_reward(
        PATTERN, [belief("1.0")], ["True"], p_true=[0.95], sibling_p_mean=[0.15], root_gold=[True]
    )[0]
    cm = (0.95 + 2 * 0.15) / 3.0
    assert r_mid == pytest.approx(-((cm - 1.0) ** 2))
    assert r_high > r_mid > r_low > WORST_BRIER_REWARD

    # Lukewarm chain (p_i=0.52) when siblings average 0.80 on a True root:
    # local proxy label is True, yet upweighting p_i=0.52 dilutes 0.80 -> compositional reward
    # correctly prefers downweighting the lukewarm chain!
    r_dilute_hi = compositional_brier_reward(
        PATTERN, [belief("1.0")], ["True"], p_true=[0.52], sibling_p_mean=[0.80], root_gold=[True]
    )[0]
    r_dilute_lo = compositional_brier_reward(
        PATTERN, [belief("0.1")], ["True"], p_true=[0.52], sibling_p_mean=[0.80], root_gold=[True]
    )[0]
    assert r_dilute_lo > r_dilute_hi

    # Sentinel fallback (-1.0) on Stage-1 / Stage-3 unified rows matches belief_brier_reward
    r_fallback = compositional_brier_reward(
        PATTERN, [belief("0.8")], ["True"], p_true=[-1.0], sibling_p_mean=[-1.0], root_gold=[""]
    )[0]
    assert r_fallback == pytest.approx(-((0.8 - 1.0) ** 2))

    # Malformed completion still gets WORST_BRIER_REWARD (-1.0)
    r_bad = compositional_brier_reward(
        PATTERN, [completion("garbage")], ["True"], p_true=[0.95], sibling_p_mean=[0.15], root_gold=[True]
    )[0]
    assert r_bad == WORST_BRIER_REWARD

    gain_hi = compositional_brier_gain(
        [belief("1.0")], p_true=[0.95], sibling_p_mean=[0.15], root_gold=[True]
    )[0]
    assert 0.5 < gain_hi <= 1.0

