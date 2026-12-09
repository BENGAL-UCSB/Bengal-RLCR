"""GRPO reward functions for the boolean (True/False) fact-verification domain.

Counterpart to `reward_fns.py`. It exists as a separate module because neither
correctness checker in the original works here: `math_verify.parse` is a symbolic
math matcher, and the normalized exact-match path is gated behind
`source[0] == 'hotpot'` (`reward_fns.py:80`).

## Belief semantics, and why the correctness term is gone

The model emits one scalar, `b = P(the statement is true)`, in <belief> tags.
There is no verdict and no answer channel. The objective is pure Brier against
the gold label:

    R_brier = -(b - 1[label is true])^2

The paper's form is `0.5*format + 0.5*accuracy + 0.5*brier`, where accuracy is a
0/1 correctness indicator and Brier scores confidence against that indicator.
On a binary task that total is discontinuous at b = 0.5: measured on the previous
implementation of this module, a true statement scored 0.8745 at b = 0.499 and
1.3755 at b = 0.501. The 0.501 jump is entirely the accuracy term flipping; the
Brier term moved only 0.7490 -> 0.7510. So claims whose honest belief sits near
0.5 return bimodal rewards from sampling noise alone, GRPO reads that spread as
high advantage, and the resulting gradient pushes belief *away* from 0.5 -- toward
the overconfidence RLCR exists to prevent.

Dropping the correctness term removes the discontinuity. Worth knowing: under a
coherent (verdict, confidence) policy -- verdict = argmax(b), confidence =
max(b, 1-b) -- the paper's Brier term already equals `1 - (1-b)^2` on both sides
of 0.5, i.e. it was algebraically the same as belief-Brier. The substantive
changes here are therefore (a) removing the correctness term from the objective
and (b) parameterising belief directly, so an incoherent (verdict, confidence)
pair is unrepresentable.

The paper's sabotage concern -- reporting confidence 0 on a deliberately wrong
answer -- is unreachable here, because there is no separate answer to sabotage.
`b = 0` on a true statement scores -1.0, the worst value available.

## Sign convention (read this before touching WORST_BRIER_REWARD)

The reward is negative-is-worse: 0.0 is a perfect score and -1.0 the worst. That
inverts the paper's `1 - (...)^2` form, and it makes the format-violation
sentinel load-bearing. A malformed completion must be assigned
`WORST_BRIER_REWARD = -1.0`; assigning 0.0, as the paper's code does, would make
emitting garbage the single highest-scoring action available.

Note that `eval/check_functions_boolean.py` reports Brier as a positive *loss*
(lower is better), matching `data/BTProp/source/v0/baselines.json`. Reward and
metric therefore differ by a sign; both are labelled at their definitions.

Standard library only -- no numpy, no math_verify. That keeps the module
importable and unit-testable without a GPU stack, which is what makes
`tests/test_reward_fns_boolean.py` runnable on a laptop.
"""

import re
import statistics

# --- Tags, patterns and constants --------------------------------------------

BELIEF_PATTERN = r"<belief>(.*?)</belief>"

# Structural patterns, keyed by the `format_pattern` config value. Descriptive
# names are used instead of the original's letter codes (ta / tac / tabc / tbac):
# those letters mean think/answer/analysis/confidence, and reusing them for a tag
# set with no answer and no confidence would invite exactly the conflation this
# module is trying to remove.
# Each pattern is satisfied by exactly one prompt; the pairing is declared in
# `system_prompts_boolean.PROMPT_FORMAT_PATTERNS` and enforced by the preflight.
# The patterns are mutually exclusive -- an <analysis> block makes a completion
# fail `think_belief`, and its absence makes one fail `think_analysis_belief` --
# so a mismatched pair pins the format reward to zero rather than degrading.
FORMAT_PATTERNS = {
    "think_belief": r".*?</think>\s*<belief>.*?</belief>\s*\Z",
    "think_analysis_belief": (
        r".*?</think>\s*<analysis>.*?</analysis>\s*<belief>.*?</belief>\s*\Z"
    ),
}
VALID_FORMAT_PATTERNS = frozenset(FORMAT_PATTERNS)

# Assigned when a completion is malformed or its belief is unparseable. Must stay
# the minimum of -(b - y)^2 over b, y in [0,1] -- see the sign-convention note in
# the module docstring.
WORST_BRIER_REWARD = -1.0

# Gold label vocabulary. This covers only the dataset's own `answer` column, not
# model output: the model emits a number, never a word.
TRUE_LABELS = frozenset({"true", "t", "yes", "1"})
FALSE_LABELS = frozenset({"false", "f", "no", "0"})

# Belief reported at or beyond these bounds counts as "extreme" for diagnostics.
EXTREME_BELIEF_MARGIN = 0.01

# Neutral stand-in for an unparseable belief in diagnostics whose range is a
# probability, so that format failures do not masquerade as a directional bias.
_UNPARSEABLE_NEUTRAL = 0.5


# --- Parsing -----------------------------------------------------------------

def normalize_label_text(s):
    """Lowercase and strip whitespace from a gold label."""
    return str(s).strip().lower()


def gold_to_indicator(answer):
    """Map a gold `answer` value to 1.0 (true) or 0.0 (false).

    Accepts a bool or a string, because `load_dataset("csv", ...)` type-infers a
    column of "True"/"False" text as boolean. Raises rather than guessing: a
    silently mismapped label would invert the training signal.
    """
    if isinstance(answer, bool):
        return 1.0 if answer else 0.0
    normalized = normalize_label_text(answer)
    if normalized in TRUE_LABELS:
        return 1.0
    if normalized in FALSE_LABELS:
        return 0.0
    raise ValueError(
        f"Gold answer {answer!r} is not a recognised True/False label. "
        "The dataset builder should emit only 'True' or 'False'."
    )


def extract_belief(text):
    """Extract `b = P(statement is true)` from a completion.

    Returns a float in [0, 1], or None when the belief is missing, unparseable or
    out of range. None means *unscoreable*: callers assign
    `WORST_BRIER_REWARD` rather than clamping, so that an out-of-range value is
    penalised as the format violation it is instead of being quietly repaired
    into a plausible-looking score.

    The last <belief> block wins, matching the convention used throughout
    `reward_fns.py`.
    """
    matches = re.findall(BELIEF_PATTERN, text, re.DOTALL | re.MULTILINE)
    if not matches:
        return None

    # Strip markdown emphasis and trailing sentence punctuation, which models add
    # freely ("**0.8**", "0.8."). Only trailing punctuation is stripped, so the
    # decimal point in "0.8" survives.
    raw = re.sub(r"[*_`~]", "", matches[-1]).strip().rstrip(".,;:")
    try:
        value = float(raw)
    except ValueError:
        return None
    if not 0.0 <= value <= 1.0:
        return None
    return value


def _completion_texts(completions):
    """Unpack TRL's conversational completion structure into plain strings."""
    return [completion[0]["content"] for completion in completions]


def _beliefs(completions):
    return [extract_belief(content) for content in _completion_texts(completions)]


def _format_regex(format_pattern):
    if format_pattern not in FORMAT_PATTERNS:
        raise ValueError(
            f"Unknown format_pattern: {format_pattern}. "
            f"Valid patterns are: {sorted(FORMAT_PATTERNS)}"
        )
    return FORMAT_PATTERNS[format_pattern]


# --- Format and calibration --------------------------------------------------

def format_reward_boolean(format_pattern, completions, **kwargs):
    """1.0 if the completion is structurally well-formed AND scoreable, else 0.0.

    Two conditions, both required:
      1. The tag ordering matches `format_pattern`.
      2. The <belief> span parses to a float in [0, 1].

    Condition 2 is where out-of-range and unparseable beliefs are rejected. It is
    handled here, rather than by clamping in `extract_belief`, so that the model
    is penalised for producing them.
    """
    regex = _format_regex(format_pattern)
    rewards = []
    for content in _completion_texts(completions):
        if not re.match(regex, content, re.DOTALL | re.MULTILINE):
            rewards.append(0.0)
            continue
        if extract_belief(content) is None:
            rewards.append(0.0)
            continue
        rewards.append(1.0)
    return rewards


def belief_brier_reward(format_pattern, completions, answer, **kwargs):
    """-(b - 1[label is true])^2, or WORST_BRIER_REWARD on a format violation.

    This is the whole objective apart from the format reward. It is smooth in `b`
    across the entire range, which is the point of belief semantics; there is no
    correctness term and therefore no discontinuity at b = 0.5.
    """
    format_rewards = format_reward_boolean(format_pattern, completions)
    rewards = []
    for content, gold, fr in zip(_completion_texts(completions), answer, format_rewards):
        if fr == 0.0:
            rewards.append(WORST_BRIER_REWARD)
            continue
        belief = extract_belief(content)
        rewards.append(-((belief - gold_to_indicator(gold)) ** 2))
    return rewards


def _valid_prob_scalar(value):
    """Parse an optional float in [0, 1] from a dataset column value, else None."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f < 0.0 or f > 1.0:  # NaN or out-of-range sentinel (e.g. -1.0)
        return None
    return f


def compositional_brier_reward(
    format_pattern,
    completions,
    answer,
    p_true=None,
    sibling_p_mean=None,
    root_gold=None,
    **kwargs,
):
    """Aggregator-consistent counterfactual System-Brier reward for Stage-5 credibility w_i.

    In ReCCon Stage 5, chain i's belief `w_i` weights chain i's estimate `p_i` inside
    `p_rw = sum_j(w_j * p_j) / sum_j(w_j)`. Optimising local proxy labels
    `1[(p_i >= 0.5) == y_root]` ignores both `p_i`'s calibration magnitude (0.51 vs 0.98)
    and what the sibling chains predicted.

    Under neutral sibling weights `w_j = w_k = 0.5` (total sibling weight 1.0, with mean
    estimate `p_sib = 0.5 * (p_j + p_k)`), the counterfactual aggregated root prediction is:

        p_sys(w_i) = (w_i * p_i + 1.0 * p_sib) / (w_i + 1.0)

    Notice the exact algebraic anchor at `w_i = 0.5`:
        p_sys(0.5) = (0.5 * p_i + p_sib) / 1.5 == (p_1 + p_2 + p_3) / 3 == chain_mean.
    Reporting `w_i > 0.5` pulls the system estimate from `chain_mean` toward `p_i`;
    reporting `w_i < 0.5` pushes it toward the sibling mean `p_sib` (`w_i = 0` vetoes
    chain i completely). Scoring `-(p_sys(w_i) - y_root)^2` is smooth over [0, 1],
    scales gradients automatically by chain leverage `|p_i - p_sib|`, and stays in
    [-1, 0] so `WORST_BRIER_REWARD = -1.0` strictly dominates malformed rollouts.

    When `p_true`, `sibling_p_mean`, or `root_gold` are absent or carry a non-Stage-5
    sentinel (e.g. `-1.0` on Stage-1 / Stage-3 rows in unified multi-role training),
    falls back per-example to standard `-(b - y)^2`.
    """
    format_rewards = format_reward_boolean(format_pattern, completions)
    n = len(completions)
    p_list = p_true if p_true is not None else [None] * n
    sib_list = sibling_p_mean if sibling_p_mean is not None else [None] * n
    rg_list = root_gold if root_gold is not None else [None] * n

    rewards = []
    for content, gold, fr, pi_raw, sib_raw, rg_raw in zip(
        _completion_texts(completions), answer, format_rewards, p_list, sib_list, rg_list
    ):
        if fr == 0.0:
            rewards.append(WORST_BRIER_REWARD)
            continue
        w_i = extract_belief(content)
        pi = _valid_prob_scalar(pi_raw)
        psib = _valid_prob_scalar(sib_raw)
        if pi is not None and psib is not None and rg_raw is not None and str(rg_raw).strip() != "":
            y_root = gold_to_indicator(rg_raw)
            p_sys = (w_i * pi + psib) / (w_i + 1.0)
            rewards.append(-((p_sys - y_root) ** 2))
        else:
            rewards.append(-((w_i - gold_to_indicator(gold)) ** 2))
    return rewards


def compositional_brier_gain(
    completions,
    p_true=None,
    sibling_p_mean=None,
    root_gold=None,
    **kwargs,
):
    """Diagnostic in [0, 1]: `0.5 + 0.5 * ((chain_mean - y_root)^2 - (p_sys(w_i) - y_root)^2)`.

    Values > 0.5 mean `w_i` improved root Brier loss over equal-weight `chain_mean`;
    0.5 means neutral (or non-Stage-5 / unparseable row). Mapped into [0, 1] so all
    boolean diagnostics share the unit-interval invariant.
    """
    n = len(completions)
    p_list = p_true if p_true is not None else [None] * n
    sib_list = sibling_p_mean if sibling_p_mean is not None else [None] * n
    rg_list = root_gold if root_gold is not None else [None] * n

    out = []
    for b, pi_raw, sib_raw, rg_raw in zip(_beliefs(completions), p_list, sib_list, rg_list):
        pi = _valid_prob_scalar(pi_raw)
        psib = _valid_prob_scalar(sib_raw)
        if b is None or pi is None or psib is None or rg_raw is None or str(rg_raw).strip() == "":
            out.append(0.5)
            continue
        y_root = gold_to_indicator(rg_raw)
        p_cm = (pi + 2.0 * psib) / 3.0
        p_sys = (b * pi + psib) / (b + 1.0)
        gain = ((p_cm - y_root) ** 2) - ((p_sys - y_root) ** 2)
        out.append(max(0.0, min(1.0, 0.5 + 0.5 * gain)))
    return out


# --- Diagnostics -------------------------------------------------------------
# Register these with weight ~1e-6 so they are logged to W&B without affecting
# the objective. This reuses the trick the paper's own configs already apply to
# `mean_confidence` and `confidence_one_or_zero`.
#
# `derived_accuracy` in particular must NEVER carry real weight: doing so
# reintroduces the discontinuity at b = 0.5 that this module exists to remove.
# `scripts/check_boolean_setup.py` fails a config that weights it.

def derived_accuracy(completions, answer, **kwargs):
    """Accuracy derived from belief as `1[b > 0.5]`, for reporting only.

    Ties (b exactly 0.5) resolve to false, so a model that reports 0.5 on
    everything scores at the false base rate rather than at chance.
    """
    rewards = []
    for belief, gold in zip(_beliefs(completions), answer):
        if belief is None:
            rewards.append(0.0)
            continue
        rewards.append(float((belief > 0.5) == (gold_to_indicator(gold) == 1.0)))
    return rewards


def mean_belief(completions, **kwargs):
    """Mean reported belief. Should track the split's base rate (0.5 on train)."""
    return [_UNPARSEABLE_NEUTRAL if b is None else b for b in _beliefs(completions)]


def belief_parse_rate(completions, **kwargs):
    """Fraction of completions whose <belief> span yields a usable number.

    Unlike `format_reward_boolean` this ignores tag ordering, which isolates
    "the model wrote a bad number" from "the model got the tags wrong".
    """
    return [float(b is not None) for b in _beliefs(completions)]


def belief_extreme_rate(completions, **kwargs):
    """Fraction of beliefs pinned to the ends of the range (<=0.01 or >=0.99)."""
    rewards = []
    for belief in _beliefs(completions):
        if belief is None:
            rewards.append(0.0)
            continue
        extreme = belief <= EXTREME_BELIEF_MARGIN or belief >= 1.0 - EXTREME_BELIEF_MARGIN
        rewards.append(float(extreme))
    return rewards


# --- Collapse detection ------------------------------------------------------
# Two spreads, which mean opposite things:
#
#   within_prompt_belief_std   spread of b across rollouts of the SAME claim.
#                              Shrinking is expected and healthy -- it is the
#                              policy becoming decisive about each claim.
#   between_prompt_belief_std  spread of per-claim mean b ACROSS claims.
#                              Shrinking is the alarm: the model has learned one
#                              constant number instead of per-claim
#                              discrimination. On the balanced train split a
#                              useful policy keeps this well above zero.
#
# Both return the same value for every completion in the batch. That is
# deliberate: a constant contributes exactly zero to the GRPO advantage, so these
# cannot perturb training even if mis-weighted. The consequence is that the
# logged number is the mean of each process's local statistic, since GRPO gathers
# per-completion rewards and averages them.

def _beliefs_by_prompt(completions, kwargs):
    """Group parseable beliefs by the prompt they were sampled for.

    Grouping is keyed on the `problem` column when present, falling back to the
    `prompts` kwarg. Both are forwarded by the trainer (`GRPO_Trainer.py:661`).
    """
    keys = kwargs.get("problem")
    if keys is None:
        prompts = kwargs.get("prompts")
        keys = [str(p) for p in prompts] if prompts is not None else [""] * len(completions)

    groups = {}
    for key, belief in zip(keys, _beliefs(completions)):
        if belief is not None:
            groups.setdefault(key, []).append(belief)
    return groups


def _broadcast(value, completions):
    return [value] * len(completions)


def within_prompt_belief_std(completions, **kwargs):
    """Mean over claims of the belief spread within that claim's rollouts."""
    groups = _beliefs_by_prompt(completions, kwargs)
    if not groups:
        return _broadcast(0.0, completions)
    spreads = [statistics.pstdev(values) if len(values) > 1 else 0.0 for values in groups.values()]
    return _broadcast(statistics.fmean(spreads), completions)


def between_prompt_belief_std(completions, **kwargs):
    """Spread of per-claim mean belief across claims. The collapse detector."""
    groups = _beliefs_by_prompt(completions, kwargs)
    if len(groups) < 2:
        return _broadcast(0.0, completions)
    means = [statistics.fmean(values) for values in groups.values()]
    return _broadcast(statistics.pstdev(means), completions)


# --- Belief histogram --------------------------------------------------------
# GRPO's reward interface returns one scalar per completion, so a histogram is
# expressed as one occupancy metric per bin. Each is the fraction of completions
# whose belief fell in that bin, and together they plot the distribution of b
# over training. Watching the shape is how confidence collapse gets caught early:
# mass piling into the middle bin means the policy has stopped discriminating,
# mass piling into the end bins means it has gone overconfident.

BELIEF_HISTOGRAM_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _make_belief_bin(lo, hi, is_last):
    """Build a named occupancy reward for one histogram bin."""
    def belief_bin(completions, **kwargs):
        rewards = []
        for belief in _beliefs(completions):
            if belief is None:
                rewards.append(0.0)
                continue
            inside = lo <= belief <= hi if is_last else lo <= belief < hi
            rewards.append(float(inside))
        return rewards

    # A distinct __name__ per bin is required: GRPO_Trainer derives the W&B metric
    # name from it, so shared names would collapse the bins into one series.
    belief_bin.__name__ = f"belief_bin_{int(lo * 100):02d}_{int(hi * 100):02d}"
    return belief_bin


BELIEF_HISTOGRAM_FUNCS = {}
for _i in range(len(BELIEF_HISTOGRAM_EDGES) - 1):
    _lo, _hi = BELIEF_HISTOGRAM_EDGES[_i], BELIEF_HISTOGRAM_EDGES[_i + 1]
    _fn = _make_belief_bin(_lo, _hi, is_last=_i == len(BELIEF_HISTOGRAM_EDGES) - 2)
    BELIEF_HISTOGRAM_FUNCS[_fn.__name__] = _fn
del _i, _lo, _hi, _fn


# --- Registry ----------------------------------------------------------------
# The single source of truth for the names usable in a config's `reward_funcs`.
# It lives here rather than in `rl_runner_boolean.py` so that
# `scripts/check_boolean_setup.py` can validate a config without importing torch
# or trl -- which is what lets the preflight run on a laptop.

BOOLEAN_REWARD_FUNCS = {
    # Scored rewards. These take `format_pattern` as their first argument and
    # must be bound with functools.partial before use.
    "format": format_reward_boolean,
    "brier": belief_brier_reward,
    "compositional_brier": compositional_brier_reward,
    # Diagnostics (register at ~1e-6 weight).
    "compositional_brier_gain": compositional_brier_gain,
    "derived_accuracy": derived_accuracy,
    "mean_belief": mean_belief,
    "belief_parse_rate": belief_parse_rate,
    "belief_extreme_rate": belief_extreme_rate,
    "within_prompt_belief_std": within_prompt_belief_std,
    "between_prompt_belief_std": between_prompt_belief_std,
    **BELIEF_HISTOGRAM_FUNCS,
}

# Rewards whose signature begins with `format_pattern`.
FORMAT_PATTERN_REWARDS = frozenset({"format", "brier", "compositional_brier"})

# Rewards expected to carry real weight.
SCORED_REWARDS = frozenset({"format", "brier", "compositional_brier"})

# Rewards that must never carry real weight, because weighting them reintroduces
# the reward discontinuity at b = 0.5 that belief semantics removes.
CORRECTNESS_REWARDS = frozenset({"derived_accuracy"})


# --- Self-check --------------------------------------------------------------
# Matches the convention in `reward_fns.py`. The authoritative suite is
# `tests/test_reward_fns_boolean.py`; this is a zero-dependency smoke check.

if __name__ == "__main__":
    def _completion(text):
        return [[{"role": "assistant", "content": text}]]

    good = "thinking </think> <analysis> some doubts </analysis> <belief> 0.8 </belief>"
    assert format_reward_boolean("think_analysis_belief", _completion(good)) == [1.0]
    # Brier on a true statement: -(0.8 - 1)^2 = -0.04
    assert abs(belief_brier_reward("think_analysis_belief", _completion(good), ["True"])[0] + 0.04) < 1e-9
    # Brier on a false statement: -(0.8 - 0)^2 = -0.64
    assert abs(belief_brier_reward("think_analysis_belief", _completion(good), ["False"])[0] + 0.64) < 1e-9

    # The reward is smooth across b = 0.5: no jump, unlike the verdict form.
    def _brier_at(belief):
        text = f"t </think> <analysis> a </analysis> <belief> {belief} </belief>"
        return belief_brier_reward("think_analysis_belief", _completion(text), ["True"])[0]

    assert abs(_brier_at(0.51) - _brier_at(0.49)) < 0.03

    # A malformed completion must score the WORST value, not the best.
    garbage = "no tags at all"
    assert belief_brier_reward("think_analysis_belief", _completion(garbage), ["True"]) == [-1.0]

    assert extract_belief("<belief> **0.75**. </belief>") == 0.75
    assert extract_belief("<belief> 1.5 </belief>") is None
    assert extract_belief("<belief> 80% </belief>") is None
    assert extract_belief("<belief> True </belief>") is None

    print("reward_fns_boolean self-check passed")
