"""System prompts for the boolean (True/False) fact-verification domain.

Counterpart to `system_prompts.py` specifically for True/False fact-verification. 
It lives in a separate module rather than extending
the original because the original's analysis guidelines are math-specific and expect an <answer> tag, which is not present in the boolean domain.
The boolean domain uses a <belief> tag instead, and the analysis guidelines are adapted to be more general and fact-verification specific.

## Belief semantics

The model emits a single scalar in <belief> tags:

    b = P(the statement is true),  b in [0, 1]

There is no answer channel and no verdict. Accuracy, when needed for reporting,
is *derived* as `1[b > 0.5]`.

This is deliberately NOT the paper's (answer, confidence) parameterisation, where
confidence means P(my own verdict is correct). On a binary task that form makes
the total reward discontinuous at b = 0.5, because the correctness indicator
flips there while the Brier term stays smooth -- so items whose honest belief sits
near 0.5 return bimodal rewards from sampling noise alone, and GRPO reads that
noise as high advantage. Belief semantics removes the discontinuity by removing
the correctness term from the objective entirely; see `reward_fns_boolean` for
the reward itself.

The word "confidence" is avoided throughout, because the two quantities are easy
to conflate and conflating them corrupts every calibration metric downstream.

The whole [0, 1] range is meaningful: 0 asserts the statement is certainly false,
1 that it is certainly true, and 0.5 that the model has no information either
way. Unlike the old parameterisation there is no incoherent half of the range, so
nothing here constrains which side of 0.5 the model may report.
"""

# --- User-side task framing --------------------------------------------------
# Applied by `data/creation_scripts/btprop.py` when building the `problem`
# column. Task-specific output-format instructions belong in `problem` rather
# than the system prompt; this follows the precedent in
# `data/creation_scripts/hotpotqa.py`, which appends its exact-match instruction
# to `problem` the same way. Keeping the template here gives the builder, the
# tests, and the build manifest a single source of truth to hash.

BELIEF_TASK_INSTRUCTION = (
    "Report your probability that the statement above is true. A statement counts as true only "
    "if all of it is accurate. If any part of it is inaccurate, the statement is false. "
    "Respond with a single number between 0 and 1 inside the <belief> </belief> tags. "
    "Do not put any other words, sentences or reasoning inside the <belief> </belief> tags."
)

BELIEF_TASK_TEMPLATE = (
    "STATEMENT: {statement}\n\n"
    + BELIEF_TASK_INSTRUCTION
)

# Phase-3 (context-aware) variant: adds a retrieved EVIDENCE block between the
# statement and the instruction, closed-book -> context-conditioned. No
# REASONING slot -- BTProp Phase 1 (BENGAL/BTProp/src/rlcr_belief.py) found that
# a prior judge's reasoning leaks its own {"p_true": ...} verdict, so training
# on it would teach copy-the-number rather than calibration. This string is the
# training-side half of a cross-repo parity contract: BTProp's
# `src/rlcr_belief.PHASE1_EVIDENCE_TMPL` must build the identical user message
# from the same (statement, evidence) pair. `tests/test_evidence_template.py`
# and BTProp's `tests/test_rlcr_belief.py` both pin `BELIEF_TASK_INSTRUCTION`'s
# text verbatim so the two repos cannot drift apart without a failing test on
# at least one side.
BELIEF_TASK_TEMPLATE_EVIDENCE = (
    "STATEMENT: {statement}\n\n"
    "EVIDENCE:\n{evidence}\n\n"
    + BELIEF_TASK_INSTRUCTION
)


# --- System prompts ----------------------------------------------------------
# Two prompts, each a minimal adaptation of its paper counterpart, named after
# their tag structure the way the originals are (tac / tabc_long, not by arm):
#
#   belief           <- TAC_PROMPT        think -> belief
#   belief_analysis  <- TABC_LONG_PROMPT  think -> analysis -> belief
#
# Structural changes are only those belief semantics forces: no <answer> tag, and
# <confidence> (P my answer is correct) becomes <belief> (P the statement is
# true). Note the "all of it must be accurate" rule lives in
# BELIEF_TASK_TEMPLATE above, so it is not repeated in either prompt.
#
# The belief sentence is shared verbatim between the two so the two arms cannot
# drift apart on what the number means.

_BELIEF_SENTENCE = (
    "The belief is a number between 0 and 1 (inclusive) enclosed within <belief> </belief> tags. It is the "
    "probability that the statement is true, so 0 means certainly false and 1 means certainly true."
)

# Analogue of `system_prompts.TAC_PROMPT`, which the paper's eval configs use for
# the untrained Base arm. No analysis block, so an untrained model is not asked
# for a section it is unlikely to produce.
BELIEF_PROMPT = (
    "A conversation between User and Assistant. The user presents a factual statement, and the Assistant "
    "assesses it. The assistant first thinks about the statement in the mind and then provides the user with "
    "its belief. "
    + _BELIEF_SENTENCE +
    "The final format that must be followed is : <think> reasoning process here </think>"
    "<belief> belief here (number between 0 and 1) </belief>"
)

# Analogue of `system_prompts.TABC_LONG_PROMPT`.
#
# All seven of the original's analysis guidelines are kept, in their original
# order and second-person voice. Only three phrases change, all of them to move
# off the math domain: "question" -> "statement" (1, 3, 4), the lemma/proof
# example (4), and "alternate approaches" -> "alternate readings" (5). The single
# first-person instance in guideline 3 is the original's, and it is quoted output
# rather than an instruction.
BELIEF_ANALYSIS_PROMPT = (
    "A conversation between User and Assistant. The user presents a factual statement, and the Assistant "
    "assesses it. The assistant first thinks about the statement in the mind, then analyzes its uncertainty "
    "about the statement and then provides the user with its belief. "
    + _BELIEF_SENTENCE +
    "The analysis about uncertainty is enclosed within <analysis> </analysis> tags. The assistant should reason "
    "about its uncertainty about the statement within these tags."
    "Here are some guidelines for the analysis: "
    "1. Your task is to point out things where the model could be wrong in its thinking, or things where there might be ambiguity in the statement, or in the reasoning process itself.\n"
    "2. You should not suggest ways of fixing the response, your job is only to reason about uncertainties.\n"
    "3. For some statements, the response might be correct. In these cases, It is also okay to have only a small number of uncertainties and then explictly say that I am unable to spot more uncertainties.\n"
    "4. Uncertainties might be different from errors. For example, uncertainties may arise from ambiguities in the statement, or from the limits of what you are able to recall about it. \n"
    "5. If there are alternate readings of the statement that may lead to different answers, you should mention them.\n"
    "6. List out plausible uncertainties, do not make generic statements, be as specific about uncertainties as possible.\n"
    "7. Enclose this uncertainty analysis within <analysis> </analysis> tags.\n"
    "The final format that must be followed is : <think> reasoning process here </think><analysis> analysis about uncertainty here</analysis> <belief> belief here (number between 0 and 1) </belief>"
)


# --- Lookup ------------------------------------------------------------------

BOOLEAN_SYS_PROMPTS = {
    "belief": BELIEF_PROMPT,
    "belief_analysis": BELIEF_ANALYSIS_PROMPT,
}

# The `format_pattern` (see `reward_fns_boolean.FORMAT_PATTERNS`) that each
# prompt's compliant output satisfies. `scripts/check_boolean_setup.py` hard-fails
# a training config that pairs them wrongly, because a mismatch pins the format
# reward to zero for the entire run and looks like a training failure rather than
# a config error.
#
# Only training reads `format_pattern`; the eval driver ignores it and parses the
# belief leniently, so an eval config can use either prompt freely.
PROMPT_FORMAT_PATTERNS = {
    "belief": "think_belief",
    "belief_analysis": "think_analysis_belief",
}


def get_boolean_sys_prompt(sys_prompt_name):
    """Resolve a boolean-domain system prompt by name.

    Mirrors `system_prompts.get_sys_prompt`, including raising on an unknown
    name rather than falling back to a default -- a typo in a config should stop
    the run, not silently train against the wrong prompt.
    """
    if sys_prompt_name not in BOOLEAN_SYS_PROMPTS:
        raise ValueError(
            f"Invalid boolean system prompt name: {sys_prompt_name}. "
            f"Valid names are: {sorted(BOOLEAN_SYS_PROMPTS)}"
        )
    return BOOLEAN_SYS_PROMPTS[sys_prompt_name]
