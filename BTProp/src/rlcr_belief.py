"""Vendored RLCR-Boolean belief head for BTProp Phase-1 leaf calibration.

Cross-repo import of BENGAL-RLCR-Boolean is forbidden (no package, sys.path
hacks banned). This module vendors the exact system prompt, the instruction
sentence from BELIEF_TASK_TEMPLATE, and the strict extract_belief parser.
Parity with the RLCR source is pinned by tests/test_rlcr_belief.py.

Phase 1 feeds statement + evidence + prior-judge reasoning into a closed-book
trained belief head (OOD by design; Phase 3 retrains on context). Unparseable
beliefs return None — callers must not fall back to 0.5.
"""
from __future__ import annotations

import re

# --- Vendored from BENGAL-RLCR-Boolean/system_prompts_boolean.py -------------
# BELIEF_ANALYSIS_PROMPT (training default sys_prompt_name=belief_analysis).

_BELIEF_SENTENCE = (
    "The belief is a number between 0 and 1 (inclusive) enclosed within <belief> </belief> tags. It is the "
    "probability that the statement is true, so 0 means certainly false and 1 means certainly true."
)

BELIEF_SYSTEM_PROMPT = (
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

# Instruction sentence from BELIEF_TASK_TEMPLATE (verbatim after STATEMENT).
# Kept as a named constant so tests can assert parity without formatting.
BELIEF_TASK_INSTRUCTION = (
    "Report your probability that the statement above is true. A statement counts as true only "
    "if all of it is accurate. If any part of it is inaccurate, the statement is false. "
    "Respond with a single number between 0 and 1 inside the <belief> </belief> tags. "
    "Do not put any other words, sentences or reasoning inside the <belief> </belief> tags."
)

# Phase-1 user template: STATEMENT + EVIDENCE + PRIOR REASONING + instruction.
# PRIOR REASONING often ends with the original judge's {"p_true": ...}; Base
# copies that into <belief>, so leave_base with reasoning is a null arm.
PHASE1_TASK_TMPL = (
    "STATEMENT: {statement}\n\n"
    "EVIDENCE:\n{evidence}\n\n"
    "PRIOR REASONING:\n{reasoning}\n\n"
    + BELIEF_TASK_INSTRUCTION
)

# Ablation / cleaner Base floor: statement + evidence only (no score leak).
PHASE1_EVIDENCE_TMPL = (
    "STATEMENT: {statement}\n\n"
    "EVIDENCE:\n{evidence}\n\n"
    + BELIEF_TASK_INSTRUCTION
)

# P2 root: same belief question, context is the chain's claims (no numeric
# scores — a prior probability in the prompt is what Phase 1 showed Base copies).
ROOT_CHAIN_TMPL = (
    "STATEMENT: {statement}\n\n"
    "REASONING CHAIN:\n{chain}\n\n"
    + BELIEF_TASK_INSTRUCTION
)

# Ablation: root statement only. Byte-identical to RLCR closed-book
# BELIEF_TASK_TEMPLATE (STATEMENT + instruction, no chain / evidence).
ROOT_ONLY_TMPL = (
    "STATEMENT: {statement}\n\n"
    + BELIEF_TASK_INSTRUCTION
)

# P2 chain reliability, posed as a statement so the belief head still answers
# P(statement true). The chain text must not contain judge probabilities.
CHAIN_RELIABLE_STATEMENT = (
    "The reasoning chain below is reliable: every step follows from the steps "
    "it depends on, and together the steps are a sound basis for judging the root claim."
)
CHAIN_RELIABLE_TMPL = (
    "STATEMENT: " + CHAIN_RELIABLE_STATEMENT + "\n\n"
    "ROOT CLAIM:\n{statement}\n\n"
    "REASONING CHAIN:\n{chain}\n\n"
    + BELIEF_TASK_INSTRUCTION
)

BELIEF_PATTERN = r"<belief>(.*?)</belief>"

# Cap matches cot_chain_pipeline._build_evidence_block (closure; cannot import).
EVIDENCE_CAP = 6000
_EMPTY_EVIDENCE = "(no evidence retrieved)"


def evidence_block(search_history: list | None, cap: int = EVIDENCE_CAP) -> str:
    """Format step_conf search_history into a single evidence string.

    Parity with src/cot_chain_pipeline.py:_build_evidence_block: drop ERROR
    results, join with blank lines, truncate to `cap`, empty -> sentinel.
    """
    blocks = []
    for h in search_history or []:
        res = h.get("result")
        if res and not str(res).startswith("ERROR"):
            blocks.append(str(res))
    if not blocks:
        return _EMPTY_EVIDENCE
    return ("\n\n".join(blocks))[:cap]


_DEPLOY_EV_LINE = re.compile(
    r"^\[(\d+)\]\s*(.+?)(?::\s*)(.*)$", re.DOTALL
)


def evidence_to_train_format(evidence: str) -> str:
    """Rewrite deploy `[N] Title: text` lines as train `[Title] text`.

    Content is preserved; only the wrapper changes. Sentinels and already-train
    shaped blocks are left untouched. Used by --evidence_format train.
    """
    if not evidence or evidence in (_EMPTY_EVIDENCE,):
        return evidence
    if evidence.startswith("(retrieval error"):
        return evidence
    out = []
    for block in evidence.split("\n\n"):
        m = _DEPLOY_EV_LINE.match(block.strip())
        if m:
            title, body = m.group(2).strip(), m.group(3).strip()
            out.append(f"[{title}] {body}".strip())
        else:
            out.append(block)
    return "\n\n".join(out)


def extract_belief(text: str) -> float | None:
    """Strict belief parse: last <belief> wins; out-of-range / missing -> None.

    Vendored from BENGAL-RLCR-Boolean/reward_fns_boolean.extract_belief.
    Does not clamp and does not fall back to 0.5.
    """
    matches = re.findall(BELIEF_PATTERN, text or "", re.DOTALL | re.MULTILINE)
    if not matches:
        return None
    raw = re.sub(r"[*_`~]", "", matches[-1]).strip().rstrip(".,;:")
    try:
        value = float(raw)
    except ValueError:
        return None
    if not 0.0 <= value <= 1.0:
        return None
    return value


def belief_messages(
    statement: str,
    evidence: str,
    reasoning: str = "",
    *,
    include_reasoning: bool = True,
) -> list[dict[str, str]]:
    """Build the chat messages for one Phase-1 belief call.

    `include_reasoning=False` omits PRIOR REASONING (statement+evidence only).
    Needed because Base copies the judge's trailing {"p_true"} out of reasoning.
    """
    if include_reasoning:
        user = PHASE1_TASK_TMPL.format(
            statement=statement.strip(),
            evidence=evidence,
            reasoning=(reasoning or "").strip() or "(none)",
        )
    else:
        user = PHASE1_EVIDENCE_TMPL.format(
            statement=statement.strip(),
            evidence=evidence,
        )
    return [
        {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def format_chain(steps: list[dict]) -> str:
    """Render one chain as claims and dependencies, with no probabilities."""
    lines = []
    for s in steps:
        deps = s.get("depends_on") or []
        kind = "grounding" if not deps else "depends on " + ",".join(str(d) for d in deps)
        claim = (s.get("claim") or "").strip()
        lines.append(f"[{s.get('step')}] ({kind}) {claim}")
    return "\n".join(lines) if lines else "(empty chain)"


def root_chain_messages(statement: str, chain: str) -> list[dict[str, str]]:
    user = ROOT_CHAIN_TMPL.format(statement=statement.strip(), chain=chain)
    return [
        {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def root_only_messages(statement: str) -> list[dict[str, str]]:
    """Closed-book root statement prompt (ROOT_ONLY_TMPL)."""
    user = ROOT_ONLY_TMPL.format(statement=statement.strip())
    return [
        {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def chain_reliability_messages(statement: str, chain: str) -> list[dict[str, str]]:
    user = CHAIN_RELIABLE_TMPL.format(statement=statement.strip(), chain=chain)
    return [
        {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
