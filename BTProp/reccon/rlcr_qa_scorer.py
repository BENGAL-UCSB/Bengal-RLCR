"""Optional RLCR-QA rescoring of stage-3 candidate truthfulness.

After the 35B verifier finishes its search loop, this module can replace each
candidate's truthfulness with an 8B belief score on the wrapped QA statement,
keeping verdict / status / established_answer untouched. Parse failures keep
the original 35B truthfulness (never fall back to 0.5).

Disabled by default. Enable with env RLCR_QA_SCORER=1 and a vLLM endpoint:

    export RLCR_QA_SCORER=1
    export RLCR_QA_BASE_URL=http://127.0.0.1:18210/v1
    export RLCR_QA_MODEL=rlcr-qa

Set RLCR_QA_PROMPT_TOKENS and RLCR_QA_TOKENIZER to opt into the token-budgeted
contract with the served model's local tokenizer.

Or call rescore_finding() from offline scripts.
"""
from __future__ import annotations

import os
import time

from src.rlcr_belief import (
    BELIEF_SYSTEM_PROMPT,
    PHASE1_EVIDENCE_TMPL,
    evidence_to_train_format,
    extract_belief,
)

EVIDENCE_CAP = 6000
EMPTY = "(no evidence retrieved)"


def enabled() -> bool:
    return os.environ.get("RLCR_QA_SCORER", "").strip() in ("1", "true", "yes", "on")


def prep_evidence(text: str) -> str:
    ev = evidence_to_train_format((text or "").strip())
    if not ev:
        return EMPTY
    return ev[:EVIDENCE_CAP]


def qa_statement(question: str, candidate: str) -> str:
    return f'The answer to the question "{question.strip()}" is {candidate.strip()}.'


def messages_for(question: str, candidate: str, evidence: str) -> list[dict]:
    statement = qa_statement(question, candidate)
    user = PHASE1_EVIDENCE_TMPL.format(statement=statement, evidence=evidence)
    return [
        {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def pack_evidence(tokenizer, question, candidate, raw, limit):
    """Return the evidence for the requested full-prompt token budget."""
    if limit is None:
        return prep_evidence(raw)

    def length(evidence):
        return len(tokenizer.apply_chat_template(
            messages_for(question, candidate, evidence), tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        ))

    evidence = evidence_to_train_format(raw.strip()) or EMPTY
    if length(evidence) <= limit:
        return evidence

    # Keep ranked evidence blocks in order and preserve the complete task wrapper.
    blocks = evidence.split("\n\n")
    kept = []
    for block in blocks:
        if length("\n\n".join([*kept, block])) > limit:
            break
        kept.append(block)
    if kept:
        return "\n\n".join(kept)

    # A single oversized leading block still gets a usable prefix.
    tokens = tokenizer.encode(blocks[0], add_special_tokens=False)
    low, high = 0, min(len(tokens), limit)
    best = EMPTY
    if length(best) > limit:
        raise ValueError("Task wrapper exceeds the prompt budget")
    while low <= high:
        size = (low + high) // 2
        prefix = tokenizer.decode(tokens[:size]) if size else EMPTY
        if length(prefix) <= limit:
            best = prefix
            low = size + 1
        else:
            high = size - 1
    return best


def qa_prompt(tokenizer, question, candidate, raw, limit):
    evidence = pack_evidence(tokenizer, question, candidate, raw, limit)
    return tokenizer.apply_chat_template(
        messages_for(question, candidate, evidence), tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
    )


class BeliefClient:
    """Thin OpenAI-compatible client for one RLCR-QA vLLM endpoint."""

    def __init__(self, base_url=None, model=None, max_tokens=2048):
        from openai import OpenAI
        url = base_url or os.environ.get("RLCR_QA_BASE_URL", "http://127.0.0.1:18210/v1")
        if not url.endswith("/v1"):
            url = url.rstrip("/") + "/v1"
        self.model = model or os.environ.get("RLCR_QA_MODEL", "rlcr-qa")
        self.max_tokens = max_tokens
        self.prompt_budget = int(os.environ["RLCR_QA_PROMPT_TOKENS"]) if "RLCR_QA_PROMPT_TOKENS" in os.environ else None
        self.tokenizer = None
        if self.prompt_budget is not None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(os.environ.get("RLCR_QA_TOKENIZER", self.model))
        self.client = OpenAI(base_url=url, api_key="EMPTY")

    def prepare_evidence(self, question, candidate, raw):
        return pack_evidence(self.tokenizer, question, candidate, raw, self.prompt_budget)

    def belief(self, question: str, candidate: str, evidence: str):
        messages = messages_for(question, candidate, evidence)
        last = None
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0,
                    max_tokens=self.max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                raw = resp.choices[0].message.content or ""
                return extract_belief(raw), raw
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(min(16, 2 ** attempt))
        return None, f"call_failed: {type(last).__name__}: {last}"


_CLIENT = None


def client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = BeliefClient()
    return _CLIENT


def rescore_finding(finding: dict, scorer=None) -> dict:
    """Return a shallow-copied finding with truthfulness replaced where parsed.

    Verdicts, status, evidence, and established_answer are preserved. A
    candidate whose belief parse fails keeps its original truthfulness.
    """
    if not finding or "candidate_verdicts" not in finding:
        return finding
    q = finding.get("q") or ""
    raw = finding.get("evidence") or ""
    scorer = scorer or client()
    prepare = getattr(scorer, "prepare_evidence", None)
    out = dict(finding)
    cvs = []
    for cv in finding.get("candidate_verdicts") or []:
        rec = dict(cv)
        cand = str(cv.get("candidate", "")).strip()
        if cand and q:
            evidence = prepare(q, cand, raw) if prepare else prep_evidence(raw)
            value, _raw = scorer.belief(q, cand, evidence)
            if value is not None and 0 <= value <= 1:
                rec["truthfulness"] = value
                rec["truthfulness_src"] = "rlcr_qa"
            else:
                rec["truthfulness_src"] = "verifier_fallback"
        cvs.append(rec)
    out["candidate_verdicts"] = cvs
    return out


def rescore_findings(findings: list, scorer=None) -> list:
    if not enabled() and scorer is None:
        return findings
    scorer = scorer or client()
    return [rescore_finding(f, scorer=scorer) for f in findings or []]
