"""Shared Stage 5 prompt packing for CRED training and inference."""

import re

from src.rlcr_belief import BELIEF_SYSTEM_PROMPT


def pack_cred_problem(tokenizer, problem, limit):
    """Keep the statement and all three verdict headers before spending on detail."""
    def encode(body):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": BELIEF_SYSTEM_PROMPT},
                {"role": "user", "content": f"\n\n{body}\n\n"},
            ],
            tokenize=True,
            add_generation_prompt=True,
        )

    full = encode(problem)
    if limit is None or len(full) <= limit:
        return problem, full, len(full)

    prefix, sep, evidence = problem.partition("\n\nEVIDENCE:\n")
    evidence, end, instruction = evidence.rpartition("\n\nReport your probability")
    intro, questions_header, questions = evidence.partition(
        "\n\nVERIFICATION QUESTIONS (targeted retrieval on the disputed facts)\n"
    )
    if not (sep and end and questions_header):
        raise ValueError("Unexpected Stage 5 problem format")

    sections = re.split(r"(?=^CHAIN [A-Z]+ - its (?:verdict|answer):)", intro, flags=re.MULTILINE)
    if len(sections) != 4:
        raise ValueError("Expected three Stage 5 verdict blocks")
    chain_headers, rationales = zip(*(section.split("\n", 1) for section in sections[1:]))
    parts = [tokenizer.encode(part, add_special_tokens=False) for part in (*rationales, questions)]
    low, high = 0, limit
    best = None
    while low <= high:
        size = (low + high) // 2
        # Half the detail budget is for verification; divide the rest among chains.
        bodies = [tokenizer.decode(tokens[:size // 6]) for tokens in parts[:3]]
        findings = tokenizer.decode(parts[3][:size // 2])
        blocks = "\n\n".join(f"{header}\n{body}" for header, body in zip(chain_headers, bodies))
        body = prefix + sep + sections[0] + blocks + questions_header + findings + end + instruction
        ids = encode(body)
        if len(ids) <= limit:
            best = (body, ids)
            low = size + 1
        else:
            high = size - 1
    if best is None:
        raise ValueError(f"Stage 5 required fields exceed the {limit}-token budget")
    body, ids = best
    return body, ids, len(full)


