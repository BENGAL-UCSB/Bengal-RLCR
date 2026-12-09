"""Stage 2 prompts: the sub-claims a chain's conclusion rests on."""


FACTCHECK = """A fact-checker analyzed statement R and produced the reasoning below (its private reasoning, then its final answer). Your job: list the ATOMIC FACTUAL CLAIMS that this reasoning actually RELIES ON to reach its conclusion about R.

R: {R}

=== PRIVATE REASONING ===
{think}

=== FINAL ANSWER ===
{answer}

Rules:
- A claim is one self-contained, checkable factual assertion (one entity/number/date/relation per claim). Rewrite it so it is understandable without the surrounding text.
- Only include claims the conclusion DEPENDS on — skip restatements of R itself, meta-commentary about the checking process, and hedged musings the reasoning ends up discarding.
- Tag each claim's provenance: "search" if the reasoning grounded it in passages it retrieved; "memory" if it was asserted from the checker's own knowledge.
- Keep the claim's own polarity: state what the reasoning ASSERTS, even if that assertion is what makes it doubt R.
- Label each claim's "relation" to R ITSELF, not to this chain's conclusion: "synonym" if R is true exactly when the claim is true, "support" if R requires it (if the claim were false, R would be false), "contradict" if R and the claim cannot both be true, "unrelated" if R's truth does not turn on it. A chain that concluded R is false still relies on claims whose relation to R is fixed by what they say, so the label must not depend on which way this chain concluded, nor on whether the claim is true.

Output ONLY a JSON object in this exact format (no markdown, no explanation):
{{"claims": [{{"text": "...", "src": "memory", "relation": "support"}}, {{"text": "...", "src": "search", "relation": "contradict"}}]}}"""

# a forecast's evidence includes the base rates it assumed, tagged src "judgment".
# Both prompts also ask for each claim's provenance and relation to R. No stage
# reads these labels, but they are part of the prompts that extracted the claims
# of the reported runs, and dropping them changed which claims come out.
PREDICTION = """A forecaster analyzed statement R — a prediction about an event settled by the date R names — and produced the reasoning below (its private reasoning, then its final answer). Your job: list the EVIDENCE this reasoning actually RELIES ON to reach its conclusion about R.

R: {R}

=== PRIVATE REASONING ===
{think}

=== FINAL ANSWER ===
{answer}

WHAT COUNTS AS EVIDENCE. A prediction is built from an evidence chain, and BOTH of these are first-class evidence of equal standing:
- what the forecaster knows or retrieved about the world — entities, records, rules, standings, prior results;
- the judgments it made under acknowledged uncertainty — a base rate, a reference class, a trend, "such situations usually resolve this way".
The second kind is NOT hedging to be discarded. For an event no corpus can contain it is often the load-bearing basis, and dropping it would misrepresent the chain as having no basis at all.

Rules:
- One self-contained, checkable entry each (one entity/number/date/relation, or one stated base rate / reference class). Rewrite it so it is understandable without the surrounding text.
- Only include what the conclusion DEPENDS on — skip restatements of R itself and meta-commentary about the checking process.
- Tag each entry's provenance: "search" if grounded in a retrieved passage, "memory" if asserted from the forecaster's own knowledge, "judgment" if it is an estimate, base rate, or reference-class assessment rather than a fact.
- Keep the entry's own polarity: state what the reasoning ASSERTS, even if that assertion is what makes it doubt R.
- Do NOT record "the event has not happened yet", "no record exists", or "this could not be verified" as evidence. Those describe the corpus, not the world, and they are not a basis for any conclusion about R.
- Label each entry's "relation" to R ITSELF, not to this chain's conclusion: "synonym" if R is true exactly when the entry is true, "support" if R requires it (if the entry were false, R would be false), "contradict" if R and the entry cannot both be true, "unrelated" if R's truth does not turn on it. A chain that concluded R is false still relies on entries whose relation to R is fixed by what they say, so the label must not depend on which way this chain concluded, nor on whether the entry is true.

Output ONLY a JSON object in this exact format (no markdown, no explanation):
{{"claims": [{{"text": "...", "src": "memory", "relation": "support"}}, {{"text": "...", "src": "judgment", "relation": "contradict"}}]}}"""

EXTRACT = {"factcheck": FACTCHECK, "prediction": PREDICTION, "grounded": FACTCHECK, "qa": FACTCHECK, "mcq": FACTCHECK}

FORMAT_CORRECTION = ("A previous reply to this request could not be parsed as a single JSON object. Reply with "
                     "ONLY the JSON object in exactly the format requested above: no markdown fences, no "
                     "explanation, and escape any double quote inside a string as \\\".")
