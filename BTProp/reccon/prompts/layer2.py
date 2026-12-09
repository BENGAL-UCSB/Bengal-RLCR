"""Stage 4 prompts: rewrite an unsettled candidate answer as a statement H,
and the Layer-2 prompts that expand H: the paraphrase prompt the RL generator
(RyanFoxW/btprop-rl-w26-qwen3-8b) was trained with, the relation of each
paraphrase to H, and a paraphrase's truthfulness against retrieved evidence."""


REWRITE = """A fact-checking pipeline needs to convert a verification question and one CANDIDATE answer into a single self-contained POSITIVE declarative statement whose truth can be checked against a reference corpus.

Context — the root statement under review (do NOT judge it, it is context only):
R: {R}

QUESTION: {q}
CANDIDATE ANSWER: {cand}

Write ONE declarative sentence that asserts exactly the candidate, in the candidate's own direction:
- "statement": a direct assertion of the candidate, at the question's granularity.
  * If the candidate asserts the fact HOLDS, write the affirmative statement.
  * If the candidate asserts the fact does NOT hold — including phrasings like "no", "did not", "no indication/evidence/record of it" — write a DIRECT negative statement about the fact itself (subject + "did not" / "was not" / "is not"). Never write a sentence about evidence or records ("there is no evidence that ..." becomes "<subject> did not ...").
  * If the candidate names a DIFFERENT concrete value, person, or event than the question presumes, assert the candidate's own content (e.g. "the award went to X"), not a negation of the question's version.
  * MINIMAL rewrite: reuse the question's own wording wherever possible; do not paraphrase, do not embellish, do not add facts;
  * self-contained: keep the entities, dates, and quantities the question names.

Output ONLY a JSON object: {{"statement": "..."}}"""

REWRITE_CORRECTION = ("A previous reply to this request could not be parsed as a single JSON object with a "
                      "\"statement\" key. Reply with ONLY the JSON object in exactly the format "
                      "requested above: no markdown fences, no explanation, and escape any double quote "
                      "inside a string as \\\".")

# <<NWORD>>: how many paraphrases, <<STATEMENT>>: H
PARAPHRASE = """You are given a single sub-claim H. Identify the SINGLE most
truth-bearing key slot in H (the one value whose change most affects whether H is true — a
number, date, place, person, or quantity), then GENERATE <<NWORD>> of H that keep that slot's
value EXACTLY unchanged. Do NOT search; rely on your own knowledge.

GOAL: denoising. Each paraphrase is scored against the same evidence and pooled with H's own
truthfulness score, so a paraphrase is only useful if it is JUST AS EASY TO VERIFY as H. It is a
RE-READING, not a re-styling.

⛔ Do NOT change the key slot's value, or any other value in H. Every number, date, place, person
   and named entity must appear with the SAME value. If a paraphrase's truth could differ from
   H's, it is a FAILURE.
⛔ Do NOT bury, hedge or generalise the key slot — "in 2007" must not become "in the 2000s" and
   must not disappear.
⛔ Do NOT make the sentence harder to check than H: keep it as SHORT and as DIRECT as H, keep the
   same grammatical subject where possible, and do NOT pile on subordinate clauses or nominalise
   the main verb. A fluent but convoluted rewrite is worse than a plain one.
⛔ Do NOT add information H does not state, and do NOT drop information H does state.
✅ DO reword genuinely — a different lexical choice or a different but equally plain construction.

**Example:**
H: The iPhone was first released by Apple in 2007.
{"slot":"year","original_value":"2007","variants":[
  {"value":"2007","statement":"Apple released the first iPhone in 2007."}]}

⚠ The example above is ILLUSTRATIVE ONLY — never reuse its entities or values; answer solely
about the actual H below.

OUTPUT strict JSON only. "slot" and "original_value" must be the REAL slot and REAL value from H:
{"slot":"<chosen slot>","original_value":"<H's value>","variants":[{"value":"<same value>","statement":"<full statement>"}]}

H: <<STATEMENT>>
Output JSON only:"""

# <<STATEMENT>>: H, <<VARIANTS_BLOCK>>: the numbered paraphrases
RELATION = """You label the logical RELATION between an ORIGINAL sub-claim and each
of several VARIANT sub-claims. Each variant differs from the original in one piece of information.

⚠⚠ INDEPENDENCE — READ FIRST. Your judgment must be COMPLETELY INDEPENDENT of:
  • TRUTH / EVIDENCE — you are NOT deciding which claim is factually correct. You have no evidence
    and need none. Judge ONLY how the two claims' values relate.
  • PLAUSIBILITY / ESTIMATED TRUTHFULNESS — do NOT reason about which value "seems more likely". A value you
    believe is false still has a well-defined relation to the original.
  • HOW THE VARIANT WAS PRODUCED — ignore any notion of how it was generated; look ONLY at the
    two statements in front of you.

STEP 1 — COEXISTENCE TEST (do this FIRST for every variant, before choosing a label):
  Ask: "Could ONE real subject make BOTH the original AND the variant true — both being true of that
  subject (not necessarily at the same instant)?"
  MANY attributes are REPEATABLE / MULTI-VALUED, so DIFFERENT values COEXIST (answer = YES):
    • achievements won more than once: World Cup / championship / award / title in different years
      (won in 2002 AND 1994 AND 2022 — all true of the same team)
    • events attended, places visited or lived, roles held, works created, products shipped, jobs held
    • overlapping TIME PERIODS a span can cover: lived in the 20th century AND the 21st; active in
      the 1990s AND the 2000s; reigned in one decade AND the next
  Only a truly SINGLE-VALUED attribute answers NO (the values are mutually exclusive):
    • birth year, death year, THE unique birthplace, the current capital, one biological father,
      the single tallest mountain, the one winner of ONE specific event instance.
  ⚠ A different-looking or far-apart value is NOT enough for contradict — repeatable/period
  attributes still COEXIST. Decide by the CHANGED piece only; keep the rest of the sentence fixed.

STEP 2 — pick exactly ONE relation:
  • "contradict" — coexistence = NO (single-valued attribute; at most one of the two can be true).
                   (born 1879 vs 1880; capital Paris vs Lyon; the director is Nolan vs Spielberg.)
  • "synonym"    — SAME value, only reworded / another surface form of the identical fact
                   (Jan 1st = 1st of January; Bombay = Mumbai; "1,000" = "one thousand").
  • "support"    — coexistence = YES AND the original ENTAILS the variant — a strict generalization
                   / superset, so whenever the original holds the variant necessarily holds too
                   (California -> America; "born 1990" -> "born in the 1990s"). Variant is BROADER.
  • "unrelated"  — coexistence = YES but NOT entailed: a repeatable / multi-valued different value
                   (World Cup in 2002 vs 1994; lived 20th vs 21st century; visited Paris vs Tokyo),
                   OR a change to a different fact entirely. Its truth does not pin down the original.

⚠ The bracketed examples above are ILLUSTRATIVE ONLY — never reuse their values; judge solely the
actual ORIGINAL and VARIANTS below.

OUTPUT strict JSON only (one entry per variant, in order); include the STEP-1 coexist answer:
{"relations":[{"variant":"<variant statement>","coexist":"yes|no","relation":"synonym|support|contradict|unrelated","why":"<short reason>"}]}

ORIGINAL: <<STATEMENT>>
VARIANTS:
<<VARIANTS_BLOCK>>
Output JSON only:"""

# <<EVIDENCE_BLOCK>>: retrieved passages; the statement follows the prompt
SCORE = """You are a careful fact-checker. Estimate the truthfulness score of the STATEMENT,
the probability that it is factually true, and report it as JSON {"p_true": 0.XX}. Do NOT search; use the EVIDENCE below (if any)
plus your own knowledge.

⚠ ABSENCE OF EVIDENCE IS NOT EVIDENCE OF FALSEHOOD. If the EVIDENCE is empty, off-topic, or does not
mention the statement, that is a SEARCH MISS — NOT a refutation. Do NOT output a low probability for
that reason; fall back to your OWN knowledge:
  confidently true -> 0.8-0.95 · leans true -> 0.6-0.75 · genuinely unsure -> ~0.5 ·
  leans false -> 0.25-0.4 · confidently false -> 0.05-0.2.
Assign a low probability ONLY when the statement is actually false (per evidence or your knowledge),
NEVER merely because evidence is missing.

For a counterfactual / conditional claim, accept its antecedent as GIVEN and judge whether the
consequent follows from the real-world mechanism — do not lower p_true just because the antecedent
did not actually happen.

EVIDENCE:
<<EVIDENCE_BLOCK>>

STATEMENT:"""
