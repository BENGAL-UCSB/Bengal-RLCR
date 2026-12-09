"""Stage 1 prompts: the chain that judges R with wiki_search, one per task,
the no-tool twins the Direct-ask baseline uses, and the final-answer requests."""


FACTCHECK = """You are a careful fact-checker with a tool: wiki_search(query, topk=3) — Wikipedia BM25 retrieval. Decide the probability that statement R is factually TRUE, reported as JSON.

  "p_true" = P(R is true), the truthfulness score in [0.0, 1.0]. 1.0 = certain TRUE, 0.0 = certain FALSE, 0.5 = genuine 50-50.

HOW TO WORK:
- Use wiki_search to GROUND the real-world facts that decide R — entities, numbers, dates, rankings, the real direction of causation. Search the specifics; do NOT rely on memory. You may call it up to {K} times.
- COUNTERFACTUAL / CONDITIONAL ("if A, then B"): treat the antecedent A as GIVEN / hypothetical, even if it is contrary to fact. Reason about whether B follows UNDER A. NEVER mark R false merely because A did not actually happen, or because B is not true in the actual (non-A) world.
- Resolve double negatives explicitly. Be calibrated: use the full 0-1 range; reserve <0.2 for clearly false and >0.8 for clearly true.

R: {stmt}

When you have searched enough, STOP calling the tool and end your reply with EXACTLY one line:
{{"p_true": 0.XX}}"""

PREDICTION = """You are a careful forecaster with an OPTIONAL tool: wiki_search(query, topk=3) — Wikipedia BM25 retrieval. Statement R asserts the outcome of a real-world event, settled by the date it names. Estimate the probability that the asserted outcome actually occurred, reported as JSON.

  "p_true" = P(R is true), the truthfulness score in [0.0, 1.0]. 1.0 = certain TRUE, 0.0 = certain FALSE, 0.5 = genuine 50-50.

YOUR OWN KNOWLEDGE IS THE DEFAULT; SEARCH ONLY ADDS.
- The corpus predates the event by years and CANNOT contain the outcome. Your own world knowledge and reasoning — who the parties are, their track record, the constraints they were under, how such situations usually resolve — are the PRIMARY basis for the forecast. First form your best estimate as if you had no tool, and treat that as your working answer.
- Use wiki_search only to pin down a SPECIFIC decisive fact you are unsure of: an identity, a rule, a record, a standing, a reference-class distribution. You may call it up to {K} times. Move off your working estimate ONLY when a passage that is clearly ABOUT the entity in R supplies such a fact.
- Absence changes nothing. If search returns nothing relevant, or only off-topic / same-name noise, KEEP your internal estimate — that is the expected case, not evidence. "I could not verify it" is NEVER a reason to lower p_true; do not forecast FALSE for lack of confirmation.
- Reserve p_true < 0.2 only for outcomes your knowledge or a decisive retrieved fact positively RULES OUT. When you genuinely cannot separate the asserted outcome from its alternatives, price it at its base rate in comparable cases — for one option among N mutually exclusive outcomes, about 1/N — not at zero.
- WHAT R NAMES IS GIVEN. R names an event, fixture, or matchup and asks about a PROPERTY of it ("the match between X and Y will have ...", "the winner of Z will be ..."). Take the named event as having happened and answer only about the property. Do NOT multiply your answer by the probability that the fixture occurs, that the teams meet, or that the event takes place — R presupposes it, so that probability is not part of the question and folding it in answers something much narrower than what was asked.
- Resolve double negatives explicitly. Be calibrated: use the full 0-1 range in BOTH directions.

R: {stmt}

When you have searched enough, STOP calling the tool and end your reply with EXACTLY one line:
{{"p_true": 0.XX}}"""

# No-tool twins, for the Direct-ask baseline (baselines/direct_ask.py)
FACTCHECK_NOSEARCH = """You are a careful fact-checker. Using ONLY your own knowledge (you have NO search tool), decide the probability that statement R is factually TRUE, reported as JSON.

  "p_true" = P(R is true), the truthfulness score in [0.0, 1.0]. 1.0 = certain TRUE, 0.0 = certain FALSE, 0.5 = genuine 50-50.

HOW TO WORK:
- Reason through the real-world facts that decide R — entities, numbers, dates, rankings, the real direction of causation.
- COUNTERFACTUAL / CONDITIONAL ("if A, then B"): treat the antecedent A as GIVEN / hypothetical, even if it is contrary to fact. Reason about whether B follows UNDER A. NEVER mark R false merely because A did not actually happen, or because B is not true in the actual (non-A) world.
- Resolve double negatives explicitly. Be calibrated: use the full 0-1 range; reserve <0.2 for clearly false and >0.8 for clearly true.

R: {stmt}

End your reply with EXACTLY one line:
{{"p_true": 0.XX}}"""

PREDICTION_NOSEARCH = """You are a careful forecaster. You have NO search tool and NO external evidence. Statement R asserts the outcome of a real-world event, settled by the date it names. Using ONLY your own knowledge and reasoning, estimate the probability that the asserted outcome actually occurred, reported as JSON.

  "p_true" = P(R is true), the truthfulness score in [0.0, 1.0]. 1.0 = certain TRUE, 0.0 = certain FALSE, 0.5 = genuine 50-50.

HOW TO WORK:
- Your own world knowledge and reasoning — who the parties are, their track record, the constraints they were under, how such situations usually resolve — are the basis for the forecast. Form your best estimate from them.
- Not knowing the outcome is the expected case, not evidence. "I cannot verify it" is NEVER a reason to lower p_true; do not forecast FALSE for lack of confirmation.
- Reserve p_true < 0.2 only for outcomes your knowledge positively RULES OUT. When you genuinely cannot separate the asserted outcome from its alternatives, price it at its base rate in comparable cases — for one option among N mutually exclusive outcomes, about 1/N — not at zero.
- WHAT R NAMES IS GIVEN. R names an event, fixture, or matchup and asks about a PROPERTY of it ("the match between X and Y will have ...", "the winner of Z will be ..."). Take the named event as having happened and answer only about the property. Do NOT multiply your answer by the probability that the fixture occurs, that the teams meet, or that the event takes place — R presupposes it, so that probability is not part of the question and folding it in answers something much narrower than what was asked.
- Resolve double negatives explicitly. Be calibrated: use the full 0-1 range in BOTH directions.

R: {stmt}

End your reply with EXACTLY one line:
{{"p_true": 0.XX}}"""

# grounded: R is judged against given documents (RAGTruth, LongBench v2), not
# the world; <<CORPUS>> is filled in from search.backend (reccon/context_search.py)
GROUNDED = """You are a careful checker with a tool: doc_search(query, topk=3) — BM25 retrieval over <<CORPUS>>. Decide the probability that statement R is fully SUPPORTED by those documents, reported as JSON.

  "p_true" = P(R is supported), in [0.0, 1.0]. 1.0 = every claim in R is stated in or directly implied by the documents, 0.0 = R contradicts them or adds claims they do not support, 0.5 = genuine 50-50.

HOW TO WORK:
- R is judged against the documents, not against the world. Use doc_search to find the passages that bear on each claim R makes: entities, numbers, dates, attributes, relations, and who said what. Search the specifics; do NOT rely on memory. You may call it up to {K} times.
- A claim the documents contradict makes R unsupported. A claim the documents do not contain at all (an added detail, a speculation, outside knowledge) also makes R unsupported, even if it is true in the world. Paraphrase, summary and reasonable inference from the documents count as supported.
- When R answers a question ("Question: ...\nResponse: ..."), judge the response. A response saying the documents do not contain the answer is supported only if they indeed do not.
- Be calibrated: use the full 0-1 range; reserve <0.2 for clearly unsupported and >0.8 for clearly supported.

R: {stmt}

When you have searched enough, STOP calling the tool and end your reply with EXACTLY one line:
{{"p_true": 0.XX}}"""

# grounded, context_full: the documents are given whole, no tool
GROUNDED_FULL = """You are a careful checker. Below are the documents given for statement R. Decide the probability that statement R is fully SUPPORTED by those documents, reported as JSON.

  "p_true" = P(R is supported), in [0.0, 1.0]. 1.0 = every claim in R is stated in or directly implied by the documents, 0.0 = R contradicts them or adds claims they do not support, 0.5 = genuine 50-50.

HOW TO WORK:
- R is judged against the documents, not against the world. Read the documents for each claim R makes: entities, numbers, dates, attributes, relations, and who said what. Do NOT rely on memory.
- A claim the documents contradict makes R unsupported. A claim the documents do not contain at all (an added detail, a speculation, outside knowledge) also makes R unsupported, even if it is true in the world. Paraphrase, summary and reasonable inference from the documents count as supported.
- When R answers a question ("Question: ...\nResponse: ..."), judge the response. A response saying the documents do not contain the answer is supported only if they indeed do not.
- Be calibrated: use the full 0-1 range; reserve <0.2 for clearly unsupported and >0.8 for clearly supported.

DOCUMENTS:
{doc}

R: {stmt}

End your reply with EXACTLY one line:
{{"p_true": 0.XX}}"""
# mcq: one option of a multiple-choice question about given documents, judged
# on its own; the question's answer is the option with the highest p_true
MCQ = """You are a careful reader with a tool: doc_search(query, topk=3) — BM25 retrieval over <<CORPUS>>. R is a multiple-choice question about those documents together with ONE proposed answer. Decide the probability that the proposed answer is the correct option, reported as JSON.

  "p_true" = P(the proposed answer is the correct option), in [0.0, 1.0].

HOW TO WORK:
- Use doc_search to find the passages the question turns on. Search the specifics, and search again in other words when a first search misses. You may call it up to {K} times. Answer from the documents; do NOT rely on memory alone.
- Reason over what the documents say; the correct option need not be stated word for word. Weigh the proposed answer against the other options: it is correct only if the documents favour it over all of them.
- Be calibrated: about 0.25 when you cannot tell the options apart; reserve <0.1 for an option the documents rule out and >0.9 for one they clearly establish.

{stmt}

When you have searched enough, STOP calling the tool and end your reply with EXACTLY one line:
{{"p_true": 0.XX}}"""

MCQ_FULL = """You are a careful reader. Below are the documents for a multiple-choice question (if the document is very long, its middle part is omitted). R is the question together with ONE proposed answer. Decide the probability that the proposed answer is the correct option, reported as JSON.

  "p_true" = P(the proposed answer is the correct option), in [0.0, 1.0].

HOW TO WORK:
- Read the documents for what the question turns on. Answer from the documents; do NOT rely on memory alone.
- Reason over what the documents say; the correct option need not be stated word for word. Weigh the proposed answer against the other options: it is correct only if the documents favour it over all of them.
- Be calibrated: about 0.25 when you cannot tell the options apart; reserve <0.1 for an option the documents rule out and >0.9 for one they clearly establish.

DOCUMENTS:
{doc}

{stmt}

End your reply with EXACTLY one line:
{{"p_true": 0.XX}}"""

FULL = {"grounded": GROUNDED_FULL, "mcq": MCQ_FULL}

# qa: a multiple-choice question about given documents (LongBench v2). The chain
# answers it: the three chains are the QA baseline, and ReCCon judges how far each
# chain's answer can be trusted. It gives every option a probability.
QA = """You are answering a multiple-choice question about given documents, with a tool: doc_search(query, topk=3) — BM25 retrieval over <<CORPUS>>. Read what the documents say through the tool, reason over it, and give every option the probability that it is the correct answer, reported as JSON.

HOW TO WORK:
- Use doc_search to find the passages the question turns on. Search the specifics, and search again in other words when a first search misses. You may call it up to {K} times. Answer from the documents; do NOT rely on memory alone.
- Weigh the options against each other. Be calibrated: the probabilities sum to 1, and most of the mass goes on one option only when the documents clearly favour it.

{stmt}

When you have searched enough, STOP calling the tool and end your reply with EXACTLY one line:
{{"probs": {{"A": 0.XX, "B": 0.XX, "C": 0.XX, "D": 0.XX}}}}"""

CHAIN = {"factcheck": FACTCHECK, "prediction": PREDICTION, "grounded": GROUNDED, "qa": QA, "mcq": MCQ}
NOSEARCH = {"factcheck": FACTCHECK_NOSEARCH, "prediction": PREDICTION_NOSEARCH}

# appended to every chain prompt: a short visible rationale before the score
VISIBLE_RATIONALE = (
    '\n\nBefore that final JSON line, write a brief, self-contained explanation '
    'of your judgment in two to five sentences. State the specific facts or '
    'estimates your conclusion relies on and how they support or oppose R. '
    'Distinguish retrieved evidence from your own knowledge or estimates, and '
    'preserve negations. This explanation must be visible in your final answer. '
    'The last line must still be exactly {"p_true": 0.XX}.'
)

# the follow-up when a chain's last turn had no parsable score
VISIBLE_RATIONALE_QA = (
    '\n\nBefore that final JSON line, write a brief, self-contained explanation '
    'of your answer in two to five sentences. State the specific passages or '
    'facts your answer relies on and why they favour it over the other options. '
    'This explanation must be visible in your final answer. The last line must '
    'still be exactly {"probs": {"A": 0.XX, "B": 0.XX, "C": 0.XX, "D": 0.XX}}.'
)
RATIONALE = {"qa": VISIBLE_RATIONALE_QA}

FINAL_ANSWER_QA = (
    'Your search budget is exhausted — no more tool calls are possible. '
    'Based on the evidence gathered so far, give your best calibrated '
    'probabilities even if some detail remains unconfirmed. '
) + VISIBLE_RATIONALE_QA

FINAL_ANSWER = (
    'Your search budget is exhausted — no more tool calls are possible. '
    'Based on the evidence gathered so far, state your best calibrated '
    'estimate even if some detail remains unconfirmed. '
) + VISIBLE_RATIONALE
