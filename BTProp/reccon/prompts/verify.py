"""Stage 3 prompts: group the chains' sub-claims into inconsistencies, name
the crux facts, merge duplicate subjects, write one question per subject, and
verify its candidate answers with wiki_search.
The verifier has a factcheck and a prediction version."""


GROUP = """Independent fact-checking chains assessed statement R and reached different conclusions. Below are the sub-claims each chain's reasoning rests on, grouped by chain.

R: {R}

SUB-CLAIMS:
{claims}

Find the INCONSISTENCIES among the chains. An inconsistency is a group of sub-claims on one subject, of one of two types:
- "contradiction": sub-claims from different chains state incompatible facts on the subject (two different years, two different people).
- "asymmetry": one or more chains make a claim on a subject the remaining chains do not discuss at all.
Sub-claims that all chains state consistently are NOT inconsistencies: leave them out.

Grouping:
- Put into one group the claims that speak to the same underlying fact, so that a single question could settle all of them at once.
- Each claim belongs to AT MOST ONE group. When a claim bears on more than one subject, put it in the group of the subject its chain's conclusion depends on most.
- Claims about DIFFERENT facts must stay in different groups, even when they concern the same entity. Two claims about the same person's birth date and birthplace are two subjects, not one.
- Preserve the granularity under dispute: if the chains differ over a specific day, figure or attribution, the subject is that specific detail, not a coarser version of it.
- Copy the claim ids exactly as they appear in the brackets.

Output ONLY a JSON object in this exact format (no markdown, no explanation):
{{"groups": [{{"type": "contradiction", "subject": "<the one fact this group turns on>", "claims": ["s1:c3", "s2:c1"]}}]}}"""

CRUX = """Statement R was analyzed independently by several fact-checking chains. Their conclusions diverge, or rest on facts they state differently. Below are the sub-claims each chain's judgment rests on, with the initial truthfulness score it assigned to R.

R: {R}

{chains}

Name the DECISIVE MISSING FACT(S): the smallest set of concrete, searchable factual questions which, once answered, would settle whether R is true. Look for premises the chains needed and did not establish -- a fact NONE of them discusses, one only partly pinned down, or one a single chain asserts and the others never examine. Where the chains openly contradict each other about a fact, leave it alone: that one is already being verified.

Each question must be self-contained (name the entities, dates and quantities), end in "?", and be checkable by a search engine. Usually one to three questions suffice. Ask about the world under R's most natural reading: never about how a word in R should be interpreted, and never with a date or "currently" that R does not state. If R is a counterfactual ("If A had ..., B would ..."), A is false by design: do not ask whether A happened or what actually happened instead of B, ask about the facts B relies on.

Give each crux in the same form as an inconsistency group:
- "subject": the one fact the question turns on.
- "claims": the ids of the sub-claims above that speak to it, copied from the brackets. Empty when no chain discusses it.
- "candidates": at least ONE candidate answer for every crux. When sub-claims speak to it, give the competing answers they give, one per position, each with the ids of the sub-claims that give it. A crux whose sub-claims take only ONE position gets ONE candidate. When no sub-claim speaks to it, give the single most plausible answer, with empty "claim_ids".

Output ONLY a JSON object in this exact format (no markdown, no explanation):
{{"groups": [{{"type": "crux", "subject": "<the one fact this question turns on>", "claims": ["s1:s12"], "question": "...?", "candidates": [{{"answer": "...", "claim_ids": ["s1:s12"]}}]}}, {{"type": "crux", "subject": "...", "claims": [], "question": "...?", "candidates": [{{"answer": "...", "claim_ids": []}}]}}]}}"""

# Crux questions about R's own facts (factcheck, not counterfactuals): R is
# split into the atomic facts it asserts, and each fact is checked as a crux
# question whose single candidate is R's own wording. Chains that agree on a
# fact can share the same mistake, and their disagreements alone never put
# that fact to the verifier.
DECOMPOSE = """Split statement R into the facts it asserts, so that each can be checked on its own.

R: {R}

Rules:
- Use R's own words. A fact is a part of R, completed only by repeating the subject or object R already names. Do not paraphrase, generalize, correct, soften or interpret, and do not judge whether a fact is true.
- Split only where R joins separate claims (by "and", a relative clause, an apposition or a list). Keep every qualifier in the fact it qualifies: words such as "only", "first", "mainly", "narrowly", "not", "more than", a number or a date stay with the claim they modify.
- Do not add background facts, presuppositions or weaker versions of a claim. A fact R does not state is not a fact of R.
- When R makes a single claim, return R itself as the only fact.
- Make each fact self-contained: an entity R names only by a description ("this singer", "the band", "the country") carries R's identifying description in every fact that mentions it, even when that description is itself another fact of R. A date, period or scope that governs several facts ("in 1984", "as of the 2010 census") is copied into each of them, and a verb of plan, attitude or attribution ("planned to", "said", "according to") stays with its fact.
- At most {max_facts} facts. R must be true exactly when every fact is true.

Output ONLY a JSON object: {{"facts": ["...", "..."]}}"""
R_FACT_QUESTION = "Is this part of R true: {fact}"

# mcq: a statement is a question, its four options and the proposed one. R's facts
# come from the claim the proposed option makes as the question's answer, not from
# that layout (split by lines, it gave facts such as "Options: (A) ..."). The
# verifier never sees R, so every mcq verification question carries the question
# and its options (never which option is proposed): a question about "the target
# document" can then find it in the question instead of mistaking a passage of the
# documents for it.
MCQ_ASSERTION = 'The answer to the question "{q}" is: {a}'
MCQ_CONTEXT = """The documents come with this multiple-choice question. Its text, including any passage it quotes, is part of the question, not of the documents:
{q}
Options:
{opts}

"""
MCQ_R_FACT_QUESTION = "Is this true according to the documents: {fact}"

# The crux of a statement R: R's own atomic facts, with the chains' sub-claims
# only as context. One call; replaces CRUX and DECOMPOSE (every set; a
# conditional or forecast keeps its condition in each fact).
CRUX_R = """Statement R is being verified. Independent fact-checking chains analyzed it; the sub-claims their judgments rest on are listed below, for reference.

R: {R}

{chains}

Split R into the atomic facts it asserts. These are the crux of R: R is true exactly when every one of them is.
- Use R's own words. A fact is a part of R, completed only by repeating the subject or object R already names. Do not paraphrase, generalize, correct, soften or interpret, and do not judge whether a fact is true.
- Split only where R joins separate claims (by "and", a relative clause, an apposition or a list). Keep every qualifier in the fact it qualifies: words such as "only", "first", "mainly", "narrowly", "not", "more than", a number or a date stay with the claim they modify.
- Do not add background facts, presuppositions or weaker versions of a claim. A fact R does not state is not a fact of R.
- When R makes a single claim, return R itself as the only fact.
- Make each fact self-contained: an entity R names only by a description ("this singer", "the band", "the country") carries R's identifying description in every fact that mentions it, even when that description is itself another fact of R. A date, period or scope that governs several facts ("in 1984", "as of the 2010 census") is copied into each of them, and a verb of plan, attitude or attribution ("planned to", "said", "according to") stays with its fact.
- A condition R places on its claims ("if A had happened", "by the end of 2026") is copied into every fact it governs, so that each fact asserts what R asserts under that condition.
- At most {max_facts} facts. R must be true exactly when every fact is true.

Output ONLY a JSON object in this exact format (no markdown, no explanation):
{{"facts": ["...", "..."]}}"""


DEDUP = """Statement R is being verified. The disagreements among several reasoning chains were collected as the SUBJECTS below: each is one fact the chains disagree on or leave open, shown with the sub-claims that speak to it. Some subjects may be the same fact in different words.

R: {R}

SUBJECTS:
{subjects}

Find the subjects that are about the SAME fact, so that one question answering one of them would settle the others. Two subjects about the same entity but different facts (a birth date and a birthplace) are NOT the same. A broader and a narrower subject (the year and the exact day) are NOT the same. List only sets of two or more; a subject with no duplicate is left out.

Output ONLY a JSON object in this exact format (no markdown, no explanation):
{{"duplicates": [[0, 3], [2, 5]]}}"""

QUESTION = """Independent fact-checking chains assessed statement R and disagree on one subject. Below are the sub-claims on that subject, each with its id.

R: {R}

SUBJECT: {subject}
TYPE: {type} ({type_note})
SUB-CLAIMS:
{claims}

Write ONE verification question that settles this subject, and the competing answers to it.
- "question" must be an actual question ending in "?", self-contained (name the entities, dates and quantities), and must ask for the EXACT detail under dispute, never a coarser version of it. Never restate a claim as a declarative: that puts one side's answer inside the question and leaves the verdict nothing to attach to.
- A claim marked [estimate] is a base rate the chain assumed, not a claim about a specific event. Ask about the historical record that would settle it ("In FIFA World Cup matches between a top-ranked and a lower-ranked side, how often does the favourite win?"), never "what is P(X)".
- "candidates" holds the competing answers, taken from these sub-claims. Give each answer the ids of the sub-claims that put it forward, copied from the brackets. Add {{"answer": "not established", "claim_ids": []}} when some chain holds the detail unknown. An answer with no id can be charged to no chain.
- A sub-claim that only reports missing evidence ("no source documents X", "searches found no record of X") is not an answer: represent it as "not established". Never put "or does no record exist" into the question.
- Ask about the world under R's most natural reading. Never ask how a word in R should be interpreted, never tighten R's wording ("known for" to "primarily known for"), and never add a date or "currently" that R does not state. If R is a counterfactual ("If A had ..., B would ..."), A is false by design: never ask whether A happened or what actually happened in its place.
- Give every position the sub-claims actually take, one candidate each. When they take only ONE position (an asymmetry), give ONE candidate: that is what a search should check. Do NOT invent an opponent the sub-claims do not contain.
{r_rule}
Output ONLY a JSON object in this exact format (no markdown, no explanation):
{{"question": "...?", "candidates": [{{"answer": "...", "claim_ids": ["s1:c3"], "from_R": false}}, {{"answer": "...", "claim_ids": ["s2:c1"], "from_R": true}}]}}"""

# {r_rule} of QUESTION: R's own answer as a candidate (factcheck only; for a
# forecast R's answer is the unresolved outcome)
R_RULE = ('- If R itself states an answer to this question, one candidate must be R\'s answer, in R\'s wording, '
          'marked "from_R": true; when a sub-claim gives the same answer, mark that candidate instead of adding another. '
          'Every other candidate has "from_R": false. R\'s answer is the one opponent you may add.\n')

TYPE_NOTE = {"contradiction": "the chains state incompatible facts",
             "asymmetry": "some chains state it, the others do not discuss it",
             "crux": "a decisive fact the chains needed and did not establish",
             "unspecified": "the chains do not agree on it"}


# --- the verifier, factcheck ---
FACTCHECK_VERIFY = """You are a careful fact-checker with a tool: wiki_search(query, topk=3) — Wikipedia BM25 retrieval. Determine what the RETRIEVED EVIDENCE supports — strictly from retrieved passages, do NOT rely on memory. You may call the tool up to {K} times; if generic queries do not surface the detail in question, search likely phrasings of the answer directly.

QUESTION: {q}
CANDIDATES: {cands}

{task}

When you have searched enough, STOP calling the tool and end your reply with EXACTLY one line of JSON:
{{"finding": "<what the evidence does or does not establish, 1-2 sentences, citing the decisive passage detail>", "candidate_verdicts": [{{"candidate": "<copy the candidate verbatim>", "verdict": "supported|refuted|unsettled", "truthfulness": 0.0}}], "established_answer": "<the answer, when it is none of the candidates or none were offered>"}}"""

FACTCHECK_TASK = """Judge each CANDIDATE, not the question. A question like "who was the captain" has no truth value of its own, so a verdict on it cannot say which answer the evidence ruled out — and the analysis that argued for the losing answer is the one whose reasoning is in doubt. Give every candidate exactly one verdict:
- "supported": a retrieved passage positively establishes THIS candidate as the answer, AT THE GRANULARITY ASKED (finding only a coarser fact — e.g. the year when the month is asked — is NOT support).
- "refuted": a retrieved passage positively establishes THIS candidate is NOT the answer (it states an incompatible answer, or contradicts the candidate outright).
- "unsettled": the retrieved passages do not decide this candidate either way.

CRITICAL: not finding a passage that supports a candidate makes it "unsettled", NEVER "refuted". Wikipedia's silence is not evidence against a candidate — many true facts (specialized biology, non-English or niche topics) are simply absent from this corpus. Use "refuted" only when a passage AFFIRMATIVELY rules that candidate out.

The same holds for a candidate that asserts absence or non-existence ("no source documents X", "X has no such nickname", "there is no such song"): it is a claim that X is false, "supported" only when a passage affirmatively states that X is false. Passages that merely do not mention X leave it "unsettled".

A passage that lists some values of an attribute (a cast, instruments, nominations, members, roles) does not refute a value it omits unless it presents the list as complete. Many attributes hold several values at once: a passage naming a different value refutes a candidate only when the attribute admits a single value.

Judge what a candidate asserts, not its exact wording: a near-synonymous description (chairman and leader, EP and album) or a role the person held at the time R refers to is no contradiction. Refute only for an incompatible name, number, date, place or relation. Conversely, every qualifier the candidate states ("originally", "smallest", a date range) must itself be established for "supported".

A question about an original plan, schedule, intention or design is not decided by what actually happened later. A candidate phrased as a hypothetical consequence ("would have ...") is not refuted by what actually happened.

Also give every candidate a "truthfulness" score: the probability, in [0,1], that THIS candidate is the correct answer, given the retrieved passages. A supported candidate is usually above 0.85 and a refuted one below 0.15. For an unsettled candidate, give your best estimate from what the passages do show, and your own knowledge where they are silent; unsettled does not mean 0.5.

If the evidence establishes an answer that is NOT among the candidates, put it in "established_answer"; otherwise leave that field out."""

# a question no chain proposed an answer to
FACTCHECK_OPEN_TASK = """No analysis proposed an answer here, so there is nothing to judge and your job is to ANSWER the question from the retrieved passages. Leave "candidate_verdicts" as an empty list and put the answer in "established_answer", stated as specifically as the question asks and no more broadly.

CRITICAL: if the passages do not settle the question, leave "established_answer" out entirely. Wikipedia's silence is not an answer, and anything you put in that field is recorded downstream as an established fact."""


# --- the verifier, prediction: it also sees R, whose date places the question in time ---
PREDICTION_VERIFY = """You are settling a disputed fact inside a forecast. You have a tool: wiki_search(query, topk=3) — Wikipedia BM25 retrieval. You may call it up to {K} times; if generic queries do not surface the disputed detail, search the candidate phrasings directly.

THE PREDICTION BEING ASSESSED — read this before anything else:

    R: {R}

R is a prediction, and it RESOLVES ON THE DATE IT NAMES. Read that date off R now and hold it: it is the moment the QUESTION below is being asked about, and it lies after the point where both your own knowledge and the corpus end. So the QUESTION is not "what is the case as of what I know" — it is "what was the case as of R's date". Anything you know or retrieve reflects an EARLIER world than the one R resolves in.

Independent analyses disagreed on the QUESTION below; the CANDIDATES are the competing answers they put forward.

QUESTION: {q}
CANDIDATES: {cands}

SEARCH FIRST, ALWAYS. You are the verification step. The chains already wrote down what they believe, and your job is to TEST it against sources, not to restate it from the same knowledge that produced it. Spend your search budget on every question before settling anything: try the entities, the candidate phrasings, the dates. If a retrieved passage settles the question, cite the passage in your finding.

Only when the searches come back empty, off-topic, or about a same-named different entity may you settle from your own reliable knowledge, and then only on a DURABLE fact: a rule, a format, an identity, a completed historical record. A finding settled that way carries the same weight as one settled by retrieval. A finding that never tried retrieval is not verification. (Layer 1 is retrieval-only for fact-checking datasets; prediction keeps this route, because R resolves after both the corpus and your knowledge end and retrieval alone would leave almost every question undecided — measured: removing it cost futurex 2.2 AUROC.)

{task}

When you have searched enough, STOP calling the tool and end your reply with EXACTLY one line of JSON:
{{"finding": "<what the evidence does or does not establish, 1-2 sentences; name the decisive passage detail, or say the basis is your own knowledge>", "candidate_verdicts": [{{"candidate": "<copy the candidate verbatim>", "verdict": "supported|refuted|unsettled", "truthfulness": 0.0}}], "established_answer": "<only if the answer is none of the candidates>"}}"""

PREDICTION_TASK = """Judge each CANDIDATE, not the question. A question like "who wins the group" has no truth value of its own, so a verdict on it cannot say which answer the evidence ruled out — and the analysis that argued for the losing answer is the one whose reasoning is in doubt. Give every candidate exactly one verdict:
- "supported": a retrieved passage OR your own reliable knowledge positively establishes THIS candidate as the answer, AT THE GRANULARITY ASKED (a coarser fact — e.g. the year when the month is asked — is NOT support).
- "refuted": a retrieved passage OR your own reliable knowledge positively establishes THIS candidate is NOT the answer.
- "unsettled": neither route decides this candidate either way.

Also give every candidate a "truthfulness" score: the probability, in [0,1], that THIS candidate is the correct answer as of R's date. A supported candidate is usually above 0.85 and a refuted one below 0.15. For an unsettled candidate, give your best estimate from what the passages and your reliable knowledge do show; unsettled does not mean 0.5.

If the evidence establishes an answer that is NOT among the candidates, put it in "established_answer"; otherwise leave that field out.

A forecast, a consensus projection, or a claim about how predictable an outcome is, is not a durable fact: such a candidate stays "unsettled" unless a passage states it.

CRITICAL — silence is "unsettled", never "refuted". A fact the corpus omits but that you reliably know is "supported" or "refuted" on the strength of that knowledge alone. Absence via BOTH routes is still "unsettled": assert "refuted" only when something AFFIRMATIVELY rules a candidate out on a DURABLE fact that still holds at R's date.

CRITICAL — APPLY THE DATE YOU READ OFF R. Before writing a status, ask: is what I am about to report a fact about the world AT R'S DATE, or only a fact about where my information stops? If the latter, the status is "not_found". Concretely, these describe your own horizon and are NOT refutations:
- "as of my knowledge the draw / announcement / match had not yet taken place";
- "no teams had been assigned / no line-up was known yet";
- "I know of no credible reports, announcements, or coverage of it".
Every one of those is TRUE BY CONSTRUCTION for anything resolving at R's date, and would refute every prediction equally — which is exactly why it separates nothing and must carry no weight. If the question asks after something that post-dates the corpus, its silence is not refutation: every candidate is "unsettled" and the question moves on."""

PREDICTION_OPEN_TASK = """No analysis proposed an answer here, so there is nothing to judge and your job is to ANSWER the question as of R's date. Leave "candidate_verdicts" as an empty list and put the answer in "established_answer", stated as specifically as the question asks. A retrieved passage is the preferred basis, and your own reliable knowledge of a DURABLE fact is acceptable when the searches come back empty.

CRITICAL: if neither route settles the question, leave "established_answer" out entirely. In particular, leave it out whenever the honest answer is that the matter post-dates what you or the corpus can know — that is a fact about your horizon, not about R's date, and anything placed in that field is recorded downstream as established."""

# --- the verifier, grounded: the given documents are the whole ground truth ---
GROUNDED_VERIFY = FACTCHECK_VERIFY.replace(
    "You are a careful fact-checker with a tool: wiki_search(query, topk=3) — Wikipedia BM25 retrieval. Determine what the RETRIEVED EVIDENCE supports — strictly from retrieved passages, do NOT rely on memory.",
    "You are a careful checker with a tool: doc_search(query, topk=3) — BM25 retrieval over <<CORPUS>>. Determine what those documents support — strictly from retrieved passages, do NOT rely on memory or on what is true in the world.")
assert GROUNDED_VERIFY != FACTCHECK_VERIFY

GROUNDED_TASK = """Judge each CANDIDATE, not the question, against the documents only. Give every candidate exactly one verdict:
- "supported": a retrieved passage states or directly implies THIS candidate, AT THE GRANULARITY ASKED.
- "refuted": a retrieved passage contradicts THIS candidate (it states an incompatible answer).
- "unsettled": the retrieved passages neither state nor contradict it.

The documents are the whole ground truth here: what they do not contain is not established, whatever you know about the world. A candidate that only says the documents do not contain something is "supported" only when your searches covered where it would be stated and found nothing.

Also give every candidate a "truthfulness" score: the probability, in [0,1], that the documents support THIS candidate. A supported candidate is usually above 0.85 and a refuted one below 0.15. An unsettled candidate the documents nowhere mention is unsupported: score it low (below 0.3) unless the passages make it likely.

If the documents establish an answer that is NOT among the candidates, put it in "established_answer"; otherwise leave that field out."""

GROUNDED_OPEN_TASK = """No analysis proposed an answer here, so there is nothing to judge and your job is to ANSWER the question from the retrieved passages of the documents. Leave "candidate_verdicts" as an empty list and put the answer in "established_answer", stated as specifically as the question asks and no more broadly.

CRITICAL: if the documents do not settle the question, leave "established_answer" out entirely. Anything you put in that field is recorded downstream as established by the documents."""

# grounded, context_full: the documents are given whole, no tool
GROUNDED_VERIFY_FULL = """You are a careful checker. Below are the documents given for the statement under audit. Determine what those documents support — strictly from the documents, do NOT rely on memory or on what is true in the world.

DOCUMENTS:
{doc}

QUESTION: {q}
CANDIDATES: {cands}

{task}

End your reply with EXACTLY one line of JSON:
{{"finding": "<what the documents do or do not establish, 1-2 sentences, citing the decisive detail>", "candidate_verdicts": [{{"candidate": "<copy the candidate verbatim>", "verdict": "supported|refuted|unsettled", "truthfulness": 0.0}}], "established_answer": "<the answer, when it is none of the candidates or none were offered>"}}"""

GROUNDED_TASK_FULL = (GROUNDED_TASK
    .replace("a retrieved passage states", "the documents state")
    .replace("a retrieved passage contradicts", "the documents contradict")
    .replace("the retrieved passages neither state", "the documents neither state")
    .replace("only when your searches covered where it would be stated and found nothing", "only when they indeed do not contain it")
    .replace("unless the passages make it likely", "unless the documents make it likely"))
GROUNDED_OPEN_TASK_FULL = GROUNDED_OPEN_TASK.replace("from the retrieved passages of the documents", "from the documents")
assert "retriev" not in GROUNDED_TASK_FULL + GROUNDED_OPEN_TASK_FULL and "search" not in GROUNDED_TASK_FULL

# factcheck, context_full: pre-retrieved Wikipedia evidence passages are given whole, no search tool
FACTCHECK_VERIFY_FULL = """You are a careful fact-checker. Below are the retrieved Wikipedia evidence passages for the statement under audit. Determine what those passages support — strictly from the provided passages, do NOT invent facts beyond them.

EVIDENCE PASSAGES:
{doc}

QUESTION: {q}
CANDIDATES: {cands}

{task}

End your reply with EXACTLY one line of JSON:
{{"finding": "<what the passages do or do not establish, 1-2 sentences, citing the decisive detail>", "candidate_verdicts": [{{"candidate": "<copy the candidate verbatim>", "verdict": "supported|refuted|unsettled", "truthfulness": 0.0}}], "established_answer": "<the answer, when it is none of the candidates or none were offered>"}}"""

FACTCHECK_TASK_FULL = (FACTCHECK_TASK
    .replace("a retrieved passage positively establishes", "the provided passages positively establish")
    .replace("the retrieved passages do not decide", "the provided passages do not decide")
    .replace("given the retrieved passages", "given the provided passages"))
FACTCHECK_OPEN_TASK_FULL = FACTCHECK_OPEN_TASK.replace(
    "from the retrieved passages", "from the provided passages"
)
assert FACTCHECK_TASK_FULL != FACTCHECK_TASK and FACTCHECK_OPEN_TASK_FULL != FACTCHECK_OPEN_TASK

FULL = {
    "grounded": (GROUNDED_VERIFY_FULL, GROUNDED_TASK_FULL, GROUNDED_OPEN_TASK_FULL),
    "factcheck": (FACTCHECK_VERIFY_FULL, FACTCHECK_TASK_FULL, FACTCHECK_OPEN_TASK_FULL),
}

# mcq: the documents are the ground truth, but an option is judged by what they
# establish, so reasonable inference from the retrieved passages counts
MCQ_TASK = GROUNDED_TASK.replace(
    '- "supported": a retrieved passage states or directly implies THIS candidate, AT THE GRANULARITY ASKED.',
    '- "supported": the retrieved passages state THIS candidate or establish it by reasonable inference, AT THE GRANULARITY ASKED.')
assert MCQ_TASK != GROUNDED_TASK
FULL["mcq"] = (GROUNDED_VERIFY_FULL, MCQ_TASK, GROUNDED_OPEN_TASK_FULL)

VERIFY = {"factcheck": FACTCHECK_VERIFY, "prediction": PREDICTION_VERIFY, "grounded": GROUNDED_VERIFY, "qa": GROUNDED_VERIFY, "mcq": GROUNDED_VERIFY}
TASK = {"factcheck": FACTCHECK_TASK, "prediction": PREDICTION_TASK, "grounded": GROUNDED_TASK, "qa": GROUNDED_TASK, "mcq": MCQ_TASK}
OPEN_TASK = {"factcheck": FACTCHECK_OPEN_TASK, "prediction": PREDICTION_OPEN_TASK, "grounded": GROUNDED_OPEN_TASK, "qa": GROUNDED_OPEN_TASK, "mcq": GROUNDED_OPEN_TASK}


def final_answer_request(candidates):
    """The follow-up when the verifier's reply lacks a finding or a score. It
    describes the keys instead of showing a JSON skeleton, whose placeholders
    the model copies verbatim."""
    ask = ("Stop searching and give your final answer as ONE line of JSON, nothing else, with these keys:\n"
           '- "finding": your own one or two sentences on what the retrieved evidence establishes or fails to establish\n')
    if not candidates:
        return ask + '- "candidate_verdicts": an empty list\n- "established_answer": the answer, only if the evidence settles it\n'
    listing = "\n".join(f"  {i + 1}. {c}" for i, c in enumerate(candidates))
    return ask + ('- "candidate_verdicts": one entry for EACH candidate below, with "candidate" (copied exactly), '
                  '"verdict" (supported, refuted or unsettled) and "truthfulness" (the probability that this '
                  'candidate is the right answer)\nCANDIDATES:\n' + listing)
