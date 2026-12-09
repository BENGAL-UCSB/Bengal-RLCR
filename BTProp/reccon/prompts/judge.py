"""Stage 5 prompts: the judge that scores one chain's verdict on R, given
every chain's verdict and rationale and every verification question. The
calls for the chains of one statement share everything up to the line that
names the chain to score, near the end, so the server's prefix cache serves
the shared context once."""


TMPL = """Independent reasoning chains each judged whether statement R is true, and they disagreed. A verification step then checked, with targeted retrieval, the facts the chains disagreed on. Your job: give ONE of these chains, named at the end, a truthfulness score, the probability that its verdict on R is right.

R: {R}
{task_note}
{chains}

VERIFICATION QUESTIONS (targeted retrieval on the disputed facts)
{questions}

How to read an answer line: "truthfulness" is the probability that the answer is right. "supported" or "refuted" means targeted retrieval settled it. "unsettled" means retrieval did not, and the number is only an estimate: from a belief tree over paraphrases when marked so, otherwise the verifier's own. An estimate below 0.5 is NOT reliable: it only says the evidence did not confirm the answer, not that the answer is false. Never treat such an answer as overturned; treat it as open. "given by" names the chains that put the answer forward, and R itself when R states that answer: a settled verdict on R's own answer settles that detail of R.

{steps}

The chain you score: CHAIN {focus}.

End your reply with EXACTLY one line of JSON:
{{"R_by_findings": "true|false|undetermined", "decisive": ["Q2"], "truthfulness": 0.8, "why": "<one sentence>"}}"""

# factcheck: a refuted detail decides R only when R itself states it.
# prediction: the named event is given, and post-cutoff "facts" stay open.
STEPS = {
    "factcheck": """First decide what the verification record says about R ITSELF:
- Take only SETTLED findings (status confirmed or refuted) that concern the same entities, events and attributes R is about. A finding about a different person, work or thing that shares a name is irrelevant. A question whose status is not_found settles nothing: missing evidence is not evidence against a claim.
- Ask: if these settled findings are true, is R true, false, or still undetermined? R is false when a settled finding contradicts any detail R itself states (a name, date, number, role or relation in R's own wording), however minor. A detail only a chain introduced, one R does not state (who founded a company, an exact count, a secondary date), does not decide R even when it is refuted.
- A detail of R is settled only by the verdict on R's own answer (supported or refuted). A question marked confirmed while R's answer is still unsettled settled some other answer, not R's. A finding that only reports that the passages do not mention something settles nothing, whatever its status. R is true by the findings only when every fact R states is settled true.
- If R is a counterfactual ("If A had ..., B would ..."), A is contrary to fact by design. A finding that A did not happen, that a detail inside the if-clause is off, or that B is not what actually happened does not decide R. R is false only when a settled finding shows that B does not follow under A, or contradicts a real-world fact B itself relies on.

Then, for the chain you score:
1. decisive: the questions its verdict on R actually rests on, the ones where its answer being wrong would flip its verdict. A side detail the chain mentions in passing is not decisive.
2. truthfulness:
   - The settled findings make R's truth value the OPPOSITE of its verdict: 0.1 to 0.2.
   - The settled findings make R's truth value MATCH its verdict: 0.85 to 0.95.
   - Otherwise R is still undetermined by settled findings: 0.35 to 0.65. Within that band, lean on the truthfulness of its answers to the decisive questions and on how directly its verdict follows from what it knows about R. A refuted side detail or a low truthfulness on a non-decisive question moves it at most slightly.
A chain whose side details were wrong can still be right about R. Do not reward a chain for agreeing with the others.""",
    "prediction": """First decide what the verification record says about R ITSELF: R_by_findings is "true" or "false" only if a settled finding all but decides the outcome, and "undetermined" otherwise.
- R's "by <date>" is when the question resolves: a finding that the event ends after that date does not decide R.
- WHAT R NAMES IS GIVEN. R names an event, fixture or matchup and asks about a property of it (a winner, a score, a figure). Take the named event as happening. A finding that the event will not take place, that the teams are not drawn together, or that a fixture is not scheduled does NOT decide R and does not rule out any chain: R presupposes the event.
- The retrieval corpus predates the event. A "settled" finding about something decided only later (a draw, a schedule, a lineup, whether a title is included, the outcome itself) is the verifier's guess, not evidence; treat it as open.

Then, for the chain you score:
1. decisive: read its rationale and find the questions its verdict actually RESTS ON, the ones where its answer, if wrong, would overturn the verdict. List their ids (Q1, Q2, ...). If its verdict rests on a fact no question covers, give an empty list.
2. For each decisive question, read the truthfulness of the answer this chain gave: a supported or refuted answer above 0.85 is established, one below 0.15 is overturned, anything else is open.
3. Check the whole verification record: a settled finding from ANY question, including one raised about another chain, can establish or overturn the fact a verdict rests on.
4. truthfulness:
   - Its answer to a decisive question overturned, or a settled finding that rules the verdict out: 0.1 to 0.2. An answer counts as overturned only if the corrected fact points R the OTHER way: a base rate, figure or date whose corrected value still supports the same verdict does not overturn it, and moves the truthfulness at most slightly.
   - Its answers to every decisive question established, and together they carry the verdict: 0.85 to 0.95.
   - Its decisive answers open, or the verdict rests on facts verification never reached: 0.5, adjusted only as far as the estimates warrant.
   - A verdict that rests on the named event not taking place (not scheduled, teams not drawn together, the title not included) rests on something R presupposes away: it is not established, whatever verification found; treat it as open (0.5 at most).
Do NOT judge how well the chain reasons. A chain that reasons carefully from a premise verification overturned is wrong, and gets a low truthfulness. A terse chain whose premises were established gets a high one. Do not reward a chain for agreeing with the others.""",
}

# A contradiction-only statement (chains within the spread that contradict each
# other on some fact): the chains agree on R, so weighting them cannot move the
# estimate. The judge reads the same record and scores R itself.
R_TMPL = """Independent reasoning chains each judged whether statement R is true. A verification step then checked, with targeted retrieval, the facts the chains disagreed on and the facts R itself states. Your job: give R ITSELF a truthfulness score, the probability that R is true.

R: {R}
{task_note}
{chains}

VERIFICATION QUESTIONS (targeted retrieval)
{questions}

How to read an answer line: "truthfulness" is the probability that the answer is right. "supported" or "refuted" means targeted retrieval settled it. "unsettled" means retrieval did not, and the number is only an estimate: from a belief tree over paraphrases when marked so, otherwise the verifier's own. An estimate below 0.5 is NOT reliable: it only says the evidence did not confirm the answer, not that the answer is false. "given by" names the chains that put the answer forward, and R itself when R states that answer. A question "Is this part of R true: ..." checks one fact R states, independently of the chains: R is true only if every fact it states is true.

Decide:
- Take only SETTLED findings (status confirmed or refuted) that concern the same entities, events and attributes R is about. A finding about a different person, work or thing that shares a name is irrelevant. A question whose status is not_found settles nothing.
- R is false when a settled finding contradicts any detail R itself states (a name, date, number, role, qualifier or relation in R's own wording), however minor. A detail only a chain introduced, one R does not state, does not decide R even when it is refuted.
- truthfulness:
  - The settled findings make R false: 0.05 to 0.2.
  - The settled findings make R true, every fact R states included: 0.8 to 0.95.
  - Otherwise R is undetermined by settled findings: 0.25 to 0.75. Within that band, weigh the estimates for R's own facts and the chains' verdicts and rationales. The chains are not independent evidence of each other: their agreement alone does not make R true.

End your reply with EXACTLY one line of JSON:
{{"R_by_findings": "true|false|undetermined", "truthfulness": 0.8, "why": "<one sentence>"}}"""

STEPS["grounded"] = """First decide what the verification record says about R ITSELF, judged against the given documents, not the world:
- Take only SETTLED findings (status confirmed or refuted) about the entities, events and attributes R states. A question whose status is not_found settles nothing by itself.
- R is unsupported (false) when a settled finding contradicts any detail R states, or when a question about R's own facts ("Is this part of R true: ...") found that the documents do not support that fact (refuted, or unsettled with a score below 0.3). A detail only a chain introduced, one R does not state, does not decide R.
- A detail of R is settled only by the verdict on R's own answer (supported or refuted). R is supported by the findings only when every fact R states is supported.

Then, for the chain you score:
1. decisive: the questions its verdict on R actually rests on.
2. truthfulness:
   - The findings make R's support status the OPPOSITE of its verdict: 0.1 to 0.2.
   - The findings make R's support status MATCH its verdict: 0.85 to 0.95.
   - Otherwise 0.35 to 0.65, leaning on the scores of its answers to the decisive questions.
A chain that accepts R because R is true in the world, while the documents do not support it, is wrong here. Do not reward a chain for agreeing with the others."""

STEPS["qa"] = """R is a multiple-choice question about given documents, and each chain answered it. First decide what the verification record says about the question, judged against the documents:
- Take only SETTLED findings (status confirmed or refuted) about the facts the options turn on. A finding settles a fact only by its verdict on that fact; a question whose status is not_found settles nothing.

Then, for the chain you score:
1. decisive: the questions its chosen option actually rests on.
2. truthfulness, the probability that its chosen option is the correct answer:
   - Settled findings contradict a fact its answer rests on, or establish another option: 0.1 to 0.2.
   - Settled findings establish the facts its answer rests on, and those facts single out its option over the others: 0.85 to 0.95.
   - Otherwise 0.35 to 0.65, leaning on the scores of its answers to the decisive questions and on how directly its option follows from what it found in the documents.
Do not reward a chain for agreeing with the others."""

STEPS["mcq"] = """R is a multiple-choice question with ONE proposed answer; judge whether that option is the correct one, against the given documents. First decide what the verification record says:
- Take only SETTLED findings (status confirmed or refuted). A question whose status is not_found settles nothing by itself.
- The proposed option is wrong when a settled finding contradicts a fact it rests on or establishes another option. It is right when settled findings establish the facts it rests on and single it out over the other options.

Then, for the chain you score:
1. decisive: the questions its verdict actually rests on.
2. truthfulness:
   - The findings make the option's status the OPPOSITE of the chain's verdict: 0.1 to 0.2.
   - The findings make the option's status MATCH the chain's verdict: 0.85 to 0.95.
   - Otherwise 0.35 to 0.65, leaning on the scores of its answers to the decisive questions.
Do not reward a chain for agreeing with the others."""

TASK_NOTE = {"factcheck": "",
             "prediction": "R predicts an outcome that had not happened when the chain reasoned. Judge the forecast by the facts, trends and plans it rests on.\n",
             "grounded": "R is judged against the given documents, not the world: a claim they do not support is a hallucination even if it is true.\n",
             "qa": "R is a multiple-choice question; each chain chose an option. Score whether that option is the correct answer, judged against the given documents.\n",
             "mcq": "R is a multiple-choice question with one proposed answer; the chain's verdict is whether that option is correct, judged against the given documents.\n"}

CORRECTION = ('A previous reply could not be parsed. Reply with ONLY one JSON object holding '
              '"R_by_findings", "decisive" (a list of question ids), "truthfulness" (a number in [0, 1]) and "why".')
CORRECTION_R = ('A previous reply could not be parsed. Reply with ONLY one JSON object holding '
                '"R_by_findings", "truthfulness" (a number in [0, 1]) and "why".')
