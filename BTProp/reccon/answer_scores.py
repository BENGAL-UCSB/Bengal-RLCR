"""Scores of verified answers for the stage-5 judge, from stage 3
(verification) and stage 4 (Layer 2).

Every score is a truthfulness score, the probability that the answer is right:

  verified           the question was settled (confirmed/refuted) and the
                     verifier supported or refuted this answer: its truthfulness
  belief tree        the verifier left the answer unsettled and Layer 2
                     expanded it: q_H, the HMM posterior over its paraphrases
                     with the verifier's truthfulness b(a) as the prior
  verifier estimate  unsettled and Layer 2 did not run on it: the verifier's
                     own truthfulness

A chain's sub-claim has the score of the answer it gave, so the judge reads
the answers and who gave them rather than the sub-claims.
"""
from reccon.layer2.hmm import hmm_posterior


def usable(f):
    """False for a question stage 3 could not get an answer to (__ERR__,
    __NOSTOP__): it carries no finding at all, not even not_found."""
    return not str(f.get("finding", "")).startswith("__")


def truth(cv):
    """The verifier's truthfulness for one candidate."""
    x = cv.get("truthfulness")
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def q_h(L, prior):
    """Layer 2's score for H: its paraphrases update the prior."""
    c0 = 0.5 if prior is None else float(prior)
    vs = L.get("variants") or []
    return float(hmm_posterior(c0, vs)) if vs else c0


def answer_scores(f, l2rec):
    """candidate answer -> (score or None, src) for one question: the
    verifier's truthfulness, replaced by the Layer-2 posterior when the answer
    was left unsettled and Layer 2 ran on it. src is "verified" (the question
    settled it), "belief tree" or "verifier estimate"."""
    settled = f.get("status") in ("confirmed", "refuted")
    out = {}
    for cv in f.get("candidate_verdicts") or []:
        a = str(cv.get("candidate", "")).strip()
        if settled and cv.get("verdict") in ("supported", "refuted"):
            out[a] = (truth(cv), "verified")
        else:
            out[a] = (truth(cv), "verifier estimate")
    for tg in (l2rec or {}).get("targets", []):
        if tg.get("q") != f.get("q"):
            continue
        for x in tg.get("statements", []):
            L = x.get("l2") or {}
            a = str(x.get("asserts", "")).strip()
            if "variants" in L and out.get(a, (None, ""))[1] == "verifier estimate":
                out[a] = (q_h(L, out[a][0]), "belief tree")
    return out
