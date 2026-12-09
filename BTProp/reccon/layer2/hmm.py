"""Layer-2 aggregation via a 1-level HMM / belief tree.

The belief-tree HMM upward pass, specialised to a flat structure: one hidden root H and a set
of paraphrase leaves. It combines a prior on H with the paraphrases' truthfulness and relation
labels into a posterior P(H is true).

Design:
  * PRIOR  pi = the verifier's truthfulness b(a) for the candidate H asserts (0.5 without one).
    It is used ONLY as the prior; it is NOT re-emitted, so it is never double-counted.
  * EMISSION = identity (no fitted histogram): a variant's truthfulness c is taken at face value as
    P(variant = True) = c, P(variant = False) = 1 - c.
  * TRANSITION = the relation -> P(child | parent) matrix, one column per relation:
        synonym    (u<=>v)   parent=T -> child (T:1, F:0) ; parent=F -> (T:0, F:1)
        support    (v=>u)    parent=T -> child (T:1, F:0) ; parent=F -> (T:g, F:1-g)   # H entails u
        contradict (v=>~u)   parent=T -> child (T:0, F:1) ; parent=F -> (T:g, F:1-g)   # mutual excl.
        unrelated            parent=T/F -> (T:g, F:1-g)                                # cancels out
    g = the child's fallback base rate when the parent gives no information, 0.5.
  * COMBINE = HMM upward pass = a product over variants (each variant is one independent factor;
    any number of contradict/support/synonym variants is handled uniformly, no special-casing).

Posterior, in odds space:
    P(H=T)/P(H=F) = (pi_T/pi_F) * prod_i  beta_i(T)/beta_i(F)
with, for a variant of truthfulness c,
    beta_i(z) = emit(c, child=T) * P(child=T | parent=z, rel)
              + emit(c, child=F) * P(child=F | parent=z, rel)
and emit(c, T) = c, emit(c, F) = 1 - c.  Per-relation likelihood ratios (with g = 0.5):
    synonym    -> c / (1 - c)
    support    -> 2 c
    contradict -> 2 (1 - c)
    unrelated  -> 1

Standalone and side-effect free (no vLLM, no I/O). Used by reccon/answer_scores.py.
"""
from typing import Sequence, Mapping

# child fallback base rate when the parent state carries no information
G_FALLBACK = 0.5


def _transition(relation: str, parent_true: bool, child_true: bool, g: float) -> float:
    """P(child = child_true | parent = parent_true, relation)."""
    if relation == "synonym":            # biconditional u<=>v: child mirrors parent
        if parent_true:
            return 1.0 if child_true else 0.0
        return 0.0 if child_true else 1.0
    if relation == "support":            # H entails child (v=>u): parent True forces child True
        if parent_true:
            return 1.0 if child_true else 0.0
        return g if child_true else 1.0 - g
    if relation == "contradict":         # mutual exclusion (v=>~u): parent True forces child False
        if parent_true:
            return 0.0 if child_true else 1.0
        return g if child_true else 1.0 - g
    # unrelated / unknown: child is at its base rate regardless of the parent -> cancels in the ratio
    return g if child_true else 1.0 - g


def hmm_posterior(prior: float,
                  variants: Sequence[Mapping],
                  g: float = G_FALLBACK) -> float:
    """Posterior P(H is true) for one leaf.

    Args:
        prior:    P(H is true) before the paraphrases are seen.
        variants: list of dicts, each with keys 'relation' in
                  {synonym, support, contradict, unrelated} and 'truthfulness' in [0, 1].
        g:        child fallback base rate for support/contradict(parent=F) and unrelated.

    Returns:
        posterior probability that H is true, in [0, 1].
    """
    pi_t = min(max(float(prior), 1e-6), 1 - 1e-6)
    pi_f = 1.0 - pi_t
    beta_t, beta_f = 1.0, 1.0
    for v in variants:
        rel = v.get("relation", "unrelated")
        if rel == "unrelated":           # exactly cancels; skip for numerical cleanliness
            continue
        c = float(v["truthfulness"])
        emit_t, emit_f = c, 1.0 - c      # identity emission
        beta_t *= emit_t * _transition(rel, True, True, g) + emit_f * _transition(rel, True, False, g)
        beta_f *= emit_t * _transition(rel, False, True, g) + emit_f * _transition(rel, False, False, g)
    joint_t = pi_t * beta_t
    joint_f = pi_f * beta_f
    return joint_t / (joint_t + joint_f + 1e-15)

