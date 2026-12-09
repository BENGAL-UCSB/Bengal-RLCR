"""What kind of statement R is, where a stage treats kinds differently."""
import re

# A counterfactual ("If X had happened, Y would ...") asserts nothing about the
# actual world: its premise is false by design and its consequence is
# hypothetical, so retrieval refutes its facts whatever its label. Stage 3 asks
# no crux about R's own facts for such statements, and the evaluation mixes no
# R facts into their score (ifqa: 1205 of 1273; none in factchd, hover or futurex).
COUNTERFACTUAL = re.compile(r"^\s*(if|had|were)\b.*\b(would|could|might)\b", re.I | re.S)


def is_counterfactual(statement):
    return bool(COUNTERFACTUAL.search(statement or ""))
