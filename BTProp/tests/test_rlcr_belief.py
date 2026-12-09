"""Unit tests for src/rlcr_belief.py (Phase-1 belief head helpers).

Runs fully offline:  python -m pytest tests/test_rlcr_belief.py -q
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rlcr_belief import (
    BELIEF_TASK_INSTRUCTION,
    EVIDENCE_CAP,
    PHASE1_EVIDENCE_TMPL,
    PHASE1_TASK_TMPL,
    ROOT_ONLY_TMPL,
    belief_messages,
    chain_reliability_messages,
    evidence_block,
    evidence_to_train_format,
    extract_belief,
    format_chain,
    root_chain_messages,
    root_only_messages,
)

# Verbatim instruction sentence from BENGAL-RLCR-Boolean BELIEF_TASK_TEMPLATE.
# If the RLCR source changes this string, this test must fail.
_RLCR_INSTRUCTION = (
    "Report your probability that the statement above is true. A statement counts as true only "
    "if all of it is accurate. If any part of it is inaccurate, the statement is false. "
    "Respond with a single number between 0 and 1 inside the <belief> </belief> tags. "
    "Do not put any other words, sentences or reasoning inside the <belief> </belief> tags."
)


class TestExtractBelief(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_belief("<belief>0.8</belief>"), 0.8)

    def test_markdown_emphasis(self):
        self.assertEqual(extract_belief("<belief>**0.8**</belief>"), 0.8)

    def test_trailing_punctuation(self):
        self.assertEqual(extract_belief("<belief>0.8.</belief>"), 0.8)

    def test_last_block_wins(self):
        text = "<belief>0.2</belief> filler <belief>0.9</belief>"
        self.assertEqual(extract_belief(text), 0.9)

    def test_out_of_range(self):
        self.assertIsNone(extract_belief("<belief>1.5</belief>"))

    def test_unparseable(self):
        self.assertIsNone(extract_belief("<belief>abc</belief>"))
        self.assertIsNone(extract_belief("<belief>NaN</belief>"))

    def test_missing(self):
        self.assertIsNone(extract_belief("no tags here"))

    def test_empty_none(self):
        self.assertIsNone(extract_belief(""))
        self.assertIsNone(extract_belief(None))


class TestEvidenceBlock(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(evidence_block([]), "(no evidence retrieved)")
        self.assertEqual(evidence_block(None), "(no evidence retrieved)")

    def test_all_errors(self):
        hist = [{"result": "ERROR: timeout"}, {"result": "ERROR: 500"}]
        self.assertEqual(evidence_block(hist), "(no evidence retrieved)")

    def test_join_and_drop_error(self):
        hist = [
            {"result": "passage A"},
            {"result": "ERROR: skip"},
            {"result": "passage B"},
        ]
        self.assertEqual(evidence_block(hist), "passage A\n\npassage B")

    def test_truncate(self):
        hist = [{"result": "x" * (EVIDENCE_CAP + 100)}]
        out = evidence_block(hist)
        self.assertEqual(len(out), EVIDENCE_CAP)


class TestParityAndMessages(unittest.TestCase):
    def test_instruction_parity(self):
        self.assertEqual(BELIEF_TASK_INSTRUCTION, _RLCR_INSTRUCTION)
        self.assertIn(_RLCR_INSTRUCTION, PHASE1_TASK_TMPL)

    def test_belief_messages_shape(self):
        msgs = belief_messages("S is true.", "ev text", "prior reason")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")
        user = msgs[1]["content"]
        self.assertIn("STATEMENT: S is true.", user)
        self.assertIn("EVIDENCE:\nev text", user)
        self.assertIn("PRIOR REASONING:\nprior reason", user)
        self.assertIn(_RLCR_INSTRUCTION, user)

    def test_belief_messages_no_reasoning(self):
        self.assertIn(_RLCR_INSTRUCTION, PHASE1_EVIDENCE_TMPL)
        self.assertNotIn("PRIOR REASONING", PHASE1_EVIDENCE_TMPL)
        msgs = belief_messages(
            "S is true.", "ev text", "should not appear",
            include_reasoning=False,
        )
        user = msgs[1]["content"]
        self.assertIn("STATEMENT: S is true.", user)
        self.assertIn("EVIDENCE:\nev text", user)
        self.assertNotIn("PRIOR REASONING", user)
        self.assertNotIn("should not appear", user)
        self.assertIn(_RLCR_INSTRUCTION, user)


class TestChainContext(unittest.TestCase):
    def test_format_chain_omits_probabilities(self):
        text = format_chain([
            {"step": 1, "claim": "A is true.", "depends_on": [], "probability": 0.91},
            {"step": 2, "claim": "So B.", "depends_on": [1], "probability": 0.2},
        ])
        self.assertIn("[1] (grounding) A is true.", text)
        self.assertIn("[2] (depends on 1) So B.", text)
        self.assertNotIn("0.91", text)
        self.assertNotIn("0.2", text)

    def test_root_and_reliability_keep_instruction(self):
        chain = "[1] (grounding) A."
        root = root_chain_messages("R.", chain)[1]["content"]
        rel = chain_reliability_messages("R.", chain)[1]["content"]
        self.assertIn("STATEMENT: R.", root)
        self.assertIn("REASONING CHAIN:\n" + chain, root)
        self.assertIn(_RLCR_INSTRUCTION, root)
        self.assertIn("ROOT CLAIM:\nR.", rel)
        self.assertIn(_RLCR_INSTRUCTION, rel)
        self.assertNotIn("PRIOR REASONING", root)
        self.assertNotIn("PRIOR REASONING", rel)

    def test_root_only_matches_closed_book_template(self):
        # Byte-identical to RLCR BELIEF_TASK_TEMPLATE shape.
        expected = "STATEMENT: {statement}\n\n" + _RLCR_INSTRUCTION
        self.assertEqual(ROOT_ONLY_TMPL, expected)
        user = root_only_messages("R is true.")[1]["content"]
        self.assertEqual(user, expected.format(statement="R is true."))
        self.assertNotIn("REASONING CHAIN", user)
        self.assertNotIn("EVIDENCE:", user)


class TestEvidenceTrainFormat(unittest.TestCase):
    def test_rewrite_deploy_line(self):
        deploy = "[1] Sea level rise: Yet, out of the 20 countries."
        train = evidence_to_train_format(deploy)
        self.assertEqual(train, "[Sea level rise] Yet, out of the 20 countries.")

    def test_sentinel_untouched(self):
        self.assertEqual(
            evidence_to_train_format("(no evidence retrieved)"),
            "(no evidence retrieved)",
        )

    def test_already_train_shape(self):
        text = "[Due Date] Due Date is a 2010 film."
        self.assertEqual(evidence_to_train_format(text), text)


if __name__ == "__main__":
    unittest.main()
