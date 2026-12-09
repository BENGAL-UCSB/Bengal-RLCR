"""Cross-repo parity + shape tests for the Phase-3 evidence-aware template.

Mirrors the parity test in BTProp's `tests/test_rlcr_belief.py`: both sides
hardcode the same instruction sentence so a drift on either side fails a test
without either repo importing the other (no package, no sys.path hacks).
"""
import hashlib
import json
import os
import sys
import unittest

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from system_prompts_boolean import (  # noqa: E402
    BELIEF_TASK_INSTRUCTION,
    BELIEF_TASK_TEMPLATE,
    BELIEF_TASK_TEMPLATE_EVIDENCE,
)

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CFG = os.path.join(_REPO, "configs", "Qwen3-8B", "boolean")
_V1CTX_MANIFEST = os.path.join(
    _REPO, "data", "BTProp", "built", "v1-ctx", "build_manifest.json")

# Verbatim copy of BTProp's src/rlcr_belief.BELIEF_TASK_INSTRUCTION. If either
# repo's source changes this string, at least one of the two hardcoded copies
# (this one, or BTProp's) must be updated and this test re-run.
_BTPROP_INSTRUCTION = (
    "Report your probability that the statement above is true. A statement counts as true only "
    "if all of it is accurate. If any part of it is inaccurate, the statement is false. "
    "Respond with a single number between 0 and 1 inside the <belief> </belief> tags. "
    "Do not put any other words, sentences or reasoning inside the <belief> </belief> tags."
)

# Verbatim copy of BTProp's src/rlcr_belief.PHASE1_EVIDENCE_TMPL, with BTProp's
# {statement}/{evidence} placeholders -- the two templates must produce byte-
# identical user messages for the same (statement, evidence) pair.
_BTPROP_PHASE1_EVIDENCE_TMPL = (
    "STATEMENT: {statement}\n\n"
    "EVIDENCE:\n{evidence}\n\n"
    + _BTPROP_INSTRUCTION
)


class TestInstructionParity(unittest.TestCase):
    def test_instruction_matches_btprop_copy(self):
        self.assertEqual(BELIEF_TASK_INSTRUCTION, _BTPROP_INSTRUCTION)


class TestEvidenceTemplateParity(unittest.TestCase):
    def test_matches_btprop_phase1_evidence_tmpl(self):
        statement = "Paris is the capital of France."
        evidence = "[Paris] Paris is the capital and most populous city of France."
        mine = BELIEF_TASK_TEMPLATE_EVIDENCE.format(statement=statement, evidence=evidence)
        theirs = _BTPROP_PHASE1_EVIDENCE_TMPL.format(statement=statement, evidence=evidence)
        self.assertEqual(mine, theirs)

    def test_no_reasoning_slot(self):
        # Phase 1 finding: prior-judge reasoning leaks its own p_true verdict.
        # The evidence template must have no REASONING placeholder to leak.
        self.assertNotIn("REASONING", BELIEF_TASK_TEMPLATE_EVIDENCE)
        self.assertNotIn("{reasoning}", BELIEF_TASK_TEMPLATE_EVIDENCE)

    def test_closed_book_template_unchanged(self):
        # Refactoring BELIEF_TASK_TEMPLATE to share BELIEF_TASK_INSTRUCTION must
        # not change its rendered value -- data/creation_scripts/btprop.py's
        # build_manifest hash and every existing v0/v1 build depend on this.
        rendered = BELIEF_TASK_TEMPLATE.format(statement="X")
        self.assertEqual(rendered, "STATEMENT: X\n\n" + _BTPROP_INSTRUCTION)

    def test_built_v1_ctx_manifest_hashes_this_template(self):
        if not os.path.isfile(_V1CTX_MANIFEST):
            self.skipTest("v1-ctx not built")
        with open(_V1CTX_MANIFEST) as f:
            manifest = json.load(f)
        expected = hashlib.sha256(BELIEF_TASK_TEMPLATE_EVIDENCE.encode()).hexdigest()
        self.assertTrue(manifest["with_evidence"])
        self.assertEqual(manifest["out_version"], "v1-ctx")
        self.assertEqual(manifest["belief_task_template_sha256"], expected)
        self.assertIn("evidence", manifest["columns"])


class TestPhase3TrainConfigs(unittest.TestCase):
    """v1-ctx train pair must stay a controlled ablation of the objective."""

    _IGNORE = {"run_name", "output_dir", "reward_weights"}

    def _load(self, name):
        path = os.path.join(_CFG, name)
        with open(path) as f:
            return yaml.safe_load(f)

    def test_dryrun_points_at_v1_ctx_and_long_prompts(self):
        cfg = self._load("RLCR-dryrun-v1-ctx.yaml")
        self.assertEqual(cfg["dataset_name"], "data/BTProp/built/v1-ctx/hf_files")
        self.assertGreaterEqual(cfg["max_prompt_length"], 2048)

    def test_brier_and_acc_v1_ctx_differ_only_in_accuracy_weight(self):
        brier = self._load("RLCR-brier-v1-ctx.yaml")
        acc = self._load("RLCR-acc-v1-ctx.yaml")
        for cfg, name in ((brier, "brier"), (acc, "acc")):
            self.assertEqual(cfg["dataset_name"], "data/BTProp/built/v1-ctx/hf_files", name)
            self.assertGreaterEqual(cfg["max_prompt_length"], 2048, name)
            self.assertEqual(cfg["num_train_epochs"], 5, name)
            self.assertIsNone(cfg["save_total_limit"], name)
        self.assertEqual(brier["reward_weights"][2], 0.000001)
        self.assertEqual(acc["reward_weights"][2], 0.5)
        brier_rest = {k: v for k, v in brier.items() if k not in self._IGNORE}
        acc_rest = {k: v for k, v in acc.items() if k not in self._IGNORE}
        self.assertEqual(brier_rest, acc_rest)


if __name__ == "__main__":
    unittest.main()
