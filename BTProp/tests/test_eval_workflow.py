"""Cohort and input checks shared by IFQA, OOD, and LongBench runs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.compare_runs import check_run_inputs, compare  # noqa: E402
from eval.prepare_rlcr_inputs import build  # noqa: E402
from run_rlcr import check_frozen_cohort  # noqa: E402


def test_grounded_inputs_keep_context_and_require_evidence():
    record = {"statement": "Claim A", "gold": True, "context": ["Passage one", "Passage two"]}
    row = build([record], [], "grounded")[0]
    assert row["evidence"] == "Passage one\n\nPassage two"
    assert row["context"] == record["context"]
    with pytest.raises(ValueError, match="no evidence"):
        build([{"statement": "Claim B", "gold": False, "context_id": "doc-1"}], [], "grounded")


def test_mcq_requires_one_true_option_and_all_choices():
    rows = [{"statement": f"Answer {c}", "gold": c == "C", "qid": "q1",
             "choice": c, "evidence": "Frozen document passage"} for c in "ABCD"]
    assert len(build(rows, [], "mcq")) == 4
    with pytest.raises(ValueError, match="four options"):
        build(rows[:-1], [], "mcq")
    with pytest.raises(ValueError, match="four options"):
        build(rows + [dict(rows[0])], [], "mcq")


def test_frozen_cohort_and_manifest_prevent_different_evidence(tmp_path):
    import json
    records = tmp_path / "records.json"
    records.write_text(json.dumps([{"statement": "A", "gold": True}]))
    stage1 = tmp_path / "stage1.jsonl"
    stage1.write_text(json.dumps({"statement": "A", "root_gold": True, "evidence": "passage"}) + "\n")
    check_frozen_cohort(stage1, records)
    stage1.write_text(json.dumps({"statement": "B", "root_gold": True, "evidence": "passage"}) + "\n")
    with pytest.raises(ValueError, match="different statements"):
        check_frozen_cohort(stage1, records)
    base, trained = tmp_path / "base", tmp_path / "trained"
    base.mkdir(); trained.mkdir()
    settings = {"dataset": "ifqa", "stage1_input_sha256": "frozen", "records_sha256": "records",
                "config_sha256": "config", "search_backend": None, "longbench_contexts_sha256": None}
    (base / "rlcr_manifest.json").write_text(json.dumps(settings))
    (trained / "rlcr_manifest.json").write_text(json.dumps({**settings, "stage1_input_sha256": "other"}))
    with pytest.raises(ValueError, match="Frozen inputs"):
        check_run_inputs(base, trained, "ifqa", "records")


def test_comparison_rejects_mismatched_coverage_and_records_document_groups():
    records = [{"statement": "A", "gold": True, "document_group": "d1"},
               {"statement": "B", "gold": False, "document_group": "d1"},
               {"statement": "C", "gold": True, "document_group": "d2"}]
    base = {"A": (True, 0.8), "B": (False, 0.7), "C": (True, 0.7)}
    trained = {"A": (True, 0.9), "B": (False, 0.3)}
    with pytest.raises(ValueError, match="different parseable"):
        compare(base, trained, records, allow_intersection=False, repeats=0, seed=1)
    result = compare(base, trained, records, allow_intersection=True, repeats=100, seed=1)
    assert result["matched"] == 2
    assert result["excluded_base_only"] == 1
    assert result["bootstrap_groups"] == 1
    assert result["trained_minus_base_brier_x100"] < 0
