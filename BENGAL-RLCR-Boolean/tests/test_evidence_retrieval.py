"""Offline tests for evidence_retrieval.py. No BM25, no GPU.

  python -m unittest tests.test_evidence_retrieval
"""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evidence_retrieval import (  # noqa: E402
    EVIDENCE_CAP,
    _EMPTY_EVIDENCE,
    evidence_block,
    fetch_evidence_map,
    retrieve,
)


class TestEvidenceBlock(unittest.TestCase):
    def test_empty_sentinel(self):
        self.assertEqual(evidence_block([]), _EMPTY_EVIDENCE)
        self.assertEqual(evidence_block(None), _EMPTY_EVIDENCE)

    def test_title_and_text_join(self):
        hits = [
            {"title": "Paris", "contents": "capital of France"},
            {"docid": "Q90", "text": "also a city"},
        ]
        self.assertEqual(
            evidence_block(hits),
            "[Paris] capital of France\n\n[Q90] also a city",
        )

    def test_truncate(self):
        hits = [{"title": "T", "contents": "x" * (EVIDENCE_CAP + 50)}]
        out = evidence_block(hits)
        self.assertEqual(len(out), EVIDENCE_CAP)


class TestRetrieveAndFetch(unittest.TestCase):
    def test_retrieve_reads_result_list(self):
        class _Resp:
            def raise_for_status(self):
                return None

            def json(self):
                return {"result": [[{"title": "A", "contents": "aaa"}]]}

        with patch("evidence_retrieval.requests.post", return_value=_Resp()) as post:
            hits = retrieve("stmt", "http://bm25:8000", topk=4)
        post.assert_called_once_with(
            "http://bm25:8000/retrieve",
            json={"queries": ["stmt"], "topk": 4},
            timeout=60.0,
        )
        self.assertEqual(hits, [{"title": "A", "contents": "aaa"}])

    def test_fetch_caches_and_skips_known(self):
        calls = []

        def fake_retrieve(statement, bm25_url, topk=4, timeout=60.0):
            calls.append(statement)
            return [{"title": "T", "contents": statement}]

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = os.path.join(tmp, "ev.json")
            with open(cache_path, "w") as f:
                json.dump({"already": "[old] cached"}, f)
            with patch("evidence_retrieval.retrieve", fake_retrieve):
                out = fetch_evidence_map(
                    ["already", "new", "new"],
                    bm25_url="http://bm25",
                    cache_path=cache_path,
                    max_workers=2,
                )
            self.assertEqual(calls, ["new"])
            self.assertEqual(out["already"], "[old] cached")
            self.assertEqual(out["new"], "[T] new")
            with open(cache_path) as f:
                persisted = json.load(f)
            self.assertEqual(persisted["new"], "[T] new")

    def test_fetch_records_retrieval_errors(self):
        def boom(statement, bm25_url, topk=4, timeout=60.0):
            raise RuntimeError("down")

        with patch("evidence_retrieval.retrieve", boom):
            out = fetch_evidence_map(["s"], bm25_url="http://bm25", max_workers=1)
        self.assertTrue(out["s"].startswith("(retrieval error: RuntimeError:"))


if __name__ == "__main__":
    unittest.main()
