"""Pin the two write paths in `evaluation_boolean.py` that have destroyed data.

Both failures below actually happened, and neither was caught by a test:

1. An eval whose arms were all cached wrote `{}` over
   `results/Boolean-models/test/metrics.json`. Cheap to recover -- metrics are a pure
   function of the stored generations -- but the same mechanism also writes *partial*
   files that look valid and silently omit arms, which nobody notices.

2. `save_outputs` deleted the generation store before renaming its replacement into
   place, leaving a window with no copy on disk. That store is the expensive artifact:
   rebuilding it needs the model plus GPU hours, so this is the one worth guarding.

`evaluation_boolean` imports vllm and transformers, neither of which installs on the
Mac used for local development. Rather than duplicate the logic (which would drift from
the code it claims to pin), stub those two modules and import the real functions.
"""

import json
import os
import shutil
import sys
import types

import pytest

datasets = pytest.importorskip("datasets", reason="requires -r requirements-dev.txt")
pytest.importorskip("sklearn", reason="requires -r requirements-dev.txt")


class _StubModule(types.ModuleType):
    """A module whose every attribute resolves to a distinct dummy class.

    Listing only the names `evaluation_boolean` imports is not enough: `datasets`
    inspects `sys.modules` during serialization and reaches for
    `transformers.PreTrainedTokenizerBase`, and other libraries probe other names.
    Answering anything asked is more durable than maintaining a list.
    """

    def __getattr__(self, name):
        cls = type(name, (), {})
        setattr(self, name, cls)
        return cls


# `setdefault`, so the real packages win on the cluster where they exist. Nothing in
# these stubs is ever called -- every test below exercises a CPU-only path.
sys.modules.setdefault("vllm", _StubModule("vllm"))
sys.modules.setdefault("transformers", _StubModule("transformers"))

import evaluation_boolean as ev  # noqa: E402
from eval.eval_args import LocalConfig  # noqa: E402


# --------------------------------------------------------------------------- #
# write_metrics
# --------------------------------------------------------------------------- #
REAL_METRICS = {
    "Base": {"brier_truth": 0.2474, "accuracy": 0.6708},
    "RLCR": {"brier_truth": 0.2153, "accuracy": 0.6542},
}


def test_empty_metrics_never_overwrite_real_ones(tmp_path):
    """The exact regression: every arm cached, so nothing to write. Leave the file."""
    target = tmp_path / "metrics.json"
    target.write_text(json.dumps(REAL_METRICS))

    assert ev.write_metrics(str(tmp_path), {}) is None
    assert json.loads(target.read_text()) == REAL_METRICS


def test_empty_metrics_do_not_create_a_file(tmp_path):
    """Declining to write must not leave an empty placeholder behind either."""
    ev.write_metrics(str(tmp_path), {})
    assert not (tmp_path / "metrics.json").exists()


def test_real_metrics_are_written_and_readable(tmp_path):
    written = ev.write_metrics(str(tmp_path), REAL_METRICS)
    assert written == str(tmp_path / "metrics.json")
    assert json.loads((tmp_path / "metrics.json").read_text()) == REAL_METRICS


def test_write_leaves_no_staging_file(tmp_path):
    """The swap must clean up after itself, or the next run sees a stale .tmp."""
    ev.write_metrics(str(tmp_path), REAL_METRICS)
    assert os.listdir(tmp_path) == ["metrics.json"]


def test_write_creates_a_missing_log_dir(tmp_path):
    nested = tmp_path / "results" / "Boolean-models" / "test-acc"
    ev.write_metrics(str(nested), REAL_METRICS)
    assert json.loads((nested / "metrics.json").read_text()) == REAL_METRICS


def test_second_write_replaces_rather_than_merges(tmp_path):
    """Documents real behaviour: the file is a snapshot of one run, not an accumulator."""
    ev.write_metrics(str(tmp_path), REAL_METRICS)
    ev.write_metrics(str(tmp_path), {"RLCR-acc": {"brier_truth": 0.2145}})
    assert set(json.loads((tmp_path / "metrics.json").read_text())) == {"RLCR-acc"}


# --------------------------------------------------------------------------- #
# save_outputs -- the expensive artifact
# --------------------------------------------------------------------------- #
def _tiny_store(path):
    ds = datasets.Dataset.from_dict(
        {"answer": ["True", "False"], "Base-output_0": ["<belief>0.9</belief>",
                                                        "<belief>0.2</belief>"]}
    )
    ds.save_to_disk(str(path))
    return ds


def test_save_outputs_round_trips(tmp_path):
    store = tmp_path / "store"
    _tiny_store(store)
    reloaded = datasets.load_from_disk(str(store))

    ev.save_outputs(reloaded, str(store), loaded_from_store=True)

    out = datasets.load_from_disk(str(store))
    assert out["answer"] == ["True", "False"]


def test_save_outputs_never_deletes_the_live_store(tmp_path, monkeypatch):
    """The invariant that separates the fixed code from the broken code.

    The old version called `rmtree(store_name)` and only then renamed the replacement
    into place, so an interruption between those lines left the data solely under
    `.tmp` -- a name the *next* run deletes on entry, destroying the last copy. The
    fixed version renames the old store to `.old` first and never deletes the live
    path at all.

    Verified against both versions: the pre-fix code calls rmtree on the store itself
    and fails this assertion; the fixed code only ever rmtrees `.old`.

    Asserted as an invariant rather than by simulating a crash on purpose: the old
    code makes only one `os.rename` call, so a test that failed the *second* rename
    would never fire against it and would pass vacuously.
    """
    store = tmp_path / "store"
    _tiny_store(store)
    reloaded = datasets.load_from_disk(str(store))

    deleted = []
    real_rmtree = shutil.rmtree

    def spy_rmtree(path, *args, **kwargs):
        deleted.append(str(path))
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(ev.shutil, "rmtree", spy_rmtree)
    ev.save_outputs(reloaded, str(store), loaded_from_store=True)

    assert str(store) not in deleted, (
        f"the live generation store was deleted before its replacement was in place; "
        f"rmtree calls were {deleted}"
    )
    assert datasets.load_from_disk(str(store))["answer"] == ["True", "False"]
    assert not (tmp_path / "store.old").exists(), "the retired copy was left behind"


# --------------------------------------------------------------------------- #
# rescore_cached_arm -- scoring without generation
# --------------------------------------------------------------------------- #
def test_rescore_cached_arm_scores_from_stored_generations():
    """A cached arm must still produce metrics, with no model and no GPU.

    This is what makes the `{}` write unreachable: the arm reaches `all_metrics`
    even though its generation step was skipped.
    """
    ds = datasets.Dataset.from_dict(
        {
            "answer": ["True", "False", "True", "False"],
            "RLCR-output_0": [
                "<belief>0.9</belief>",
                "<belief>0.1</belief>",
                "<belief>0.8</belief>",
                "<belief>0.3</belief>",
            ],
        }
    )
    config = LocalConfig(name="RLCR", model="(cached)", check_fn="belief_verifier", n=1)

    metrics = ev.rescore_cached_arm(ds, config)

    assert metrics, "cached arm produced no metrics"
    assert "brier_truth" in metrics
    # Beliefs 0.9/0.1/0.8/0.3 against True/False/True/False:
    # (0.1^2 + 0.1^2 + 0.2^2 + 0.3^2) / 4 = 0.0375
    assert metrics["brier_truth"] == pytest.approx(0.0375, abs=1e-6)
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_rescore_returns_none_without_a_check_fn():
    ds = datasets.Dataset.from_dict({"answer": ["True"], "X-output_0": ["<belief>0.6</belief>"]})
    assert ev.rescore_cached_arm(ds, LocalConfig(name="X", model="(cached)")) is None


def test_rescore_rejects_an_unknown_check_fn():
    ds = datasets.Dataset.from_dict({"answer": ["True"], "X-output_0": ["<belief>0.6</belief>"]})
    config = LocalConfig(name="X", model="(cached)", check_fn="not_a_real_verifier")
    with pytest.raises(ValueError, match="Unknown check_fn"):
        ev.rescore_cached_arm(ds, config)
