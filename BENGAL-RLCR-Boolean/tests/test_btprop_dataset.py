"""Tests for the built BTProp dataset artifacts.

Run `python data/creation_scripts/btprop.py --version vN` first; the whole module skips if
no version is built, so that `pytest tests/` still passes on a fresh clone.

Every test runs against EVERY built version. That is deliberate: v1 changed the sources
(exfever/hover/ifqa/scifact rather than factchd/wikibio) and more than doubled the row
count, and the invariants below are exactly the ones that must survive such a change. A
test that only covers the version you happen to be training on is a test that passes while
the other version rots.

These assert the properties that are expensive to discover late: a leaked statement
between train and test invalidates every reported number, and a column name collision
would silently reroute the original `accuracy_reward` down its hotpot branch.

Note there are NO hardcoded row counts here. Sizes are checked against each version's own
`manifest.json`, which is the file the builder itself validates against
(`btprop.py:186-199`) -- duplicating the literals in a second place only creates something
that has to be edited every time a dataset is cut.
"""

import hashlib
import json
import os

import pytest

datasets = pytest.importorskip("datasets", reason="requires -r requirements-dev.txt")

from system_prompts_boolean import BELIEF_TASK_TEMPLATE  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOURCE_ROOT = os.path.join(REPO_ROOT, "data", "BTProp", "source")
BUILD_ROOT = os.path.join(REPO_ROOT, "data", "BTProp", "built")

REQUIRED_COLUMNS = {"problem", "answer", "statement", "statement_source", "domain", "pattern", "source_id"}


def _built_versions():
    """Every version with both a source manifest and a completed build, oldest first."""
    if not os.path.isdir(BUILD_ROOT):
        return []
    return sorted(
        name for name in os.listdir(BUILD_ROOT)
        if os.path.isdir(os.path.join(BUILD_ROOT, name, "hf_dict"))
        and os.path.isfile(os.path.join(SOURCE_ROOT, name, "manifest.json"))
    )


VERSIONS = _built_versions()

pytestmark = pytest.mark.skipif(
    not VERSIONS,
    reason="no dataset built; run `python data/creation_scripts/btprop.py --version v1`",
)


# --- Fixtures ----------------------------------------------------------------

@pytest.fixture(scope="module", params=VERSIONS)
def version(request):
    return request.param


@pytest.fixture(scope="module")
def source_dir(version):
    return os.path.join(SOURCE_ROOT, version)


@pytest.fixture(scope="module")
def output_dir(version):
    return os.path.join(BUILD_ROOT, version)


@pytest.fixture(scope="module")
def splits(output_dir):
    # keep_in_memory stops `.map()` in the prompt-rendering test from dropping a
    # cache-*.arrow file inside the dataset directory.
    return datasets.load_from_disk(os.path.join(output_dir, "hf_dict"), keep_in_memory=True)


@pytest.fixture(scope="module")
def ood(output_dir):
    return datasets.load_from_disk(os.path.join(output_dir, "ood_factcheckgpt"))["test"]


@pytest.fixture(scope="module")
def source_manifest(source_dir):
    with open(os.path.join(source_dir, "manifest.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def build_manifest(output_dir):
    with open(os.path.join(output_dir, "build_manifest.json")) as f:
        return json.load(f)


# --- Structure ---------------------------------------------------------------

def test_expected_splits_exist(splits):
    assert set(splits.keys()) == {"train", "validation", "test"}


def test_required_columns_present(splits, ood):
    for split in list(splits.values()) + [ood]:
        assert REQUIRED_COLUMNS.issubset(set(split.column_names))


def test_no_column_named_source(splits):
    """A column literally named `source` would make the ORIGINAL
    reward_fns.accuracy_reward take its hotpot exact-match branch
    (reward_fns.py:80), because every dataset column is forwarded to the reward
    functions as a kwarg. The BTProp builder emits `statement_source` instead.
    """
    for split in splits.values():
        assert "source" not in split.column_names


def test_parquet_directory_loads_with_load_dataset(output_dir):
    """rl_runner_boolean.py loads training data through load_dataset() with a
    single positional path, so split inference from the filename prefixes has to
    work or training fails only after the model has loaded on the cluster.
    """
    loaded = datasets.load_dataset(os.path.join(output_dir, "hf_files"))
    assert set(loaded.keys()) == {"train", "validation", "test"}


# --- Counts and balance ------------------------------------------------------

def test_split_sizes_match_source_manifest(splits, ood, source_manifest):
    counts = source_manifest["counts"]
    assert len(splits["train"]) == counts["splits"]["train"]["total"]
    assert len(splits["validation"]) == counts["splits"]["val"]["total"]
    assert len(splits["test"]) == counts["splits"]["test"]["total"]
    assert len(ood) == counts["heldout_factcheckgpt"]["n"]


# 8 per-device x 8 GPUs x 32 grad-accum = 2048 completions per optimizer step, and
# num_generations 32 means 64 UNIQUE prompts per step. A partial final batch is dropped.
PROMPTS_PER_STEP = 64
STEPS_PER_EPOCH = {5754: 89, 13678: 213}   # v0, v1


def test_steps_per_epoch_is_what_the_configs_claim(splits):
    """The number every disk and wall-clock projection in the configs is derived from.

    v0's 89 is confirmed by `max_steps: 89` in the 1-epoch run's trainer_state.json. Get
    this wrong and every checkpoint-count and runtime estimate rescales silently -- which
    already produced one 2.4x disagreement about how many checkpoints a 5-epoch run makes.
    """
    n = len(splits["train"])
    if n not in STEPS_PER_EPOCH:
        pytest.skip(f"no recorded steps/epoch for a {n}-row train split; add it here "
                    f"and update the config headers ({n // PROMPTS_PER_STEP} steps/epoch)")
    assert n // PROMPTS_PER_STEP == STEPS_PER_EPOCH[n]


def test_labels_are_only_true_or_false(splits, ood):
    for split in list(splits.values()) + [ood]:
        assert set(split["answer"]) <= {"True", "False"}


def test_train_val_test_are_exactly_balanced(splits):
    """Every version downsamples to 50/50, which is what removes the always-answer-True
    hack. It is also what makes `constant_base_rate` Brier exactly 0.25, the floor every
    reported number is read against."""
    for name, split in splits.items():
        n_true = sum(1 for a in split["answer"] if a == "True")
        assert n_true * 2 == len(split), f"{name} is not balanced: {n_true}/{len(split)}"


def test_ood_keeps_its_skewed_base_rate(ood, source_manifest):
    """factcheckgpt is ~74.8% True on purpose -- it IS the distribution shift, and the
    whole point of the OOD split is that calibration learned on a 50/50 prior meets a
    different one. Balancing it would delete the experiment.

    v1 copies this file byte-identically from v0 so OOD numbers stay comparable across
    dataset versions; the manifest comparison below is what would catch that drifting.
    """
    n_true = sum(1 for a in ood["answer"] if a == "True")
    assert n_true == source_manifest["counts"]["heldout_factcheckgpt"]["n_true"]
    assert n_true / len(ood) == pytest.approx(0.748, abs=0.001)
    assert n_true * 2 != len(ood), "the OOD split must NOT be balanced"


# --- Leakage -----------------------------------------------------------------

def test_no_statement_overlap_between_splits(splits):
    train = set(splits["train"]["statement"])
    validation = set(splits["validation"]["statement"])
    test = set(splits["test"]["statement"])
    assert not train & validation
    assert not train & test
    assert not validation & test


def test_ood_is_disjoint_from_train(splits, ood):
    assert not set(splits["train"]["statement"]) & set(ood["statement"])


# --- Prompt construction -----------------------------------------------------

def test_problem_contains_its_statement(splits):
    for split in splits.values():
        for row in split.select(range(min(200, len(split)))):
            assert row["statement"] in row["problem"]


def test_problem_instructs_a_single_probability(splits):
    """Belief semantics: one scalar, no verdict, no answer tag."""
    problem = splits["train"][0]["problem"]
    assert "<belief>" in problem
    assert "between 0 and 1" in problem
    assert "<answer>" not in problem


def test_template_hash_matches_build_manifest(build_manifest):
    """Catches a prompt edit that was never rebuilt into the dataset."""
    expected = hashlib.sha256(BELIEF_TASK_TEMPLATE.encode()).hexdigest()
    assert build_manifest["belief_task_template_sha256"] == expected


def test_source_csvs_unchanged_since_build(build_manifest, source_dir):
    """Catches a rebuilt-from-stale or edited-since-build source CSV."""
    for csv_name, expected_sha in build_manifest["source_csv_sha256"].items():
        with open(os.path.join(source_dir, csv_name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == expected_sha, csv_name


def test_build_manifest_records_the_version_it_built(build_manifest, version):
    """A build_manifest under vN that says it came from vM means the artifacts were built
    with the wrong --version and one dataset has silently overwritten the other."""
    assert build_manifest["source_dir"].endswith(version)
    assert build_manifest["output_dir"].endswith(version)


# --- End-to-end wiring -------------------------------------------------------

def test_prompts_render_through_the_boolean_processor(splits):
    """The path rl_runner_boolean.py takes: dataset -> chat messages."""
    from dataset_processing_boolean import process_boolean_dataset

    class _Args:
        task_spec = "gen"
        sys_prompt_name = "belief_analysis"

    processed = process_boolean_dataset(splits["train"].select(range(4)), _Args())
    prompt = processed[0]["prompt"]
    assert [m["role"] for m in prompt] == ["system", "user"]
    assert "<belief>" in prompt[0]["content"]
    assert processed[0]["statement"] in prompt[1]["content"]


def test_gold_answers_parse_through_the_reward_vocabulary(splits):
    """gold_to_indicator raises on an unrecognised label; make sure none exist."""
    from reward_fns_boolean import gold_to_indicator

    for split in splits.values():
        for answer in set(split["answer"]):
            assert gold_to_indicator(answer) in (0.0, 1.0)
