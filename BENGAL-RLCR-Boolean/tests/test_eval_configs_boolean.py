"""Tests for the boolean eval configs and the end-to-end scoring contract.

`evaluation_boolean.py` cannot be imported here -- it pulls in vllm -- so these
tests validate the *contract* it depends on instead: that each config parses into
`GlobalArgs`/`LocalConfig`, that the dataset path and split it names actually
load, that the `hash_key` column exists, that the named `check_fn` is real, and
that the verifier then runs on genuine rows at genuine scale.

That contract is what breaks on a cluster after a model has already loaded, so
it is worth pinning locally.
"""

import glob
import json
import os

import pytest

datasets = pytest.importorskip("datasets", reason="requires -r requirements-dev.txt")
pytest.importorskip("sklearn", reason="requires -r requirements-dev.txt")

from eval.check_functions_boolean import belief_verifier  # noqa: E402
from eval.eval_args import GlobalArgs, LocalConfig  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_DIR = os.path.join(REPO_ROOT, "eval_configs", "Boolean-models")
CONFIG_PATHS = sorted(glob.glob(os.path.join(CONFIG_DIR, "*.json")))

# Mirrors evaluation_boolean.CHECK_FN_REGISTRY. Duplicated rather than imported
# because that module imports vllm at scope.
VALID_CHECK_FNS = {"belief_verifier"}


def parse_config(path):
    """Split a config file the way evaluation_boolean.__main__ does."""
    with open(path) as f:
        entries = json.load(f)
    return GlobalArgs(**entries[0]), [LocalConfig(**e) for e in entries[1:]]


def load_split(global_args):
    """Mirrors evaluation_boolean.load_eval_dataset, minus the Hub fallback."""
    return datasets.load_from_disk(os.path.join(REPO_ROOT, global_args.dataset_name))[
        global_args.split
    ]


def test_configs_exist():
    assert CONFIG_PATHS, f"no eval configs found in {CONFIG_DIR}"


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda p: os.path.basename(p))
def test_config_parses_into_the_dataclasses(path):
    global_args, local_configs = parse_config(path)
    assert global_args.dataset_name
    assert global_args.store_name
    assert global_args.log_path
    assert local_configs, "config declares no model arms"


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda p: os.path.basename(p))
def test_check_fn_and_prompt_names_resolve(path):
    from system_prompts_boolean import get_boolean_sys_prompt

    _, local_configs = parse_config(path)
    for config in local_configs:
        assert config.check_fn in VALID_CHECK_FNS, f"{config.name}: {config.check_fn}"
        get_boolean_sys_prompt(config.sys_prompt_name)  # raises on a typo
        assert config.model, f"{config.name} has no model"


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda p: os.path.basename(p))
def test_arm_names_are_unique(path):
    """Arm names become output column prefixes; a duplicate would collide."""
    _, local_configs = parse_config(path)
    names = [c.name for c in local_configs]
    assert len(names) == len(set(names)), names


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda p: os.path.basename(p))
def test_dataset_path_and_split_load(path):
    global_args, _ = parse_config(path)
    if not os.path.isdir(os.path.join(REPO_ROOT, global_args.dataset_name)):
        pytest.skip("dataset not built; run `python data/creation_scripts/btprop.py`")
    split = load_split(global_args)
    assert len(split) > 0
    # hash_key feeds eval_utils.hash_dataset, which indexes the column directly.
    assert global_args.hash_key in split.column_names
    assert "answer" in split.column_names


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda p: os.path.basename(p))
def test_verifier_runs_end_to_end_on_real_rows(path):
    """Score synthetic generations over real dataset rows.

    This exercises the same code path a cluster eval takes after vLLM returns:
    attach an output column per sample, run the check function, then serialise
    the metrics.
    """
    global_args, local_configs = parse_config(path)
    if not os.path.isdir(os.path.join(REPO_ROOT, global_args.dataset_name)):
        pytest.skip("dataset not built; run `python data/creation_scripts/btprop.py`")

    split = load_split(global_args).select(range(50))
    config = local_configs[0]
    config.n = 1

    # A deliberately imperfect stand-in policy: well-calibrated on every other
    # row, wrong-side on the rest, and unparseable on every fifth, so every
    # diagnostic has something to report.
    outputs = []
    for i, gold in enumerate(split["answer"]):
        if i % 5 == 0:
            reported = "I am not sure"
        elif i % 2 == 0:
            reported = "0.9" if gold == "True" else "0.1"
        else:
            reported = "0.4" if gold == "True" else "0.6"
        outputs.append(
            f"reasoning </think> <analysis> doubts </analysis> <belief> {reported} </belief>"
        )
    scored = split.add_column(f"{config.name}-output_0", outputs)

    label_dict, metrics = belief_verifier(scored, config)

    for key, values in label_dict.items():
        assert len(values) == len(scored), key
        # Every column must attach cleanly, which is what evaluation_boolean does.
        scored = scored.add_column(key, values)

    for key in (
        "accuracy",
        "brier_score",
        "ece",
        "brier_truth",
        "ece_truth",
        "auroc_truth",
        "belief_parse_rate",
        "belief_std",
        "between_prompt_belief_std",
        "belief_histogram",
        "by_statement_source",
    ):
        assert key in metrics, key

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["brier_truth"] <= 1.0
    # 1 in 5 rows is deliberately unparseable.
    assert metrics["belief_parse_rate"] == pytest.approx(0.8)
    # The policy discriminates between claims, so beliefs must not be collapsed.
    assert metrics["between_prompt_belief_std"] > 0.1

    json.dumps(metrics)  # metrics.json must be writable
