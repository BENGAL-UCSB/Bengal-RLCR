"""Pin the safety behaviour of `scripts/strip_optimizer_state.py`.

That script deletes ~107 GB `global_step*/` directories, so its refusals matter more than
its successes. The specific hazard: every checkpoint ships `zero_to_fp32.py`, which can
rebuild the model weights from the DeepSpeed optimizer shards. So the optimizer state is
effectively a second copy of the weights, and deleting it over an incomplete `.safetensors`
set turns a recoverable checkpoint into a lost one -- silently, until something tries to
load it weeks later.

Everything here runs on tiny fake checkpoints; no real weights or GPU involved.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import strip_optimizer_state as sos  # noqa: E402

SHARDS = [f"model-0000{i}-of-00004.safetensors" for i in range(1, 5)]
SHARD_BYTES = 4096


def make_checkpoint(root, step, *, drop_shard=False, truncate=False, no_index=False,
                    no_config=False, optimizer=True):
    """A minimal checkpoint directory, optionally damaged in one specific way."""
    ckpt = root / f"checkpoint-{step}"
    ckpt.mkdir(parents=True)
    if optimizer:
        (ckpt / f"global_step{step}").mkdir()
        (ckpt / f"global_step{step}" / "state.pt").write_bytes(b"\0" * 40960)
        (ckpt / "latest").write_text(f"global_step{step}")
    if not no_config:
        (ckpt / "config.json").write_text("{}")
    for i, shard in enumerate(SHARDS):
        if drop_shard and i == 2:
            continue
        size = SHARD_BYTES // 2 if (truncate and i == 0) else SHARD_BYTES
        (ckpt / shard).write_bytes(b"\0" * size)
    if not no_index:
        (ckpt / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": SHARD_BYTES * len(SHARDS)},
            "weight_map": {f"layer.{i}.weight": SHARDS[i % 4] for i in range(20)},
        }))
    return ckpt


# --------------------------------------------------------------------------- #
# verify_weights -- the precondition for deleting anything
# --------------------------------------------------------------------------- #
def test_healthy_checkpoint_passes(tmp_path):
    ok, detail = sos.verify_weights(make_checkpoint(tmp_path, 89))
    assert ok, detail
    assert "matches index" in detail


def test_missing_shard_is_rejected(tmp_path):
    """A shard the index names but that is absent means missing layers."""
    ok, detail = sos.verify_weights(make_checkpoint(tmp_path, 89, drop_shard=True))
    assert not ok
    assert "not on disk" in detail


def test_truncated_shard_is_rejected(tmp_path):
    """What an interrupted write leaves behind: right filename, too few bytes."""
    ok, detail = sos.verify_weights(make_checkpoint(tmp_path, 89, truncate=True))
    assert not ok
    assert "truncated" in detail


def test_missing_index_is_rejected(tmp_path):
    ok, detail = sos.verify_weights(make_checkpoint(tmp_path, 89, no_index=True))
    assert not ok
    assert "model.safetensors.index.json" in detail


def test_missing_config_is_rejected(tmp_path):
    ok, detail = sos.verify_weights(make_checkpoint(tmp_path, 89, no_config=True))
    assert not ok
    assert "config.json" in detail


def test_index_without_total_size_still_passes(tmp_path):
    """Older index files omit total_size; shard presence is then all we can confirm."""
    ckpt = make_checkpoint(tmp_path, 89)
    index = json.loads((ckpt / "model.safetensors.index.json").read_text())
    del index["metadata"]
    (ckpt / "model.safetensors.index.json").write_text(json.dumps(index))
    ok, detail = sos.verify_weights(ckpt)
    assert ok
    assert "no total_size" in detail


# --------------------------------------------------------------------------- #
# the strip itself
# --------------------------------------------------------------------------- #
def _run(tmp_path, *args):
    argv = sys.argv
    sys.argv = ["strip_optimizer_state.py", str(tmp_path), *args]
    try:
        return sos.main()
    finally:
        sys.argv = argv


def test_dry_run_deletes_nothing(tmp_path, capsys):
    for step in (89, 100, 120):
        make_checkpoint(tmp_path, step)
    assert _run(tmp_path) == 0
    capsys.readouterr()
    assert (tmp_path / "checkpoint-89" / "global_step89").is_dir()
    assert (tmp_path / "checkpoint-100" / "global_step100").is_dir()


def test_execute_keeps_newest_two_and_strips_the_rest(tmp_path, capsys):
    for step in (89, 100, 120, 140):
        make_checkpoint(tmp_path, step)
    assert _run(tmp_path, "--execute") == 0
    capsys.readouterr()
    # stripped
    assert not (tmp_path / "checkpoint-89" / "global_step89").exists()
    assert not (tmp_path / "checkpoint-100" / "global_step100").exists()
    # kept resumable
    assert (tmp_path / "checkpoint-120" / "global_step120").is_dir()
    assert (tmp_path / "checkpoint-140" / "global_step140").is_dir()
    # weights survive everywhere
    for step in (89, 100, 120, 140):
        for shard in SHARDS:
            assert (tmp_path / f"checkpoint-{step}" / shard).is_file()


def test_stale_latest_pointer_is_removed(tmp_path, capsys):
    """`latest` names a global_step dir that no longer exists -- leaving it makes a
    stripped checkpoint look resumable and fail confusingly if tried."""
    for step in (89, 100, 120):
        make_checkpoint(tmp_path, step)
    _run(tmp_path, "--execute")
    capsys.readouterr()
    assert not (tmp_path / "checkpoint-89" / "latest").exists()
    assert (tmp_path / "checkpoint-120" / "latest").is_file()


def test_damaged_checkpoint_is_never_stripped(tmp_path, capsys):
    """The whole point: a checkpoint that fails verification keeps its optimizer state,
    because zero_to_fp32.py can rebuild weights from it."""
    make_checkpoint(tmp_path, 89, truncate=True)
    make_checkpoint(tmp_path, 100)
    make_checkpoint(tmp_path, 120)
    make_checkpoint(tmp_path, 140)
    _run(tmp_path, "--execute")
    out = capsys.readouterr().out
    assert (tmp_path / "checkpoint-89" / "global_step89").is_dir(), \
        "damaged checkpoint lost its only recoverable copy"
    assert "SKIPPED" in out
    assert not (tmp_path / "checkpoint-100" / "global_step100").exists()


def test_keep_must_be_at_least_one(tmp_path):
    make_checkpoint(tmp_path, 89)
    assert _run(tmp_path, "--keep", "0") == 1


def test_rerun_is_a_noop(tmp_path, capsys):
    for step in (89, 100, 120):
        make_checkpoint(tmp_path, step)
    _run(tmp_path, "--execute")
    capsys.readouterr()
    assert _run(tmp_path, "--execute") == 0
    assert "already stripped" in capsys.readouterr().out


def test_no_checkpoints_is_handled(tmp_path, capsys):
    assert _run(tmp_path) == 0
    assert "nothing to do" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# rename_store_arm — arm-name ownership
# --------------------------------------------------------------------------- #
# Arm names NEST: `RLCR-` prefixes `RLCR-acc-*`, `RLCR-acc-s089-*` and
# `RLCR-brier-s020-*`. An earlier `startswith(f"{arm}-")` meant `--drop RLCR` claimed
# nearly every column in the store. These pin the ownership rule.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rename_store_arm as rsa  # noqa: E402

NESTED_ARMS = ["Base", "RLCR", "RLCR-acc", "RLCR-acc-s089", "RLCR-brier-s020"]
ARM_SUFFIXES = ["output_0", "beliefs", "evals", "c_lengths", "belief_parse_adherence"]
NESTED_COLUMNS = ["answer"] + [f"{a}-{s}" for a in NESTED_ARMS for s in ARM_SUFFIXES]


def test_known_arms_recovers_every_arm():
    assert rsa.known_arms(NESTED_COLUMNS) == sorted(NESTED_ARMS)


@pytest.mark.parametrize("arm", NESTED_ARMS)
def test_each_arm_owns_exactly_its_own_columns(arm):
    """The regression: `RLCR` must own 5 columns, not the 20 its prefix matches."""
    owned = rsa.arm_columns(NESTED_COLUMNS, arm)
    assert len(owned) == len(ARM_SUFFIXES), f"{arm} claimed {owned}"
    assert all(c.startswith(f"{arm}-") for c in owned)


def test_ownership_partitions_the_columns():
    """No column owned twice, and every arm column owned once."""
    seen = [c for arm in NESTED_ARMS for c in rsa.arm_columns(NESTED_COLUMNS, arm)]
    assert len(seen) == len(set(seen)), "a column was claimed by two arms"
    assert set(seen) == set(NESTED_COLUMNS) - {"answer"}


def test_shorter_arm_does_not_claim_a_longer_ones_columns():
    assert "RLCR-acc-s089-beliefs" not in rsa.arm_columns(NESTED_COLUMNS, "RLCR")
    assert "RLCR-acc-s089-beliefs" not in rsa.arm_columns(NESTED_COLUMNS, "RLCR-acc")
    assert "RLCR-acc-s089-beliefs" in rsa.arm_columns(NESTED_COLUMNS, "RLCR-acc-s089")
