"""Pin the safety behaviour of `checkpoint_retention.py`.

This module deletes ~115 GB per checkpoint from inside a live training loop, which is
exactly what `scripts/strip_optimizer_state.py`'s header argued against. Three properties
are what make it acceptable, and each has tests here:

  * only rank 0 ever deletes            -- eight ranks racing on the same paths
  * the newest two stay resumable       -- never destroy preemption recovery
  * nothing it does can raise           -- a retention bug must not kill a 36-hour job

Plus the corollary the runner depends on: `newest_resumable_checkpoint` must skip
weights-only directories, because `get_last_checkpoint` does not and resuming from one
fails only after the queue wait.

Everything runs on tiny fake checkpoints; no real weights, no GPU, no transformers.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import checkpoint_retention as cr  # noqa: E402

SHARDS = [f"model-0000{i}-of-00004.safetensors" for i in range(1, 5)]
SHARD_BYTES = 4096


def make_checkpoint(root, step, *, truncate=False, optimizer=True):
    """A minimal checkpoint directory; `optimizer=False` makes it already-stripped."""
    ckpt = root / f"checkpoint-{step}"
    ckpt.mkdir(parents=True)
    if optimizer:
        (ckpt / f"global_step{step}").mkdir()
        (ckpt / f"global_step{step}" / "state.pt").write_bytes(b"\0" * 40960)
        (ckpt / "latest").write_text(f"global_step{step}")
    (ckpt / "config.json").write_text("{}")
    for i, shard in enumerate(SHARDS):
        size = SHARD_BYTES // 2 if (truncate and i == 0) else SHARD_BYTES
        (ckpt / shard).write_bytes(b"\0" * size)
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": SHARD_BYTES * len(SHARDS)},
        "weight_map": {f"layer.{i}.weight": SHARDS[i % 4] for i in range(20)},
    }))
    return ckpt


def steps_with_optimizer(root):
    return sorted(step for step, path in cr.sos.find_checkpoints(root)
                  if (path / f"global_step{step}").is_dir())


# --------------------------------------------------------------------------- #
# the newest two stay resumable
# --------------------------------------------------------------------------- #
def test_newest_two_keep_optimizer_state(tmp_path):
    for step in (40, 80, 120, 160):
        make_checkpoint(tmp_path, step)
    cr.prune(tmp_path)
    assert steps_with_optimizer(tmp_path) == [120, 160]


def test_weights_survive_every_strip(tmp_path):
    for step in (40, 80, 120, 160):
        make_checkpoint(tmp_path, step)
    cr.prune(tmp_path)
    for step in (40, 80, 120, 160):
        for shard in SHARDS:
            assert (tmp_path / f"checkpoint-{step}" / shard).is_file()
        assert (tmp_path / f"checkpoint-{step}" / "config.json").is_file()


def test_stale_latest_pointer_is_removed(tmp_path):
    """Leaving `latest` behind makes a stripped checkpoint look resumable."""
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)
    cr.prune(tmp_path)
    assert not (tmp_path / "checkpoint-40" / "latest").exists()
    assert (tmp_path / "checkpoint-120" / "latest").is_file()


def test_keep_below_the_floor_is_clamped_not_honoured(tmp_path):
    """keep=1 is a caller asking for something that breaks preemption recovery."""
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)
    cr.prune(tmp_path, keep=1)
    assert steps_with_optimizer(tmp_path) == [80, 120]


def test_fewer_checkpoints_than_keep_is_a_noop(tmp_path):
    make_checkpoint(tmp_path, 40)
    make_checkpoint(tmp_path, 80)
    report = cr.prune(tmp_path)
    assert report["stripped"] == []
    assert steps_with_optimizer(tmp_path) == [40, 80]


def test_damaged_checkpoint_is_never_stripped(tmp_path):
    """Optimizer state doubles as a weight backup via zero_to_fp32.py, so a checkpoint
    whose shards do not verify must keep it."""
    make_checkpoint(tmp_path, 40, truncate=True)
    for step in (80, 120, 160):
        make_checkpoint(tmp_path, step)
    report = cr.prune(tmp_path)
    assert (tmp_path / "checkpoint-40" / "global_step40").is_dir()
    assert [step for step, _ in report["skipped"]] == [40]
    assert report["stripped"] == [80]


def test_rerun_is_a_noop(tmp_path):
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)
    cr.prune(tmp_path)
    assert cr.prune(tmp_path)["stripped"] == []


def test_dry_run_touches_nothing(tmp_path):
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)
    report = cr.prune(tmp_path, execute=False)
    assert report["stripped"] == [40]
    assert steps_with_optimizer(tmp_path) == [40, 80, 120]


# --------------------------------------------------------------------------- #
# nothing it does can raise
# --------------------------------------------------------------------------- #
def test_missing_output_dir_does_not_raise(tmp_path):
    assert cr.prune(tmp_path / "does-not-exist")["stripped"] == []


def test_internal_failure_is_swallowed(tmp_path, monkeypatch):
    """A retention bug degrades to unreclaimed disk, never to a dead run."""
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)

    def boom(*_args, **_kwargs):
        raise OSError("simulated filesystem failure")

    monkeypatch.setattr(cr.sos, "verify_weights", boom)
    report = cr.prune(tmp_path)
    assert report["stripped"] == []
    assert steps_with_optimizer(tmp_path) == [40, 80, 120]


# --------------------------------------------------------------------------- #
# the optional retention grid -- off unless asked for
# --------------------------------------------------------------------------- #
def test_no_grid_means_nothing_is_ever_deleted(tmp_path):
    for step in (40, 80, 120, 160, 200):
        make_checkpoint(tmp_path, step)
    cr.prune(tmp_path)
    cr.prune(tmp_path)
    assert [step for step, _ in cr.sos.find_checkpoints(tmp_path)] == [40, 80, 120, 160, 200]


def test_grid_deletes_only_off_grid_stripped_checkpoints(tmp_path):
    for step in (40, 80, 120, 160, 200):
        make_checkpoint(tmp_path, step)
    cr.prune(tmp_path, retain_every=80)          # strips 40, 80, 120
    cr.prune(tmp_path, retain_every=80)          # now they are deletable
    remaining = [step for step, _ in cr.sos.find_checkpoints(tmp_path)]
    assert remaining == [80, 160, 200]           # 40 and 120 are off the grid of 80


def test_grid_never_deletes_a_resumable_checkpoint_in_one_pass(tmp_path):
    """A checkpoint must be stripped first and only become deletable on a later pass, so
    it can never go from resumable to gone in a single call."""
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)
    report = cr.prune(tmp_path, retain_every=80)
    assert report["stripped"] == [40]
    assert report["deleted"] == []
    assert (tmp_path / "checkpoint-40").is_dir()


def test_grid_never_deletes_the_newest_two(tmp_path):
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step, optimizer=False)
    cr.prune(tmp_path, retain_every=1000)   # every step is off this grid
    remaining = [step for step, _ in cr.sos.find_checkpoints(tmp_path)]
    assert remaining == [80, 120]


@pytest.mark.parametrize("raw,expected", [
    ("", None), ("   ", None), ("not-an-int", None), ("0", None), ("-5", None),
    ("60", 60), (" 60 ", 60),
])
def test_retention_grid_env_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv(cr.RETAIN_EVERY_ENV, raw)
    assert cr._retention_grid_from_env() == expected


def test_retention_grid_absent_env_is_off(monkeypatch):
    monkeypatch.delenv(cr.RETAIN_EVERY_ENV, raising=False)
    assert cr._retention_grid_from_env() is None


# --------------------------------------------------------------------------- #
# resumability detection -- what the runner picks to resume from
# --------------------------------------------------------------------------- #
def test_is_resumable_needs_both_global_step_and_latest(tmp_path):
    full = make_checkpoint(tmp_path, 40)
    assert cr.is_resumable(full)

    (full / "latest").unlink()
    assert not cr.is_resumable(full), "DeepSpeed reads `latest` to find the tag"

    stripped = make_checkpoint(tmp_path, 80, optimizer=False)
    assert not cr.is_resumable(stripped)


def test_newest_resumable_skips_stripped_checkpoints(tmp_path):
    make_checkpoint(tmp_path, 40)
    make_checkpoint(tmp_path, 80, optimizer=False)
    make_checkpoint(tmp_path, 120, optimizer=False)
    assert cr.newest_resumable_checkpoint(tmp_path) == str(tmp_path / "checkpoint-40")


def test_newest_resumable_prefers_the_highest_step(tmp_path):
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)
    assert cr.newest_resumable_checkpoint(tmp_path) == str(tmp_path / "checkpoint-120")


def test_newest_resumable_is_none_when_all_stripped(tmp_path):
    """Must be None, not a stripped path: returning one makes the run die inside
    deepspeed_load_checkpoint after the full queue wait."""
    for step in (40, 80):
        make_checkpoint(tmp_path, step, optimizer=False)
    assert cr.newest_resumable_checkpoint(tmp_path) is None


def test_newest_resumable_handles_an_empty_or_missing_dir(tmp_path):
    assert cr.newest_resumable_checkpoint(tmp_path) is None
    assert cr.newest_resumable_checkpoint(tmp_path / "nope") is None


def test_retention_leaves_something_resumable_behind(tmp_path):
    """The invariant tying the two halves together: after any prune, the runner can still
    find a checkpoint to resume from."""
    for step in (40, 80, 120, 160):
        make_checkpoint(tmp_path, step)
    cr.prune(tmp_path)
    assert cr.newest_resumable_checkpoint(tmp_path) == str(tmp_path / "checkpoint-160")


# --------------------------------------------------------------------------- #
# the callback -- rank guard and error containment
# --------------------------------------------------------------------------- #
class _State:
    def __init__(self, is_zero):
        self.is_world_process_zero = is_zero


def test_callback_only_deletes_on_rank_zero(tmp_path):
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)
    callback = cr.StripOptimizerStateCallback(tmp_path)

    callback.on_save(None, _State(False), None)
    assert steps_with_optimizer(tmp_path) == [40, 80, 120], "a non-zero rank deleted"

    callback.on_save(None, _State(True), None)
    assert steps_with_optimizer(tmp_path) == [80, 120]


def test_callback_returns_control_unchanged(tmp_path):
    sentinel = object()
    callback = cr.StripOptimizerStateCallback(tmp_path)
    assert callback.on_save(None, _State(False), sentinel) is sentinel
    assert callback.on_save(None, _State(True), sentinel) is sentinel


def test_callback_clamps_keep_to_the_floor(tmp_path):
    assert cr.StripOptimizerStateCallback(tmp_path, keep=1).keep == cr.MIN_KEEP


def test_a_whole_run_keeps_the_footprint_flat(tmp_path):
    """The production scenario, end to end: 1,065 steps at save_steps 40.

    This is the claim the configs and submit scripts make -- that a five-epoch run costs
    ~672 GB rather than ~3.5 TB, because the number of checkpoints holding optimizer state
    stays at 2 no matter how long the run gets. Asserted after EVERY save, not just at the
    end, since the failure mode that matters is transient growth mid-run.
    """
    callback = cr.StripOptimizerStateCallback(tmp_path)
    saves = list(range(40, 1041, 40)) + [1065]
    assert len(saves) == 27, "the checkpoint count the configs quote"

    for step in saves:
        make_checkpoint(tmp_path, step)              # the trainer writes it
        callback.on_save(None, _State(True), None)   # then on_save fires

        with_optimizer = steps_with_optimizer(tmp_path)
        assert len(with_optimizer) <= cr.MIN_KEEP, f"after step {step}: {with_optimizer}"
        assert cr.newest_resumable_checkpoint(tmp_path) == str(tmp_path / f"checkpoint-{step}")

    assert steps_with_optimizer(tmp_path) == [1040, 1065]
    # Every checkpoint is still on disk and still loadable for eval -- that is what
    # separates stripping from save_total_limit, which would have deleted 25 of these.
    assert len(cr.sos.find_checkpoints(tmp_path)) == 27
    for step in saves:
        for shard in SHARDS:
            assert (tmp_path / f"checkpoint-{step}" / shard).is_file()


def test_callback_does_not_propagate_failures(tmp_path, monkeypatch):
    for step in (40, 80, 120):
        make_checkpoint(tmp_path, step)
    monkeypatch.setattr(cr.sos, "find_checkpoints",
                        lambda *_: (_ for _ in ()).throw(OSError("boom")))
    callback = cr.StripOptimizerStateCallback(tmp_path)
    callback.on_save(None, _State(True), None)   # must not raise
