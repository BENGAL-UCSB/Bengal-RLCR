"""Strip DeepSpeed optimizer state from old checkpoints *while a run is in flight*.

`scripts/strip_optimizer_state.py` does the same deletion post-hoc, and its header argues
against doing it in-loop. That argument was correct for a 3-epoch run and is not correct
for these. Both claims are worth keeping straight, so here is the whole reasoning.

Why post-hoc stopped being enough
---------------------------------
A checkpoint is ~131 GB, of which ~115 GB is `global_step<N>/`. At `save_steps: 40` and
~121 s/step one lands every ~80 minutes, so an unstripped run grows at **~98 GB/hour**
(~197 GB/h with two runs in flight). Five epochs on BTProp v1 is 1,065 steps -- 27
checkpoints, **3.5 TB per run, 7.1 TB for the pair**. Measured 2026-08-14, the cluster filesystem had
43 TB free and had lost 28 TB to other users in the preceding four days.

Stripping behind the newest two makes the footprint `2*131 + n*16.4` GB, growing at
~12 GB/hour instead of ~98. That is the entire reason this module exists. Running the
post-hoc script "often enough" by hand is the same deletion with a human in the loop as
the scheduler, which is strictly worse.

The three objections in strip_optimizer_state.py, and what answers each
----------------------------------------------------------------------
1. *"eight ranks racing on the same paths"* -- `on_save` fires on every rank.
   `StripOptimizerStateCallback` returns immediately unless
   `state.is_world_process_zero`, so exactly one process ever deletes. Beyond that, the
   only checkpoints touched are strictly older than the newest two, which no rank is
   writing: the save that just completed is the newest, and the one before it is already
   closed.

2. *"a bug that removes the checkpoint preemption recovery depends on"* -- `keep` is
   clamped to a hard floor of 2 (`MIN_KEEP`) and cannot be configured below it. The
   newest two always retain `global_step*/`. That is the same guarantee `--keep 2` gives
   post-hoc, enforced rather than defaulted.

3. *"a mistake costs a six-hour job"* -- `prune()` catches everything and reports; it has
   no raising path, and `on_save` additionally wraps it. A retention failure degrades to
   "disk was not reclaimed", never to a dead run. `verify_weights()` remains a hard
   precondition per checkpoint, so a checkpoint whose shards do not verify keeps its
   optimizer state (which `zero_to_fp32.py` can rebuild weights from).

What is deleted, and what that costs
------------------------------------
Stripping removes `global_step*/` and `latest` -- 114.67 GB of a 131.1 GB checkpoint.
What survives is the 16.4 GB of `.safetensors` plus tokenizer and config, which is exactly
what eval and inference load. A stripped checkpoint is therefore **permanently usable for
inference and permanently unusable for resuming**: `transformers/integrations/deepspeed.py`
globs `global_step*` and raises `ValueError: Can't find a valid checkpoint` when it finds
none. It fails loudly, never silently restarting from scratch.

That is the right trade because resume only ever targets the newest checkpoint. A run
holds two resumable ones at all times, so a preemption landing mid-write still has an
intact fallback.

The optional retention grid -- OFF by default
---------------------------------------------
`retain_every` additionally *deletes* already-stripped checkpoints whose step is off a
grid, for runs where 16.4 GB x n is still too many. It is off unless
`BTPROP_RETAIN_EVERY` is set, because deletion is irreversible where stripping is not:
a stripped checkpoint has lost only the ability to resume, a deleted one is gone. Nothing
in the current 5-epoch plan needs it -- 27 checkpoints at 672 GB per run is affordable --
so it stays available and unused rather than load-bearing on day one.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

# `scripts/` is not a package, so it goes on the path the same way
# `tests/test_strip_optimizer_state.py:19` and `data/creation_scripts/btprop.py:37` do it.
_SCRIPTS = Path(__file__).resolve().parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import strip_optimizer_state as sos  # noqa: E402

logger = logging.getLogger(__name__)

# A preemption can land during a checkpoint write. If only the newest kept its optimizer
# state and that is the damaged one, the run restarts from zero. Two means falling back
# one checkpoint instead. This is a floor, not a default -- see objection 2 above.
MIN_KEEP = 2

RETAIN_EVERY_ENV = "BTPROP_RETAIN_EVERY"


def is_resumable(checkpoint: Path) -> bool:
    """Can DeepSpeed actually resume from this directory?

    Both conditions are load-bearing and are checked in the order transformers hits them:
    `deepspeed_load_checkpoint` globs `global_step*` and raises if the list is empty, then
    `DeepSpeedEngine.load_checkpoint` reads `latest` to learn which tag to load. A
    checkpoint missing either is weights-only.
    """
    return bool(sos.optimizer_dirs(checkpoint)) and (checkpoint / "latest").is_file()


def newest_resumable_checkpoint(output_dir):
    """The newest checkpoint that can actually be resumed from, or None.

    `transformers.trainer_utils.get_last_checkpoint` returns the highest-numbered
    `checkpoint-N` directory without looking inside it, so it happily hands back a
    stripped checkpoint. Resuming from one raises `ValueError: Can't find a valid
    checkpoint` -- *after* the full queue wait, which on this cluster has run to ~36 h for
    an 8-GPU allocation.

    With `keep >= 2` that should never happen. This exists because "should never" is not
    worth a lost allocation, and because it makes the failure legible: the skipped
    checkpoints are named in the log rather than inferred from a stack trace.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return None
    skipped = []
    for step, path in reversed(sos.find_checkpoints(output_dir)):
        if is_resumable(path):
            if skipped:
                logger.warning(
                    "Newest checkpoint(s) %s are weights-only (stripped); resuming from "
                    "checkpoint-%d instead.", ", ".join(skipped), step
                )
            return str(path)
        skipped.append(f"checkpoint-{step}")
    if skipped:
        logger.warning(
            "Found %d checkpoint(s) in %s but none is resumable (all stripped): %s. "
            "Training will start from scratch.",
            len(skipped), output_dir, ", ".join(skipped),
        )
    return None


def _retention_grid_from_env():
    """`BTPROP_RETAIN_EVERY` as a positive int, or None. Never raises."""
    raw = os.environ.get(RETAIN_EVERY_ENV, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer; retention grid disabled.",
                       RETAIN_EVERY_ENV, raw)
        return None
    if value < 1:
        logger.warning("%s=%d must be >= 1; retention grid disabled.",
                       RETAIN_EVERY_ENV, value)
        return None
    return value


def prune(output_dir, keep=MIN_KEEP, retain_every=None, execute=True):
    """Strip optimizer state behind the newest `keep` checkpoints. Never raises.

    Returns a dict with `stripped`, `deleted`, `skipped` (each a list of step numbers, or
    (step, reason) pairs for `skipped`) and `reclaimed_bytes`. `execute=False` reports the
    same plan without touching anything, which is what the tests assert against.

    `keep` is clamped up to MIN_KEEP rather than validated, because a caller passing 1 is
    asking for something this module must not do, and failing the whole retention pass
    over it would leave disk unreclaimed for the rest of the run.
    """
    report = {"stripped": [], "deleted": [], "skipped": [], "reclaimed_bytes": 0}
    try:
        output_dir = Path(output_dir)
        if not output_dir.is_dir():
            return report
        if keep < MIN_KEEP:
            logger.warning("keep=%d is below the floor of %d; using %d.",
                           keep, MIN_KEEP, MIN_KEEP)
            keep = MIN_KEEP

        checkpoints = sos.find_checkpoints(output_dir)
        if len(checkpoints) <= keep:
            return report

        for step, path in checkpoints[:-keep]:
            optimizer = sos.optimizer_dirs(path)
            if optimizer:
                # The optimizer state doubles as a weight backup via zero_to_fp32.py, so
                # never strip a checkpoint whose .safetensors set is not verifiably whole.
                ok, detail = sos.verify_weights(path)
                if not ok:
                    report["skipped"].append((step, detail))
                    logger.warning(
                        "checkpoint-%d failed the weight check (%s); keeping its optimizer "
                        "state so zero_to_fp32.py can still rebuild it.", step, detail)
                    continue
                size = sum(sos.dir_size(p) for p in optimizer)
                if execute:
                    for target in optimizer:
                        shutil.rmtree(target)
                    # `latest` names a global_step dir that no longer exists. Leaving it
                    # makes a stripped checkpoint look resumable and fail confusingly.
                    latest = path / "latest"
                    if latest.is_file():
                        latest.unlink()
                report["stripped"].append(step)
                report["reclaimed_bytes"] += size
                continue

            # Already stripped. Only now is it a candidate for outright deletion, so a
            # checkpoint can never go from resumable to gone in a single pass.
            if retain_every is not None and step % retain_every != 0:
                size = sos.dir_size(path)
                if execute:
                    shutil.rmtree(path)
                report["deleted"].append(step)
                report["reclaimed_bytes"] += size

        if report["stripped"] or report["deleted"]:
            logger.info(
                "Checkpoint retention: stripped %s, deleted %s, reclaimed %.1f GB "
                "(newest %d kept resumable).",
                report["stripped"] or "none", report["deleted"] or "none",
                report["reclaimed_bytes"] / 1e9, keep,
            )
    except Exception as exc:  # noqa: BLE001 -- see objection 3 in the module docstring
        logger.warning("Checkpoint retention failed (%s: %s). Training continues; disk was "
                       "not reclaimed this pass.", type(exc).__name__, exc)
    return report


# --- Trainer integration -----------------------------------------------------
# Imported lazily-ish: transformers is a hard dependency of the runner but not of the
# tests, which exercise `prune()` and `newest_resumable_checkpoint()` directly.

try:
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover - only when transformers is absent
    TrainerCallback = object


class StripOptimizerStateCallback(TrainerCallback):
    """Run `prune()` after each checkpoint save, on rank 0 only.

    `on_save` fires on every rank, which is precisely the race
    `scripts/strip_optimizer_state.py`'s header warns about. The
    `state.is_world_process_zero` guard is what makes exactly one process delete.
    """

    def __init__(self, output_dir, keep=MIN_KEEP, retain_every=None):
        self.output_dir = output_dir
        self.keep = max(keep, MIN_KEEP)
        self.retain_every = retain_every if retain_every is not None else _retention_grid_from_env()
        if self.retain_every is not None:
            logger.info("Checkpoint retention grid active: keeping stripped checkpoints "
                        "only at multiples of %d.", self.retain_every)

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control
        prune(self.output_dir, keep=self.keep, retain_every=self.retain_every)
        return control
