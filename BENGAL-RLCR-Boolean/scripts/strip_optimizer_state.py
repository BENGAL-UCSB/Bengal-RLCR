#!/usr/bin/env python
"""Drop DeepSpeed optimizer state from old checkpoints, keeping the weights.

A finished checkpoint is ~123 GB, and ~107 GB of that is `global_step<N>/` -- DeepSpeed's
fp32 master weights plus Adam's moment estimates, sharded across the ranks. That part is
only ever read to *resume training*, so it is dead weight on every checkpoint except the
newest. The remaining ~16 GB of `.safetensors` is what eval and inference load, and a
stripped checkpoint directory still loads normally.

Hugging Face cannot express this: `save_total_limit` deletes the whole checkpoint
directory, weights included, so there is no "keep the weights, drop the optimizer state"
setting. Hence `save_total_limit: null` during training and this script afterwards.

Measured on runs/RLCR-boolean-acc-8gpu/checkpoint-89 (2026-08-10):

    123 GB total = 107 GB global_step89/ + 16 GB safetensors + a few MB of RNG/scheduler

For an 11-checkpoint run that is ~1.35 TB before and ~390 GB after.

Why `--keep 2` rather than 1
---------------------------
A preemption can land *during* a checkpoint write, leaving a partial one. If only the
newest retains optimizer state and that is the damaged one, the run restarts from
scratch. Keeping two means falling back one checkpoint instead.

There is now ALSO an in-loop version -- checkpoint_retention.py
---------------------------------------------------------------
This header used to argue that stripping belonged post-hoc and not in a callback, on
three grounds: eight ranks racing on the same paths, the risk of deleting what preemption
recovery depends on, and a mistake costing a six-hour job. Those were right for a 3-epoch
run, where the peak was ~1.4 TB and one manual pass at the end cleared it.

They stopped being right at five epochs on BTProp v1. That is 1,065 steps and 27
checkpoints -- ~3.5 TB per run, ~7.1 TB for a pair, accumulating at ~98 GB/hour per run
against 43 TB of free space on a filesystem that lost 28 TB to other users in the four
days to 2026-08-14. Waiting until the end is not an option when the end is 3.5 TB away,
and running this script by hand every few hours is the same deletion with a human as the
scheduler.

`checkpoint_retention.py` answers the three objections rather than dismissing them: it
guards on `state.is_world_process_zero` so exactly one process deletes, it clamps `keep`
to a floor of 2 so the newest two always stay resumable, and `prune()` has no raising
path so a retention failure degrades to unreclaimed disk instead of a dead run. It reuses
`find_checkpoints`, `optimizer_dirs`, `verify_weights` and `dir_size` from this module, so
both paths make the same decision about what is safe to delete.

This script remains the right tool for a finished run, for reclaiming space from an old
run, and for inspecting a plan before committing to it -- its dry-run output is something
the callback has no way to show you.

Usage
-----
    # show the plan, touch nothing (default)
    python scripts/strip_optimizer_state.py runs/RLCR-boolean-acc-8gpu

    # actually delete
    python scripts/strip_optimizer_state.py runs/RLCR-boolean-acc-8gpu --execute

Safe to run at any time: eval only ever reads the weights, which are never touched, and
`--keep 2` leaves preemption recovery intact even mid-run.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
# The weights, and everything eval reads. Never deleted -- listed so the safety check
# below can prove a stripped checkpoint is still loadable.
REQUIRED_AFTER_STRIP = ("config.json", "model.safetensors.index.json")


def find_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """(step, path) for every checkpoint-N directory, oldest first."""
    found = []
    for path in output_dir.iterdir():
        if not path.is_dir():
            continue
        match = CHECKPOINT_RE.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def optimizer_dirs(checkpoint: Path) -> list[Path]:
    """The `global_step<N>/` directories inside one checkpoint."""
    return sorted(p for p in checkpoint.glob("global_step*") if p.is_dir())


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def verify_weights(checkpoint: Path) -> tuple[bool, str]:
    """Is this checkpoint's weight set complete enough to survive losing the optimizer?

    This is a HARD PRECONDITION for stripping, not a nicety. Every checkpoint ships
    `zero_to_fp32.py`, which reconstructs the model weights from the DeepSpeed optimizer
    shards -- so `global_step*/` is effectively a second copy of the weights. Deleting it
    while the .safetensors set is incomplete turns a recoverable checkpoint into a lost
    one, and the loss is silent until something tries to load it weeks later.

    Checks, in order of what would actually go wrong:
      * the index exists and parses            -- without it nothing can be loaded
      * every shard the index names is present -- a missing shard means missing layers
      * measured bytes match the index total   -- catches a truncated write, which is
                                                  what an interrupted save leaves behind
    """
    index_path = checkpoint / "model.safetensors.index.json"
    for required in REQUIRED_AFTER_STRIP:
        if not (checkpoint / required).is_file():
            return False, f"missing {required}"

    try:
        index = json.loads(index_path.read_text())
    except (OSError, ValueError) as exc:
        return False, f"unreadable index: {exc}"

    weight_map = index.get("weight_map")
    if not weight_map:
        return False, "index has no weight_map"

    shards = sorted(set(weight_map.values()))
    measured = 0
    for shard in shards:
        shard_path = checkpoint / shard
        if not shard_path.is_file():
            return False, f"index names {shard} but it is not on disk"
        measured += shard_path.stat().st_size

    expected = index.get("metadata", {}).get("total_size")
    if expected is None:
        # Older index files omit it. Shard presence is then all we can confirm.
        return True, f"{len(shards)} shards present ({measured / 1e9:.1f} GB), no total_size to check"

    # safetensors adds a small JSON header per shard, so measured is slightly ABOVE the
    # tensor bytes. Under-shooting means truncation; a modest overshoot is normal.
    if measured < expected:
        return False, (f"truncated: {measured / 1e9:.2f} GB on disk vs "
                       f"{expected / 1e9:.2f} GB in the index")
    overhead = measured - expected
    if overhead > 0.01 * expected:
        return False, (f"size mismatch: {measured / 1e9:.2f} GB on disk vs "
                       f"{expected / 1e9:.2f} GB in the index")
    return True, (f"{len(shards)} shards, {len(weight_map)} tensors, "
                  f"{measured / 1e9:.1f} GB, matches index")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path, help="a training run's output_dir")
    parser.add_argument("--keep", type=int, default=2, metavar="N",
                        help="leave the newest N checkpoints fully resumable (default 2)")
    parser.add_argument("--execute", action="store_true",
                        help="actually delete; without this the plan is only printed")
    args = parser.parse_args()

    if args.keep < 1:
        print("FATAL: --keep must be at least 1, or nothing can be resumed.",
              file=sys.stderr)
        return 1
    if not args.output_dir.is_dir():
        print(f"FATAL: {args.output_dir} is not a directory.", file=sys.stderr)
        return 1

    checkpoints = find_checkpoints(args.output_dir)
    if not checkpoints:
        print(f"No checkpoint-N directories in {args.output_dir}; nothing to do.")
        return 0

    keep = checkpoints[-args.keep:]
    strip = checkpoints[:-args.keep]

    print(f"{args.output_dir}: {len(checkpoints)} checkpoint(s) "
          f"(steps {checkpoints[0][0]}..{checkpoints[-1][0]})\n")
    print(f"KEEPING FULL (resumable) -- newest {len(keep)}:")
    for step, path in keep:
        opt = optimizer_dirs(path)
        note = ", ".join(p.name for p in opt) if opt else "already stripped"
        print(f"  checkpoint-{step:<6} {note}")

    if not strip:
        print(f"\nNothing older than the newest {args.keep}; nothing to strip.")
        return 0

    print(f"\n{'STRIPPING' if args.execute else 'WOULD STRIP'} "
          f"(weights kept, optimizer state removed):")
    total = 0
    planned = []
    skipped = []
    for step, path in strip:
        opt = optimizer_dirs(path)
        if not opt:
            print(f"  checkpoint-{step:<6} already stripped, skipping")
            continue
        # Refuse to strip a checkpoint whose weights are not verifiably complete. The
        # optimizer state doubles as a weight backup via zero_to_fp32.py, so deleting it
        # over a truncated .safetensors set destroys the only good copy.
        ok, detail = verify_weights(path)
        if not ok:
            skipped.append((step, detail))
            print(f"  checkpoint-{step:<6} SKIPPED -- {detail}")
            continue
        size = sum(dir_size(p) for p in opt)
        total += size
        planned.append((step, path, opt, size))
        print(f"  checkpoint-{step:<6} -{size / 1e9:8.1f} GB   keeps {detail}")

    print(f"\n{'reclaimed' if args.execute else 'would reclaim'}: "
          f"{total / 1e12:.2f} TB ({total / 1e9:.0f} GB)")

    if skipped:
        print(f"\nWARNING: {len(skipped)} checkpoint(s) failed the weight check and were "
              f"left untouched:")
        for step, detail in skipped:
            print(f"  checkpoint-{step}: {detail}")
        print("Investigate before trusting those for eval -- a checkpoint that cannot pass")
        print("this check probably cannot be loaded either. Their optimizer state is still")
        print("present, so zero_to_fp32.py can rebuild the weights if needed.")

    if not args.execute:
        print("\nDry run -- nothing deleted. Re-run with --execute to apply.")
        return 0

    for step, path, opt, size in planned:
        for target in opt:
            shutil.rmtree(target)
        # `latest` names the global_step dir that no longer exists; leaving it behind
        # makes a stripped checkpoint look resumable and fail confusingly if tried.
        latest = path / "latest"
        if latest.is_file():
            latest.unlink()
        print(f"  stripped checkpoint-{step} (-{size / 1e9:.1f} GB)")

    print(f"\nDone. Reclaimed {total / 1e12:.2f} TB.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
