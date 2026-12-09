#!/usr/bin/env python
"""Rename an arm's columns in an eval generation store.

Why this exists
---------------
On 2026-08-13 `make_checkpoint_eval_configs.py` had `ARM_PREFIX` hardcoded to `RLCR-acc`.
It was then reused for the control run, so the control's checkpoints were named
`RLCR-acc-s020`, `s040`, `s060` -- the accuracy arm's namespace. The eval generated them
from the CORRECT weights (`runs/RLCR-boolean-3ep/checkpoint-20` etc.) before being killed,
so the generations are valid control-run outputs carrying the wrong label.

Renaming is therefore the right repair, not deletion: it fixes the label and keeps the
GPU time. Deleting them would have thrown away ~15 minutes of generation, and restoring
the pre-eval backup would have thrown away run 2's 11 checkpoint arms -- 2-4 GPU hours.

An arm occupies several columns (`<arm>-output_0`, `-evals`, `-c_lengths`, `-beliefs`,
`-belief_parse_adherence`). This finds every column with the `<arm>-` prefix rather than
hardcoding that list, so it keeps working if the verifier gains a column.

Usage
-----
    # show the plan, touch nothing (default)
    python scripts/rename_store_arm.py eval_outputs/Boolean-models/test \\
        --from RLCR-acc-s020 --to RLCR-brier-s020

    # several at once
    python scripts/rename_store_arm.py eval_outputs/Boolean-models/test \\
        --from RLCR-acc-s020 RLCR-acc-s040 RLCR-acc-s060 \\
        --to   RLCR-brier-s020 RLCR-brier-s040 RLCR-brier-s060 --execute

After renaming, delete the stale `results/Boolean-models/<split>-s<step>/metrics.json`
directories -- their contents still key on the old arm name.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def known_arms(columns: list[str]) -> list[str]:
    """Every arm present in the store, from its `-beliefs` column."""
    return sorted(c[: -len("-beliefs")] for c in columns if c.endswith("-beliefs"))


def arm_columns(columns: list[str], arm: str) -> list[str]:
    """Every column belonging to one arm, and NO others.

    A plain `startswith(f"{arm}-")` is wrong and was dangerous: arm names nest, so `RLCR-`
    also prefixes `RLCR-acc-*`, `RLCR-acc-s089-*` and `RLCR-brier-s020-*`. `--drop RLCR`
    under that rule would have removed nearly every column in the store.

    So each column is resolved to the LONGEST known arm name that prefixes it, and only
    columns owned by exactly `arm` are returned. `RLCR-acc-s089-beliefs` resolves to
    `RLCR-acc-s089`, never to `RLCR-acc` or `RLCR`.
    """
    arms = known_arms(columns)
    owned = []
    for column in columns:
        candidates = [a for a in arms if column.startswith(f"{a}-")]
        if candidates and max(candidates, key=len) == arm:
            owned.append(column)
    return owned


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", type=Path, help="an eval_outputs/<report> directory")
    parser.add_argument("--from", dest="old", nargs="+", default=[],
                        help="arm name(s) to rename")
    parser.add_argument("--to", dest="new", nargs="+", default=[],
                        help="new arm name(s), in the same order")
    parser.add_argument("--drop", dest="drop", nargs="+", default=[],
                        help="arm name(s) to remove entirely, with all their columns")
    parser.add_argument("--execute", action="store_true",
                        help="actually rewrite the store; without this only the plan prints")
    args = parser.parse_args()

    if len(args.old) != len(args.new):
        print(f"FATAL: {len(args.old)} --from name(s) but {len(args.new)} --to name(s).",
              file=sys.stderr)
        return 1
    if not args.old and not args.drop:
        print("FATAL: nothing to do -- pass --from/--to and/or --drop.", file=sys.stderr)
        return 1
    overlap = set(args.old) & set(args.drop)
    if overlap:
        print(f"FATAL: {sorted(overlap)} appear in both --from and --drop.", file=sys.stderr)
        return 1
    if not args.store.is_dir():
        print(f"FATAL: {args.store} is not a directory.", file=sys.stderr)
        return 1

    from datasets import load_from_disk

    ds = load_from_disk(str(args.store))
    columns = list(ds.column_names)
    print(f"{args.store}: {len(columns)} columns, {len(ds)} rows\n")

    mapping: dict[str, str] = {}
    problems = []
    for old, new in zip(args.old, args.new):
        found = arm_columns(columns, old)
        if not found:
            problems.append(f"{old}: no columns found (already renamed?)")
            continue
        for column in found:
            target = f"{new}-{column[len(old) + 1:]}"
            if target in columns:
                problems.append(f"{column} -> {target}: target already exists")
            mapping[column] = target
        print(f"  {old} -> {new}   ({len(found)} columns)")
        for column in sorted(found):
            print(f"      {column}  ->  {mapping.get(column, '?')}")

    # Drops are irreversible, so they are listed in full and counted separately from
    # renames -- a rename preserves the data under a new label, a drop does not.
    to_drop = []
    for arm in args.drop:
        found = arm_columns(columns, arm)
        if not found:
            problems.append(f"{arm}: no columns found (already dropped?)")
            continue
        to_drop.extend(found)
        print(f"  DROP {arm}   ({len(found)} columns, NOT recoverable from this store)")
        for column in sorted(found):
            print(f"      {column}")

    if problems:
        print(f"\nFATAL: {len(problems)} problem(s):", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    if not mapping and not to_drop:
        print("\nNothing to do.")
        return 0

    verb = "" if args.execute else "would "
    print(f"\n{verb}rename {len(mapping)} column(s), {verb}drop {len(to_drop)} column(s)")
    if not args.execute:
        print("\nDry run -- nothing written. Re-run with --execute to apply.")
        return 0

    renamed = ds.rename_columns(mapping) if mapping else ds
    if to_drop:
        renamed = renamed.remove_columns(to_drop)

    # Write, then swap. The old store is renamed aside rather than deleted first, so an
    # interruption leaves a copy under `.old` instead of leaving nothing -- the same
    # ordering fix applied to evaluation_boolean.save_outputs.
    store = str(args.store).rstrip("/")
    staging, retired = store + ".tmp", store + ".old"
    for path in (staging, retired):
        if Path(path).is_dir():
            shutil.rmtree(path)
    renamed.save_to_disk(staging)
    # Drop the memory map before touching the directory it points at.
    del ds, renamed
    import gc
    gc.collect()
    Path(store).rename(retired)
    Path(staging).rename(store)
    shutil.rmtree(retired)

    check = load_from_disk(store)
    still_old = [c for old in list(args.old) + list(args.drop)
                 for c in arm_columns(list(check.column_names), old)]
    print(f"\nDone. {len(check.column_names)} columns, {len(check)} rows.")
    if still_old:
        print(f"WARNING: names that should be gone are still present: {still_old}",
              file=sys.stderr)
        return 1
    for new in args.new:
        print(f"  {new}: {len(arm_columns(list(check.column_names), new))} columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
