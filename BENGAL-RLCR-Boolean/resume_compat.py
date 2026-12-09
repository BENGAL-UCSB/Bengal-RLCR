#!/usr/bin/env python
"""Make Hugging Face checkpoint resume work under torch's `weights_only` unpickler.

The failure this fixes
----------------------
Resuming `runs/RLCR-boolean-acc-8gpu` from checkpoint-89 killed all 8 ranks ~3 minutes in,
before a single training step (job 777579, 2026-08-10):

    transformers/trainer.py:2491   self._load_rng_state(resume_from_checkpoint)
    transformers/trainer.py:3130   checkpoint_rng_state = torch.load(rng_file, weights_only=True)
    _pickle.UnpicklingError: Weights only load failed
    WeightsUnpickler error: Unsupported global: GLOBAL numpy.core.multiarray._reconstruct
      was not an allowed global by default

`transformers` 4.51.3 hardcodes `weights_only=True` there, so this cannot be fixed by
changing a torch default. Each checkpoint holds one `rng_state_<rank>.pth` per rank, and
each contains numpy's random state -- a `numpy.ndarray` whose unpickling needs
`numpy.core.multiarray._reconstruct`, which torch's safe allowlist excludes.

Why this was never hit before
-----------------------------
The resume path had never actually run. Run 2 (job 670515) shows run time 11,316 s
against turnaround 142,552 s and left a single log file: it waited ~36 h in the queue,
then ran straight through to completion. It was never preempted, so it never resumed.
The bug has been latent since the project started.

Why the quick workaround is a trap
----------------------------------
Moving the `rng_state_*.pth` files aside makes `_load_rng_state` log a warning and return
(trainer.py checks `os.path.isfile` first). That gets one resume through -- but the run
then writes *fresh* rng_state files into every checkpoint it saves, so the next preemption
fails identically. On a preemptable queue that is a run that can never finish.

The fix
-------
Allowlist the numpy objects an rng_state file legitimately contains. This keeps
`weights_only=True` in force, so the unpickler still refuses everything else -- it is not
the same as trusting the file wholesale.

Why this lives at the repo root and not in scripts/
---------------------------------------------------
It started in `scripts/`, imported as `scripts.resume_compat`. That failed on the cluster
with `ModuleNotFoundError: No module named 'scripts.resume_compat'` even though the file was
present, because `scripts/` has no `__init__.py` and is therefore only a *namespace* package
-- and namespace packages lose to any regular package of the same name found anywhere on
`sys.path`. It resolved on a Mac and not on the cluster, which is the worst kind of
difference. Modules that `rl_runner_boolean.py` imports belong at the root alongside
`arguments.py` and `reward_fns_boolean.py`, where plain top-level imports already work.

Usage
-----
    # verify against a real checkpoint (seconds, no GPU) -- run this before submitting
    python resume_compat.py runs/RLCR-boolean-acc-8gpu/checkpoint-89

    # from code, before trainer.train()
    from resume_compat import enable_rng_state_load
    enable_rng_state_load()

If `verify` still reports a blocked global after this, add it to `_NUMPY_GLOBAL_NAMES`
below -- the allowlist is per-type, so an unlisted one fails the next load. The names are
resolved defensively because numpy 2.x moved `numpy.core` to `numpy._core`; the cluster
pins numpy 1.26.4, but this should not silently break on an upgrade.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

# (module, attribute) pairs. Several module paths are tried per attribute so the same list
# works across the numpy 1.x -> 2.x rename.
_NUMPY_GLOBAL_NAMES = [
    (("numpy.core.multiarray", "numpy._core.multiarray"), "_reconstruct"),
    (("numpy.core.multiarray", "numpy._core.multiarray"), "scalar"),
    (("numpy",), "ndarray"),
    (("numpy",), "dtype"),
    # Concrete scalar types that appear inside a Mersenne Twister state.
    (("numpy",), "uint32"),
    (("numpy",), "int64"),
    (("numpy",), "float64"),
    # numpy >= 2 pickles dtypes as these classes rather than via numpy.dtype.
    (("numpy.dtypes",), "UInt32DType"),
    (("numpy.dtypes",), "Int64DType"),
    (("numpy.dtypes",), "Float64DType"),
]


def _resolve() -> list:
    """Collect whichever allowlist entries exist in the installed numpy."""
    resolved = []
    for module_paths, attribute in _NUMPY_GLOBAL_NAMES:
        for module_path in module_paths:
            try:
                module = importlib.import_module(module_path)
            except ImportError:
                continue
            target = getattr(module, attribute, None)
            if target is not None:
                resolved.append(target)
                break
    return resolved


def enable_rng_state_load() -> list[str]:
    """Allowlist numpy's RNG-state types for torch's weights_only unpickler.

    Safe to call more than once; torch de-duplicates. Returns the names added, for
    logging. A no-op on torch builds without `add_safe_globals` (pre-2.4), where
    `weights_only=True` did not yet exist as a default and the problem cannot arise.
    """
    import torch.serialization

    adder = getattr(torch.serialization, "add_safe_globals", None)
    if adder is None:
        return []
    resolved = _resolve()
    adder(resolved)
    return [f"{getattr(t, '__module__', '?')}.{getattr(t, '__name__', t)}" for t in resolved]


def verify(checkpoint_dir: Path) -> list[tuple[Path, bool, str]]:
    """Try loading every pickled file a resume reads. Returns (path, ok, error).

    Checks all `.pth`/`.pt` files in the checkpoint root rather than just rng_state, so
    scheduler.pt is covered too without depending on which `weights_only` value the
    installed transformers passes for each one.
    """
    import torch

    results = []
    targets = sorted(
        p for p in checkpoint_dir.iterdir()
        if p.is_file() and p.suffix in (".pth", ".pt")
    )
    for path in targets:
        try:
            torch.load(path, map_location="cpu", weights_only=True)
            results.append((path, True, ""))
        except Exception as exc:  # noqa: BLE001 -- reporting, not handling
            first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            results.append((path, False, first_line))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path,
                        help="a checkpoint-N directory to verify")
    args = parser.parse_args()

    if not args.checkpoint.is_dir():
        print(f"FATAL: {args.checkpoint} is not a directory.", file=sys.stderr)
        return 1

    import torch
    print(f"torch {torch.__version__}")
    import numpy
    print(f"numpy {numpy.__version__}")

    print("\n--- BEFORE (reproduces the failure) ---")
    before = verify(args.checkpoint)
    if not before:
        print(f"  no .pth/.pt files in {args.checkpoint} -- wrong directory?")
        return 1
    for path, ok, error in before:
        print(f"  {'OK  ' if ok else 'FAIL'} {path.name}"
              + (f"  <- {error[:110]}" if error else ""))

    added = enable_rng_state_load()
    print(f"\n--- allowlisted {len(added)} type(s) ---")
    for name in added:
        print(f"  {name}")

    print("\n--- AFTER ---")
    after = verify(args.checkpoint)
    for path, ok, error in after:
        print(f"  {'OK  ' if ok else 'FAIL'} {path.name}"
              + (f"  <- {error[:110]}" if error else ""))

    failed = [p.name for p, ok, _ in after if not ok]
    if failed:
        print(f"\nSTILL FAILING: {failed}", file=sys.stderr)
        print("Add the blocked global named in the error to _NUMPY_GLOBAL_NAMES and re-run.",
              file=sys.stderr)
        return 1

    fixed = sum(1 for (_, was_ok, _), (_, now_ok, _) in zip(before, after)
                if not was_ok and now_ok)
    print(f"\nPASS -- all {len(after)} file(s) load; {fixed} were failing before.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
