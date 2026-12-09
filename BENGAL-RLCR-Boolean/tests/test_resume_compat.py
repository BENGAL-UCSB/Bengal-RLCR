"""Pin the allowlist resolution that makes checkpoint resume work.

Job 777579 died ~3 minutes into a resume, on all 8 ranks, before any training step:
`transformers/trainer.py:3130` hardcodes `torch.load(rng_file, weights_only=True)`, and
the rng_state files hold numpy's random state, whose array reconstructor is not on
torch's safe allowlist.

These tests cover the part that is testable without torch (absent on the Mac): that the
numpy globals resolve on the installed numpy, across the 1.x -> 2.x module rename. The
cluster pins numpy 1.26.4 and exposes `numpy.core.multiarray`; numpy 2.x renamed it to
`numpy._core.multiarray`. A resolver that silently returned nothing would reintroduce the
crash, so the assertions below are about *not silently finding nothing*.

End-to-end verification against real checkpoint files needs torch, and is what
`python resume_compat.py <checkpoint>` does -- wired into the submit script's
preflight so it runs before every resume.
"""

import importlib
import sys

import pytest

numpy = pytest.importorskip("numpy", reason="requires -r requirements-dev.txt")

sys.path.insert(0, ".")
from resume_compat import _NUMPY_GLOBAL_NAMES, _resolve  # noqa: E402


def test_resolver_finds_something():
    """A resolver that returns [] would look like success and crash the run instead."""
    assert _resolve(), "no numpy globals resolved; resume would still fail"


def test_array_reconstructor_is_allowlisted():
    """`numpy.core.multiarray._reconstruct` is the specific global the error named."""
    names = {getattr(t, "__name__", "") for t in _resolve()}
    assert "_reconstruct" in names


def test_ndarray_and_dtype_are_allowlisted():
    """An rng_state file is a numpy array plus its dtype; both must be permitted."""
    resolved = _resolve()
    assert numpy.ndarray in resolved
    assert numpy.dtype in resolved


def test_every_entry_resolves_on_some_module_path():
    """Catch a typo'd attribute name, which would otherwise just be silently dropped.

    Entries may legitimately be absent on one numpy major version (numpy.dtypes only
    exists in 2.x), so this asserts each entry resolves on *at least one* listed path --
    not that all paths work.
    """
    unresolved = []
    for module_paths, attribute in _NUMPY_GLOBAL_NAMES:
        found = False
        for module_path in module_paths:
            try:
                module = importlib.import_module(module_path)
            except ImportError:
                continue
            if getattr(module, attribute, None) is not None:
                found = True
                break
        if not found:
            unresolved.append((module_paths, attribute))

    # numpy.dtypes entries are absent on numpy 1.x by design.
    hard_failures = [
        entry for entry in unresolved
        if not any("numpy.dtypes" in path for path in entry[0])
    ]
    assert not hard_failures, f"these entries resolve on no module path: {hard_failures}"


def test_resolve_is_deterministic():
    """Called once per process in rl_runner_boolean; must not vary between calls."""
    assert _resolve() == _resolve()
