"""Shared pytest configuration for TensorCompact-Engine.

Phase 0 scaffolding only: this file exists so the test tree is a real, typed
Python package before any implementation tests land (`:mypy` would otherwise
report "no .py[i] files in directory 'tests'" and fail the CI gate).

Conventions every future test module must follow:

* Mark hardware-dependent tests with ``@pytest.mark.gpu`` and guard them with
  ``pytest.importorskip``/``torch.cuda.is_available()`` checks — a CPU-only host
  must never fail a GPU test, it must skip it with a recorded reason.
* Mark anything slower than the 60 s fast gate with ``@pytest.mark.slow``.
* Fixtures that build models or tensors take an explicit ``seed`` argument; no
  test may rely on global RNG state left behind by another test.
* Numerical assertions use the tolerances from ``SPEC.md §6.13`` and reference
  them in the assertion message, so a failure states which contract it violated.
"""
