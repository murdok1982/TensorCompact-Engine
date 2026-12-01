"""Typed error taxonomy.

Every failure surfaced by the public API is a :class:`TensorCompactError`
subclass carrying a stable machine-readable ``code``, a human ``hint`` and the
CLI ``exit_code`` documented in ``SPEC.md §7.6``.
"""

from __future__ import annotations

from typing import Any


class TensorCompactError(Exception):
    """Base class for every error raised by TensorCompact-Engine."""

    code: str = "E0000"
    exit_code: int = 1
    default_hint: str = "Run with --debug for a traceback."

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint or self.default_hint
        self.context = context or {}

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"

    def to_dict(self) -> dict[str, Any]:
        """Serialise for structured logging (no traceback, no internals)."""
        return {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "context": self.context,
            "exit_code": self.exit_code,
        }


# --- configuration / usage (exit 2) -----------------------------------------
class ConfigValidationError(TensorCompactError):
    code = "E0001"
    exit_code = 2
    default_hint = "Fix the offending key; unknown keys are rejected on purpose."


class ModelNotFoundError(TensorCompactError):
    code = "E0602"
    exit_code = 2
    default_hint = "Pass --model with an existing local directory containing config.json."


class UnknownDecompositionError(TensorCompactError):
    code = "E0306"
    exit_code = 2
    default_hint = "Call list_decomposers() to see the available method names."


class EmptyDatasetError(TensorCompactError):
    code = "E0501"
    exit_code = 2
    default_hint = "Check the dataset path and the --min-samples filter."


class DatasetUnavailableError(TensorCompactError):
    code = "E1101"
    exit_code = 2
    default_hint = "Datasets must exist locally; nothing is downloaded automatically."


# --- integrity / unsafe input (exit 3) --------------------------------------
class IntegrityError(TensorCompactError):
    code = "E0701"
    exit_code = 3
    default_hint = "Re-copy the artifact from a trusted source; do not patch hashes."


class UnsafePathError(TensorCompactError):
    code = "E0702"
    exit_code = 3
    default_hint = "Artifacts must reference files inside their own directory."


class ManifestSchemaError(TensorCompactError):
    code = "E0703"
    exit_code = 3
    default_hint = "Validate the manifest against schemas/manifest.v1.schema.json."


class FormatVersionError(TensorCompactError):
    code = "E0705"
    exit_code = 3
    default_hint = "Use a loader version that supports this artifact format."


class IncompatibleResumeError(TensorCompactError):
    code = "E0706"
    exit_code = 3
    default_hint = "Start a fresh run; do not reuse intermediates from another config."


# --- resource / feasibility (exit 4) ----------------------------------------
class InfeasiblePlanError(TensorCompactError):
    code = "E0401"
    exit_code = 4
    default_hint = "Relax one constraint (target reduction, memory or perplexity)."


class InsufficientResourcesError(TensorCompactError):
    code = "E0402"
    exit_code = 4
    default_hint = "Reduce --block-budget, free memory, or use a smaller model."


class MemoryBudgetExceededError(TensorCompactError):
    code = "E1001"
    exit_code = 4
    default_hint = "Lower the batch size or raise the configured memory budget."


class NoFeasibleTensorizationError(TensorCompactError):
    code = "E0301"
    exit_code = 4
    default_hint = "Allow a larger --max-padding-overhead or a different order set."


# --- unsupported / unavailable (exit 5) -------------------------------------
class UnsupportedArchitectureError(TensorCompactError):
    code = "E0601"
    exit_code = 5
    default_hint = "Add an architecture adapter; no partial modification was performed."


class BackendUnavailableError(TensorCompactError):
    code = "E0901"
    exit_code = 5
    default_hint = "Install the optional extra or set backend='eager'."


class DeviceUnavailableError(TensorCompactError):
    code = "E1002"
    exit_code = 5
    default_hint = "Use --device cpu or provide a visible CUDA device."


class OfflineViolationError(TensorCompactError):
    code = "E1003"
    exit_code = 5
    default_hint = "Remove --offline only if you really intend network access."


class UnsupportedFormatError(TensorCompactError):
    code = "E0704"
    exit_code = 5
    default_hint = "Convert the checkpoint to safetensors; pickle is refused by design."


class DtypeMismatchError(TensorCompactError):
    code = "E0305"
    exit_code = 5
    default_hint = "Cast the input or the cores explicitly; no silent upcast is performed."


class VocabularyMismatchError(TensorCompactError):
    code = "E0801"
    exit_code = 5
    default_hint = "Teacher and student must share an identical tokenizer vocabulary."


# --- numerical (exit 6) ------------------------------------------------------
class NumericalError(TensorCompactError):
    code = "E0302"
    exit_code = 6
    default_hint = "Check the input for NaN/Inf and increase regularisation."


class FactorisationError(TensorCompactError):
    code = "E0303"
    exit_code = 6
    default_hint = "Increase --regularization or use the eigh fallback."


class InvalidMPOShapeError(TensorCompactError):
    code = "E0304"
    exit_code = 6
    default_hint = "Cores must satisfy (r_{k-1}, m_k, n_k, r_k) with r_0 = r_d = 1."


class TeacherImmutableError(TensorCompactError):
    code = "E0802"
    exit_code = 6
    default_hint = "The teacher model is never trained; check the optimizer param groups."


# --- interruption ------------------------------------------------------------
class OperationCancelledError(TensorCompactError):
    code = "E0130"
    exit_code = 130
    default_hint = "Resume with the printed --resume command."
