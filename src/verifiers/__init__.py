"""
Verification framework for MAD research.

Provides multi-strategy answer verification:
- Symbolic equivalence via SymPy
- Numeric comparison with tolerance
- LaTeX and boxed content extraction

Usage:
    from src.verifiers import MathVerifier, VerificationResult

    verifier = MathVerifier(config={"timeout": 10.0})
    result = verifier.verify(
        question="What is 2+2?",
        candidate="The answer is 4",
        spec={"ground_truth": "4"}
    )
    print(f"Correct: {result.is_correct}, Method: {result.metadata.get('method')}")
"""

from .base import (
    ConfigurationError,
    VerificationError,
    VerificationResult,
    VerificationTimeoutError,
    Verifier,
    timeout_context,
)
from .extraction import (
    extract_boxed_content,
    extract_expression,
    extract_number,
    normalize_answer,
)
from .math_verifier import MathVerifier, SYMPY_AVAILABLE

__all__ = [
    # Base classes and exceptions
    "Verifier",
    "VerificationResult",
    "VerificationError",
    "VerificationTimeoutError",
    "ConfigurationError",
    "timeout_context",
    # Math verifier
    "MathVerifier",
    "SYMPY_AVAILABLE",
    # Extraction utilities
    "extract_boxed_content",
    "extract_expression",
    "extract_number",
    "normalize_answer",
]


def get_verifier(name: str = "math", config: dict = None) -> Verifier:
    """
    Get a verifier instance by name.

    Args:
        name: Verifier type ("math" currently supported)
        config: Optional configuration dict

    Returns:
        Verifier instance

    Raises:
        ValueError: If verifier name not recognized
    """
    verifiers = {
        "math": MathVerifier,
    }

    if name not in verifiers:
        available = ", ".join(verifiers.keys())
        raise ValueError(f"Unknown verifier '{name}'. Available: {available}")

    return verifiers[name](config=config or {})


def verify_math_answer(
    candidate: str,
    ground_truth: str,
    timeout: float = 10.0,
    symbolic_first: bool = True,
    tolerance: float = 1e-6,
) -> VerificationResult:
    """
    Convenience function for quick math verification.

    Args:
        candidate: Candidate answer text
        ground_truth: Expected answer
        timeout: Max verification time
        symbolic_first: Try symbolic before numeric
        tolerance: Numeric comparison tolerance

    Returns:
        VerificationResult

    Example:
        result = verify_math_answer("2180", "2280")
        print(result.is_correct)  # False
        print(result.explanation)  # "Numeric mismatch: 2180 ≠ 2280"
    """
    verifier = MathVerifier(
        config={
            "timeout": timeout,
            "symbolic_first": symbolic_first,
            "numeric_tolerance": tolerance,
        }
    )
    return verifier.verify(
        question="",  # Not needed for math verification
        candidate=candidate,
        spec={"ground_truth": ground_truth},
    )
