"""
Base classes and interfaces for the verification system.

Provides abstract base classes, data structures, and utilities that all
specific verifiers inherit from. Ported from bestofn with simplifications.
"""

import concurrent.futures
import logging
import signal
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


# ============================================================================
# Exceptions
# ============================================================================


class VerificationError(Exception):
    """Base exception for verification errors."""

    pass


class VerificationTimeoutError(VerificationError):
    """Raised when verification exceeds time limit."""

    pass


class ConfigurationError(VerificationError):
    """Raised when verifier configuration is invalid."""

    pass


# ============================================================================
# Data Structures
# ============================================================================


@dataclass
class VerificationResult:
    """
    Result of a verification operation.

    Attributes:
        is_correct: Boolean indicating if the answer is verified as correct
        confidence: Float in [0.0, 1.0] indicating confidence in the result
        explanation: Human-readable explanation of the verification decision
        metadata: Additional information about the verification process
        execution_time: Time taken to perform verification (seconds)
        verifier_name: Name of the verifier that produced this result
    """

    is_correct: bool
    confidence: float
    explanation: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    execution_time: float = 0.0
    verifier_name: str = "unknown"

    def __post_init__(self):
        """Validate confidence is in valid range."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0.0, 1.0], got {self.confidence}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "is_correct": self.is_correct,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "metadata": self.metadata,
            "execution_time": self.execution_time,
            "verifier_name": self.verifier_name,
        }

    @classmethod
    def failure(
        cls,
        explanation: str,
        verifier_name: str = "unknown",
        execution_time: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "VerificationResult":
        """Factory method for failure results."""
        return cls(
            is_correct=False,
            confidence=0.0,
            explanation=explanation,
            execution_time=execution_time,
            verifier_name=verifier_name,
            metadata=metadata or {},
        )

    @classmethod
    def success(
        cls,
        explanation: str,
        confidence: float = 1.0,
        verifier_name: str = "unknown",
        execution_time: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "VerificationResult":
        """Factory method for success results."""
        return cls(
            is_correct=True,
            confidence=confidence,
            explanation=explanation,
            execution_time=execution_time,
            verifier_name=verifier_name,
            metadata=metadata or {},
        )


# ============================================================================
# Timeout Utility
# ============================================================================


def _is_main_thread() -> bool:
    """Check if we're running in the main thread."""
    return threading.current_thread() is threading.main_thread()


def run_with_timeout(func: Callable[[], T], seconds: float) -> T:
    """
    Run a function with a timeout using ThreadPoolExecutor.

    Thread-safe and works on all platforms.

    Args:
        func: Callable to execute
        seconds: Timeout in seconds

    Returns:
        Result of func()

    Raises:
        VerificationTimeoutError: If execution exceeds time limit
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func)
        try:
            return future.result(timeout=seconds)
        except concurrent.futures.TimeoutError:
            raise VerificationTimeoutError(f"Operation exceeded {seconds} second timeout")


@contextmanager
def timeout_context(seconds: float):
    """
    Context manager for enforcing timeouts on synchronous code.

    Usage:
        with timeout_context(5.0):
            # Code that must complete within 5 seconds
            slow_operation()

    Raises:
        VerificationTimeoutError: If code block exceeds time limit

    Note:
        Uses signal.SIGALRM on Unix main thread for better interrupt behavior.
        Falls back to no enforcement for context managers (use run_with_timeout
        for callable-based timeout that works everywhere).
    """

    def timeout_handler(signum, frame):
        raise VerificationTimeoutError(f"Operation exceeded {seconds} second timeout")

    # Only use signal-based timeout in main thread on Unix
    # Signal handlers can only be set in the main thread
    can_use_signal = hasattr(signal, "SIGALRM") and _is_main_thread()

    if can_use_signal:
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(int(seconds) + 1)  # Round up to nearest second
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        # Windows, non-main thread, or other platforms without SIGALRM
        # Context managers can't easily enforce timeout without signals
        # Log warning and yield without timeout enforcement
        if not hasattr(signal, "SIGALRM"):
            logger.debug("Timeout not enforced on this platform (no SIGALRM)")
        else:
            logger.debug("Timeout not enforced in non-main thread (use run_with_timeout)")
        yield


# ============================================================================
# Abstract Verifier Base Class
# ============================================================================


class Verifier(ABC):
    """
    Abstract base class for all verifiers.

    Subclasses must implement:
    - _verify_impl(): Core verification logic
    - name property: Unique identifier for the verifier

    The base class provides:
    - Timeout enforcement
    - Execution time tracking
    - Error handling and result wrapping
    - Configuration management
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize verifier with optional configuration.

        Args:
            config: Dictionary of configuration parameters specific to this verifier
        """
        self.config = config or {}
        self.timeout = self.config.get("timeout", 10.0)  # Default 10 second timeout

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique name identifier for this verifier (e.g., 'math', 'code')."""
        pass

    @abstractmethod
    def _verify_impl(
        self, question: str, candidate: str, spec: Dict[str, Any]
    ) -> VerificationResult:
        """
        Core verification implementation (to be overridden by subclasses).

        Args:
            question: The original question/prompt
            candidate: Candidate answer text
            spec: Verification specification with structure:
                {
                    "ground_truth": Any,   # Expected answer
                    ...                    # Other verifier-specific data
                }

        Returns:
            VerificationResult with verification outcome

        Raises:
            VerificationError: If verification cannot be performed
            VerificationTimeoutError: If verification exceeds time limit
        """
        pass

    def verify(
        self, question: str, candidate: str, spec: Dict[str, Any]
    ) -> VerificationResult:
        """
        Public verification method with timeout and error handling.

        This method wraps _verify_impl() with:
        - Execution time tracking
        - Timeout enforcement
        - Exception handling
        - Result validation

        Args:
            question: The original question/prompt
            candidate: Candidate answer text
            spec: Verification specification dictionary

        Returns:
            VerificationResult with verification outcome
        """
        start_time = time.time()

        try:
            # Enforce timeout using context manager
            with timeout_context(self.timeout):
                result = self._verify_impl(question, candidate, spec)

            # Add execution time and verifier name
            result.execution_time = time.time() - start_time
            result.verifier_name = self.name

            return result

        except VerificationTimeoutError as e:
            execution_time = time.time() - start_time
            logger.warning(f"Verification timeout after {execution_time:.2f}s")
            return VerificationResult.failure(
                explanation=f"Verification timeout after {execution_time:.2f}s: {str(e)}",
                verifier_name=self.name,
                execution_time=execution_time,
            )

        except VerificationError as e:
            execution_time = time.time() - start_time
            logger.warning(f"Verification error: {e}")
            return VerificationResult.failure(
                explanation=f"Verification error: {str(e)}",
                verifier_name=self.name,
                execution_time=execution_time,
            )

        except Exception as e:
            # Catch-all for unexpected errors
            execution_time = time.time() - start_time
            logger.error(f"Unexpected error during verification: {type(e).__name__}: {e}")
            return VerificationResult.failure(
                explanation=f"Unexpected error: {type(e).__name__}: {str(e)}",
                verifier_name=self.name,
                execution_time=execution_time,
            )

    def supports_spec(self, spec: Dict[str, Any]) -> bool:
        """
        Check if this verifier can handle the given specification.

        Default implementation always returns True. Override for specific requirements.

        Args:
            spec: Verification specification

        Returns:
            True if this verifier can handle the spec, False otherwise
        """
        return True
