"""
Mathematical answer verification using symbolic and numeric methods.

Features:
- SymPy symbolic equivalence checking
- Multi-format parsing: fractions, decimals, percentages, LaTeX
- Numeric fallback with configurable tolerance

Ported from bestofn with simplifications (removed unit handling via pint).
"""

import logging
import math
import re
from typing import Any, Dict, Optional

from .base import Verifier, VerificationResult
from .extraction import extract_boxed_content, extract_expression, extract_number

# Optional SymPy import
try:
    import sympy as sp
    from sympy.parsing.latex import parse_latex

    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    sp = None
    parse_latex = None

logger = logging.getLogger(__name__)

if not SYMPY_AVAILABLE:
    logger.warning("SymPy not available. Math verifier will use numeric-only mode.")


class MathVerifier(Verifier):
    """
    Verifies mathematical answers using symbolic and numeric methods.

    Strategy:
    1. Try symbolic equivalence (if SymPy available and symbolic_first=True)
    2. Fall back to numeric comparison with tolerance

    Supports:
    - Exact values: 42, 3.14159
    - Fractions: 3/4, -5/7
    - Percentages: 85%, 12.5%
    - Scientific notation: 1.5e10, 3.2e-5
    - Expressions: 2*pi, sqrt(2), e^2
    - LaTeX: \\boxed{42}, \\frac{3}{4}
    - Equations: x = 5

    Config options:
    - timeout: Max verification time in seconds (default: 10.0)
    - symbolic_first: Try symbolic before numeric (default: True)
    - numeric_tolerance: Relative/absolute tolerance (default: 1e-6)
    - max_expression_size: Max chars to prevent DoS (default: 10000)
    - latex_parsing: Enable LaTeX parsing (default: True)
    """

    @property
    def name(self) -> str:
        return "math"

    def _verify_impl(
        self, question: str, candidate: str, spec: Dict[str, Any]
    ) -> VerificationResult:
        """
        Verify mathematical answer.

        Args:
            question: Original math question (not used for basic verification)
            candidate: Candidate answer text
            spec: Specification with 'ground_truth' field

        Returns:
            VerificationResult
        """
        # Extract ground truth
        ground_truth = spec.get("ground_truth")
        if ground_truth is None:
            return VerificationResult.failure(
                explanation="No ground truth provided in spec",
                verifier_name=self.name,
            )

        # Handle empty candidate
        if not candidate or not candidate.strip():
            return VerificationResult.failure(
                explanation="Empty answer provided",
                verifier_name=self.name,
            )

        # Convert ground truth to string if needed
        gt_str = str(ground_truth).strip()

        # Check expression size to prevent DoS
        max_size = self.config.get("max_expression_size", 10000)
        if len(candidate) > max_size or len(gt_str) > max_size:
            return VerificationResult.failure(
                explanation=f"Expression too large (max {max_size} characters)",
                verifier_name=self.name,
            )

        # Try verification strategies in order
        symbolic_first = self.config.get("symbolic_first", True)

        if symbolic_first and SYMPY_AVAILABLE:
            # Try symbolic equivalence first
            result = self._verify_symbolic(candidate, gt_str)
            if result.is_correct or result.confidence > 0.5:
                return result

        # Fall back to numeric comparison
        return self._verify_numeric(candidate, gt_str)

    def _verify_symbolic(
        self, answer_text: str, ground_truth: str
    ) -> VerificationResult:
        """
        Verify using symbolic equivalence with SymPy.

        Args:
            answer_text: Candidate answer text
            ground_truth: Ground truth value/expression

        Returns:
            VerificationResult
        """
        if not SYMPY_AVAILABLE:
            return VerificationResult.failure(
                explanation="SymPy not available",
                verifier_name=self.name,
            )

        try:
            # Extract expressions from text
            answer_expr = extract_expression(answer_text)
            gt_expr = extract_expression(ground_truth)

            if answer_expr is None or gt_expr is None:
                return VerificationResult.failure(
                    explanation="Could not parse expression",
                    verifier_name=self.name,
                )

            # Convert to SymPy expressions
            ans_sympy = self._to_sympy(answer_expr)
            gt_sympy = self._to_sympy(gt_expr)

            if ans_sympy is None or gt_sympy is None:
                return VerificationResult.failure(
                    explanation="Could not convert to symbolic expression",
                    verifier_name=self.name,
                )

            # Check symbolic equivalence
            try:
                # Simplify difference
                diff = sp.simplify(ans_sympy - gt_sympy)

                if diff == 0 or diff.equals(sp.S.Zero):
                    return VerificationResult.success(
                        explanation=f"Symbolically equivalent: {answer_expr} = {gt_expr}",
                        confidence=1.0,
                        verifier_name=self.name,
                        metadata={
                            "method": "symbolic",
                            "answer": str(ans_sympy),
                            "ground_truth": str(gt_sympy),
                        },
                    )
                else:
                    # Try numeric evaluation as fallback
                    try:
                        ans_float = float(ans_sympy.evalf())
                        gt_float = float(gt_sympy.evalf())
                        tolerance = self.config.get("numeric_tolerance", 1e-6)

                        if math.isclose(
                            ans_float, gt_float, rel_tol=tolerance, abs_tol=tolerance
                        ):
                            return VerificationResult.success(
                                explanation=f"Numerically equivalent: {ans_float} ≈ {gt_float}",
                                confidence=0.95,
                                verifier_name=self.name,
                                metadata={
                                    "method": "symbolic_numeric",
                                    "answer": ans_float,
                                    "ground_truth": gt_float,
                                },
                            )
                    except (ValueError, TypeError):
                        pass

                    return VerificationResult.failure(
                        explanation=f"Not equivalent: {answer_expr} ≠ {gt_expr} (diff: {diff})",
                        verifier_name=self.name,
                    )

            except Exception as e:
                logger.debug(f"Symbolic equivalence check failed: {e}")
                return VerificationResult.failure(
                    explanation=f"Symbolic comparison error: {e}",
                    verifier_name=self.name,
                )

        except Exception as e:
            logger.debug(f"Symbolic verification failed: {e}")
            return VerificationResult.failure(
                explanation=f"Symbolic verification error: {e}",
                verifier_name=self.name,
            )

    def _verify_numeric(
        self, answer_text: str, ground_truth: str
    ) -> VerificationResult:
        """
        Verify using numeric comparison with tolerance.

        Args:
            answer_text: Candidate answer text
            ground_truth: Ground truth numeric value

        Returns:
            VerificationResult
        """
        try:
            # Extract numeric values
            ans_val = extract_number(answer_text)
            gt_val = extract_number(ground_truth)

            if ans_val is None or gt_val is None:
                return VerificationResult.failure(
                    explanation=f"Could not extract numeric value (answer={ans_val}, gt={gt_val})",
                    verifier_name=self.name,
                )

            # Compare with tolerance
            tolerance = self.config.get("numeric_tolerance", 1e-6)

            # Handle special cases
            if math.isnan(ans_val) or math.isnan(gt_val):
                return VerificationResult.failure(
                    explanation="NaN value detected",
                    verifier_name=self.name,
                )

            if math.isinf(ans_val) or math.isinf(gt_val):
                # Infinities must match exactly (both +inf or both -inf)
                if ans_val == gt_val:
                    return VerificationResult.success(
                        explanation=f"Infinite values match: {ans_val}",
                        confidence=1.0,
                        verifier_name=self.name,
                        metadata={
                            "method": "numeric",
                            "answer": ans_val,
                            "ground_truth": gt_val,
                        },
                    )
                else:
                    return VerificationResult.failure(
                        explanation=f"Infinite values differ: {ans_val} ≠ {gt_val}",
                        verifier_name=self.name,
                    )

            # Regular numeric comparison
            if math.isclose(ans_val, gt_val, rel_tol=tolerance, abs_tol=tolerance):
                return VerificationResult.success(
                    explanation=f"Numeric match: {ans_val} ≈ {gt_val}",
                    confidence=0.9,
                    verifier_name=self.name,
                    metadata={
                        "method": "numeric",
                        "answer": ans_val,
                        "ground_truth": gt_val,
                    },
                )
            else:
                relative_error = (
                    abs((ans_val - gt_val) / gt_val) if gt_val != 0 else float("inf")
                )
                return VerificationResult.failure(
                    explanation=f"Numeric mismatch: {ans_val} ≠ {gt_val} (rel_error: {relative_error:.2e})",
                    verifier_name=self.name,
                    metadata={
                        "method": "numeric",
                        "answer": ans_val,
                        "ground_truth": gt_val,
                        "relative_error": relative_error,
                    },
                )

        except Exception as e:
            logger.debug(f"Numeric verification failed: {e}")
            return VerificationResult.failure(
                explanation=f"Numeric verification error: {e}",
                verifier_name=self.name,
            )

    def _normalize_complex(self, expr_str: str) -> str:
        """
        Normalize complex number notation for SymPy parsing.

        Converts common notations to SymPy's I (imaginary unit):
        - 'i' -> 'I' (when used as imaginary unit)
        - 'j' -> 'I' (engineering notation)
        - '2i' -> '2*I'

        Args:
            expr_str: Expression string

        Returns:
            Normalized expression string
        """
        # Don't process if already contains SymPy's I
        if "I" in expr_str and not re.search(r"[a-zA-Z]I|I[a-zA-Z]", expr_str):
            return expr_str

        result = expr_str

        # Handle cases like "2i" -> "2*I" or "2j" -> "2*I"
        result = re.sub(r"(\d)\s*([ij])(?![a-zA-Z])", r"\1*I", result)

        # Handle sqrt(-1) which is also imaginary
        result = re.sub(r"sqrt\s*\(\s*-1\s*\)", "I", result)

        return result

    def _to_sympy(self, expr_str: str) -> Optional["sp.Expr"]:
        """
        Convert string expression to SymPy expression.

        Supports:
        - Regular math expressions
        - LaTeX notation
        - Complex numbers (i, j notation)

        Args:
            expr_str: Expression string

        Returns:
            SymPy expression or None
        """
        if not SYMPY_AVAILABLE:
            return None

        try:
            # Normalize complex number notation
            expr_str = self._normalize_complex(expr_str)

            # Try parsing as LaTeX first if it contains backslashes
            if self.config.get("latex_parsing", True) and "\\" in expr_str:
                try:
                    return parse_latex(expr_str)
                except Exception:
                    pass  # Fall through to regular parsing

            # Try regular SymPy parsing with I as imaginary unit
            # Use local_dict to define I explicitly
            local_dict = {"I": sp.I, "i": sp.I, "j": sp.I, "e": sp.E, "pi": sp.pi}
            return sp.sympify(expr_str, locals=local_dict, evaluate=False)

        except Exception as e:
            logger.debug(f"Failed to parse '{expr_str}' as SymPy expression: {e}")
            return None
