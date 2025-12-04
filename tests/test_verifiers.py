"""Tests for the verifier framework."""

import pytest

from src.verifiers import (
    MathVerifier,
    VerificationResult,
    extract_boxed_content,
    extract_expression,
    extract_number,
    normalize_answer,
    verify_math_answer,
    SYMPY_AVAILABLE,
)


class TestVerificationResult:
    """Tests for VerificationResult dataclass."""

    def test_success_factory(self):
        result = VerificationResult.success(
            explanation="Test passed",
            confidence=0.95,
            verifier_name="test",
        )
        assert result.is_correct is True
        assert result.confidence == 0.95
        assert result.explanation == "Test passed"
        assert result.verifier_name == "test"

    def test_failure_factory(self):
        result = VerificationResult.failure(
            explanation="Test failed",
            verifier_name="test",
        )
        assert result.is_correct is False
        assert result.confidence == 0.0
        assert result.explanation == "Test failed"

    def test_confidence_validation(self):
        with pytest.raises(ValueError):
            VerificationResult(
                is_correct=True,
                confidence=1.5,  # Invalid: > 1.0
                explanation="test",
            )

        with pytest.raises(ValueError):
            VerificationResult(
                is_correct=True,
                confidence=-0.1,  # Invalid: < 0.0
                explanation="test",
            )

    def test_to_dict(self):
        result = VerificationResult.success(
            explanation="Test passed",
            confidence=0.95,
            metadata={"method": "symbolic"},
        )
        d = result.to_dict()
        assert d["is_correct"] is True
        assert d["confidence"] == 0.95
        assert d["metadata"]["method"] == "symbolic"


class TestExtraction:
    """Tests for extraction utilities."""

    def test_extract_boxed_simple(self):
        assert extract_boxed_content(r"\boxed{42}") == "42"
        assert extract_boxed_content(r"The answer is \boxed{42}") == "42"

    def test_extract_boxed_nested(self):
        assert extract_boxed_content(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
        assert extract_boxed_content(r"\boxed{\sqrt{a^{2}+b^{2}}}") == r"\sqrt{a^{2}+b^{2}}"

    def test_extract_boxed_not_found(self):
        assert extract_boxed_content("Just plain text") is None
        assert extract_boxed_content("42") is None

    def test_extract_number_integer(self):
        assert extract_number("42") == 42.0
        assert extract_number("The answer is 42") == 42.0

    def test_extract_number_decimal(self):
        assert extract_number("3.14") == 3.14
        assert extract_number("The value is 3.14159") == 3.14159

    def test_extract_number_negative(self):
        assert extract_number("-42") == -42.0
        assert extract_number("Temperature is -10.5 degrees") == -10.5

    def test_extract_number_fraction(self):
        assert extract_number("3/4") == 0.75
        assert extract_number("The ratio is 1/2") == 0.5

    def test_extract_number_scientific(self):
        assert extract_number("1.5e10") == 1.5e10
        assert extract_number("3.2e-5") == 3.2e-5

    def test_extract_number_comma_separated(self):
        assert extract_number("1,000") == 1000.0
        assert extract_number("$1,234,567") == 1234567.0

    def test_extract_number_percentage(self):
        # Percentages return the raw number, not decimal
        assert extract_number("85%") == 85.0
        assert extract_number("The rate is 12.5%") == 12.5

    def test_extract_number_boxed(self):
        assert extract_number(r"\boxed{42}") == 42.0
        assert extract_number(r"\boxed{3.14}") == 3.14

    def test_extract_expression_boxed(self):
        assert extract_expression(r"\boxed{42}") == "42"
        assert extract_expression(r"\boxed{x+1}") == "x+1"

    def test_extract_expression_equation(self):
        assert extract_expression("x = 5") == "5"
        assert extract_expression("The result = 42") == "42"

    def test_normalize_answer(self):
        assert normalize_answer("  42  ") == "42"
        assert normalize_answer("42.") == "42"
        assert normalize_answer("1,000") == "1000"


class TestMathVerifier:
    """Tests for MathVerifier."""

    def test_numeric_exact_match(self):
        verifier = MathVerifier()
        result = verifier.verify("", "42", {"ground_truth": "42"})
        assert result.is_correct is True
        assert result.metadata.get("method") in ("numeric", "symbolic")

    def test_numeric_tolerance(self):
        verifier = MathVerifier(config={"numeric_tolerance": 1e-6})
        result = verifier.verify("", "3.14159265", {"ground_truth": "3.14159265359"})
        assert result.is_correct is True

    def test_numeric_mismatch(self):
        verifier = MathVerifier()
        result = verifier.verify("", "2180", {"ground_truth": "2280"})
        assert result.is_correct is False
        assert "mismatch" in result.explanation.lower() or "not equivalent" in result.explanation.lower()

    def test_fraction_equivalence(self):
        verifier = MathVerifier()
        result = verifier.verify("", "0.5", {"ground_truth": "1/2"})
        assert result.is_correct is True

    def test_empty_candidate(self):
        verifier = MathVerifier()
        result = verifier.verify("", "", {"ground_truth": "42"})
        assert result.is_correct is False
        assert "empty" in result.explanation.lower()

    def test_no_ground_truth(self):
        verifier = MathVerifier()
        result = verifier.verify("", "42", {})
        assert result.is_correct is False
        assert "ground truth" in result.explanation.lower()

    @pytest.mark.skipif(not SYMPY_AVAILABLE, reason="SymPy not available")
    def test_symbolic_equivalence(self):
        verifier = MathVerifier(config={"symbolic_first": True})
        result = verifier.verify("", "2/4", {"ground_truth": "1/2"})
        assert result.is_correct is True

    @pytest.mark.skipif(not SYMPY_AVAILABLE, reason="SymPy not available")
    def test_symbolic_sqrt(self):
        verifier = MathVerifier(config={"symbolic_first": True})
        # sqrt(2) ≈ 1.41421356...
        result = verifier.verify("", "1.41421356", {"ground_truth": "sqrt(2)"})
        assert result.is_correct is True

    def test_boxed_answer(self):
        verifier = MathVerifier()
        result = verifier.verify("", r"\boxed{42}", {"ground_truth": "42"})
        assert result.is_correct is True

    def test_expression_size_limit(self):
        verifier = MathVerifier(config={"max_expression_size": 100})
        long_text = "1" * 200
        result = verifier.verify("", long_text, {"ground_truth": "42"})
        assert result.is_correct is False
        assert "too large" in result.explanation.lower()


class TestConvenienceFunction:
    """Tests for verify_math_answer convenience function."""

    def test_basic_usage(self):
        result = verify_math_answer("42", "42")
        assert result.is_correct is True

    def test_mismatch(self):
        result = verify_math_answer("2180", "2280")
        assert result.is_correct is False

    def test_custom_tolerance(self):
        # With default tolerance, these should not match
        result1 = verify_math_answer("3.14", "3.15", tolerance=1e-6)
        assert result1.is_correct is False

        # With larger tolerance, they should match
        result2 = verify_math_answer("3.14", "3.15", tolerance=0.01)
        assert result2.is_correct is True


class TestGSM8KGroundTruthError:
    """Test case specifically for the GSM8K ground truth error we discovered."""

    def test_gsm8k_error_detection(self):
        """The 'girls raising money' problem has GT=2280 but correct answer is 2180."""
        # This should correctly identify that 2180 ≠ 2280
        result = verify_math_answer("2180", "2280")
        assert result.is_correct is False

        # Verify the explanation mentions the difference
        assert "2180" in result.explanation or "2180" in str(result.metadata.get("answer", ""))
        assert "2280" in result.explanation or "2280" in str(result.metadata.get("ground_truth", ""))
