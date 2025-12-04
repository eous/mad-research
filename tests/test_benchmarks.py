"""Tests for benchmark loaders."""

import pytest
from src.evaluation.benchmarks import GSM8KLoader, MMLULoader, get_loader


class TestGSM8KLoader:
    """Tests for GSM8K benchmark loader."""

    def test_extract_answer_basic(self):
        """Test extracting answer from GSM8K format."""
        loader = GSM8KLoader()

        # Standard format
        assert loader.extract_answer("The answer is #### 42") == "42"
        assert loader.extract_answer("#### 100") == "100"

        # With commas
        assert loader.extract_answer("#### 1,234") == "1234"

    def test_extract_answer_multiline(self):
        """Test extracting answer from multiline text."""
        loader = GSM8KLoader()

        text = """Step 1: Calculate something
        Step 2: Add numbers
        #### 42"""

        assert loader.extract_answer(text) == "42"

    def test_verify_exact_match(self):
        """Test exact answer verification."""
        loader = GSM8KLoader()

        assert loader.verify("42", "42") is True
        assert loader.verify("42", "43") is False

    def test_verify_with_formatting(self):
        """Test verification with different number formats."""
        loader = GSM8KLoader()

        # Same value, different format
        assert loader.verify("42.0", "42") is True
        assert loader.verify("42.00", "42") is True
        assert loader.verify("$42", "42") is True

    def test_verify_decimal(self):
        """Test decimal number verification."""
        loader = GSM8KLoader()

        assert loader.verify("3.14", "3.14") is True
        assert loader.verify("3.140", "3.14") is True
        assert loader.verify("3.15", "3.14") is False

    def test_verify_empty_values(self):
        """Test that empty/None values return False, not True.

        Regression test: verify("", "") used to return True incorrectly.
        Empty answers should always be considered wrong.
        """
        loader = GSM8KLoader()

        # Empty predicted should be False
        assert loader.verify("", "42") is False
        assert loader.verify("   ", "42") is False

        # None predicted should be False
        assert loader.verify(None, "42") is False

        # Empty ground truth should be False
        assert loader.verify("42", "") is False
        assert loader.verify("42", "   ") is False

        # Both empty should be False (was incorrectly True before fix)
        assert loader.verify("", "") is False
        assert loader.verify(None, None) is False
        assert loader.verify("", None) is False

        # Text with no extractable number should be False
        assert loader.verify("no number here", "42") is False
        assert loader.verify("hello world", "100") is False


class TestMMLULoader:
    """Tests for MMLU benchmark loader."""

    def test_extract_answer_letter(self):
        """Test extracting letter answer."""
        loader = MMLULoader()

        assert loader.extract_answer("A") == "A"
        assert loader.extract_answer("B") == "B"
        assert loader.extract_answer("C") == "C"
        assert loader.extract_answer("D") == "D"

    def test_extract_answer_with_text(self):
        """Test extracting answer from text."""
        loader = MMLULoader()

        assert loader.extract_answer("The answer is A") == "A"
        assert loader.extract_answer("Answer: B") == "B"
        assert loader.extract_answer("I think the correct answer is C") == "C"

    def test_extract_answer_lowercase(self):
        """Test case-insensitive extraction."""
        loader = MMLULoader()

        assert loader.extract_answer("a") == "A"
        assert loader.extract_answer("the answer is b") == "B"

    def test_verify_letter(self):
        """Test letter answer verification."""
        loader = MMLULoader()

        assert loader.verify("A", "A") is True
        assert loader.verify("a", "A") is True
        assert loader.verify("B", "A") is False

    def test_verify_with_explanation(self):
        """Test verification with explanation text."""
        loader = MMLULoader()

        assert loader.verify("The answer is A because...", "A") is True
        assert loader.verify("I believe B is correct", "A") is False

    def test_verify_empty_values(self):
        """Test that empty/None values return False, not True.

        Regression test: verify("", "") used to return True incorrectly.
        Empty answers should always be considered wrong.
        """
        loader = MMLULoader()

        # Empty predicted should be False
        assert loader.verify("", "A") is False
        assert loader.verify("   ", "A") is False

        # None predicted should be False
        assert loader.verify(None, "A") is False

        # Empty ground truth should be False
        assert loader.verify("A", "") is False
        assert loader.verify("A", "   ") is False

        # Both empty should be False (was incorrectly True before fix)
        assert loader.verify("", "") is False
        assert loader.verify(None, None) is False
        assert loader.verify("", None) is False

        # Text with no extractable letter should be False
        assert loader.verify("I don't know", "A") is False
        assert loader.verify("maybe", "B") is False


class TestGetLoader:
    """Tests for loader factory."""

    def test_get_gsm8k_loader(self):
        """Test getting GSM8K loader."""
        loader = get_loader("gsm8k")
        assert isinstance(loader, GSM8KLoader)

    def test_get_mmlu_loader(self):
        """Test getting MMLU loader."""
        loader = get_loader("mmlu")
        assert isinstance(loader, MMLULoader)

    def test_case_insensitive(self):
        """Test case-insensitive loader lookup."""
        loader1 = get_loader("GSM8K")
        loader2 = get_loader("gsm8k")
        assert type(loader1) == type(loader2)

    def test_unknown_benchmark(self):
        """Test unknown benchmark raises error."""
        with pytest.raises(ValueError):
            get_loader("unknown_benchmark")
