"""Benchmark data loaders for MAD research.

Supports:
- GSM8K: Grade school math reasoning
- MMLU: Massive Multitask Language Understanding
"""

import logging
import random
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple, TYPE_CHECKING

from datasets import load_dataset

if TYPE_CHECKING:
    from ..verifiers import VerificationResult

logger = logging.getLogger(__name__)


@dataclass
class Problem:
    """A benchmark problem."""

    query_id: str
    problem: str
    ground_truth: str
    split: str
    category: str = ""


class GSM8KLoader:
    """Loader for GSM8K math reasoning benchmark.

    GSM8K contains 1,319 grade school math word problems.
    Answers are formatted as "#### <number>".
    """

    def __init__(self):
        self._dataset = None

    def load(
        self, split: str = "test", sample_size: Optional[int] = None, seed: int = 42
    ) -> List[Problem]:
        """Load GSM8K problems.

        Args:
            split: Dataset split ("train" or "test")
            sample_size: Number of problems to sample (None for all)
            seed: Random seed for sampling

        Returns:
            List of Problem objects
        """
        if self._dataset is None:
            self._dataset = load_dataset("gsm8k", "main")

        data = self._dataset[split]

        # Sample if requested
        if sample_size is not None and sample_size < len(data):
            random.seed(seed)
            indices = random.sample(range(len(data)), sample_size)
            data = data.select(indices)

        problems = []
        skipped = 0
        for i, item in enumerate(data):
            # Extract answer from "#### <number>" format
            ground_truth = self.extract_answer(item["answer"])
            question = item["question"]

            # Validate: skip items with empty problem or ground truth
            if not question or not question.strip():
                logger.warning(f"GSM8K {split}_{i}: Skipping empty problem")
                skipped += 1
                continue
            if not ground_truth or not ground_truth.strip():
                logger.warning(f"GSM8K {split}_{i}: Skipping empty ground truth")
                skipped += 1
                continue

            problems.append(
                Problem(
                    query_id=f"gsm8k_{split}_{i}",
                    problem=question,
                    ground_truth=ground_truth,
                    split="gsm8k",
                    category="math",
                )
            )

        if skipped > 0:
            logger.warning(f"GSM8K: Skipped {skipped} items with empty values")

        return problems

    def extract_answer(self, answer_text: str) -> str:
        """Extract numeric answer from GSM8K answer format.

        GSM8K answers end with "#### <number>".
        """
        match = re.search(r"####\s*(.+)$", answer_text.strip())
        if match:
            # Clean up the number (remove commas, etc.)
            return match.group(1).strip().replace(",", "")
        return answer_text.strip()

    def verify(self, predicted: str, ground_truth: str) -> bool:
        """Verify if predicted answer matches ground truth.

        Args:
            predicted: Model's predicted answer
            ground_truth: Correct answer

        Returns:
            True if answers match, False if either is empty/None
        """
        # Guard against empty comparisons - empty answer is always wrong
        if not predicted or not ground_truth:
            return False

        # Clean both answers
        pred_clean = self._clean_number(predicted)
        truth_clean = self._clean_number(ground_truth)

        # After cleaning, if either is empty, return False
        if not pred_clean or not truth_clean:
            return False

        return pred_clean == truth_clean

    def verify_with_details(
        self, predicted: str, ground_truth: str
    ) -> Tuple[bool, "VerificationResult"]:
        """Verify answer using multi-strategy MathVerifier.

        Provides detailed verification result including method used (symbolic/numeric)
        and confidence score. Falls back to regex-based verification if MathVerifier
        is unavailable.

        Args:
            predicted: Model's predicted answer
            ground_truth: Correct answer

        Returns:
            Tuple of (is_correct, VerificationResult)
        """
        try:
            from ..verifiers import MathVerifier, VerificationResult

            verifier = MathVerifier(
                config={
                    "timeout": 10.0,
                    "symbolic_first": True,
                    "numeric_tolerance": 1e-6,
                }
            )
            result = verifier.verify(
                question="",  # Not needed for math verification
                candidate=predicted,
                spec={"ground_truth": ground_truth},
            )
            return result.is_correct, result

        except ImportError:
            # Fallback to regex-based verification
            from ..verifiers.base import VerificationResult

            is_correct = self.verify(predicted, ground_truth)
            result = VerificationResult(
                is_correct=is_correct,
                confidence=1.0 if is_correct else 0.0,
                explanation="Regex-based verification (MathVerifier unavailable)",
                metadata={"method": "regex"},
                verifier_name="gsm8k_regex",
            )
            return is_correct, result

    def _clean_number(self, text: str) -> str:
        """Clean a number string for comparison."""
        if text is None:
            return ""

        # Extract number from text
        text = str(text).strip()

        # Try to find a number in the text
        # Handle formats like "42", "$42", "42.00", "42%", etc.
        match = re.search(r"[-+]?\d*\.?\d+", text.replace(",", ""))
        if match:
            num_str = match.group()
            # Normalize: remove trailing zeros after decimal
            try:
                num = float(num_str)
                if num == int(num):
                    return str(int(num))
                return str(num)
            except ValueError:
                return num_str

        return text


class MMLULoader:
    """Loader for MMLU knowledge benchmark.

    MMLU contains 14,042 multiple choice questions across 57 subjects.
    Answers are letters A, B, C, or D.
    """

    # Subject groupings
    STEM_SUBJECTS = [
        "abstract_algebra",
        "anatomy",
        "astronomy",
        "college_biology",
        "college_chemistry",
        "college_computer_science",
        "college_mathematics",
        "college_physics",
        "computer_security",
        "conceptual_physics",
        "electrical_engineering",
        "elementary_mathematics",
        "high_school_biology",
        "high_school_chemistry",
        "high_school_computer_science",
        "high_school_mathematics",
        "high_school_physics",
        "high_school_statistics",
        "machine_learning",
    ]

    HUMANITIES_SUBJECTS = [
        "formal_logic",
        "high_school_european_history",
        "high_school_us_history",
        "high_school_world_history",
        "international_law",
        "jurisprudence",
        "logical_fallacies",
        "moral_disputes",
        "moral_scenarios",
        "philosophy",
        "prehistory",
        "professional_law",
        "world_religions",
    ]

    def __init__(self):
        self._dataset = None

    def load(
        self,
        split: str = "test",
        subjects: Optional[List[str]] = None,
        sample_size: Optional[int] = None,
        seed: int = 42,
    ) -> List[Problem]:
        """Load MMLU problems.

        Args:
            split: Dataset split ("test", "validation", "dev")
            subjects: List of subjects to include (None for all)
            sample_size: Number of problems to sample (None for all)
            seed: Random seed for sampling

        Returns:
            List of Problem objects
        """
        if self._dataset is None:
            self._dataset = load_dataset("cais/mmlu", "all")

        data = self._dataset[split]

        # Filter by subjects if specified
        if subjects is not None:
            data = data.filter(lambda x: x["subject"] in subjects)

        # Sample if requested
        if sample_size is not None and sample_size < len(data):
            random.seed(seed)
            indices = random.sample(range(len(data)), sample_size)
            data = data.select(indices)

        problems = []
        skipped = 0
        for i, item in enumerate(data):
            # Format question with choices
            question = self._format_question(item)

            # Convert answer index (0-3) to letter (A-D)
            answer_idx = item["answer"]
            ground_truth = chr(ord("A") + answer_idx)

            # Validate: skip items with empty problem or invalid answer
            if not question or not question.strip():
                logger.warning(f"MMLU {split}_{i}: Skipping empty problem")
                skipped += 1
                continue
            if not ground_truth or ground_truth not in "ABCD":
                logger.warning(f"MMLU {split}_{i}: Skipping invalid ground truth: {ground_truth}")
                skipped += 1
                continue

            problems.append(
                Problem(
                    query_id=f"mmlu_{split}_{i}",
                    problem=question,
                    ground_truth=ground_truth,
                    split="mmlu",
                    category=item["subject"],
                )
            )

        if skipped > 0:
            logger.warning(f"MMLU: Skipped {skipped} items with empty/invalid values")

        return problems

    def _format_question(self, item: dict) -> str:
        """Format MMLU question with answer choices."""
        question = item["question"]
        choices = item["choices"]

        formatted = f"{question}\n\n"
        for i, choice in enumerate(choices):
            letter = chr(ord("A") + i)
            formatted += f"{letter}. {choice}\n"

        return formatted.strip()

    def extract_answer(self, response: str) -> str:
        """Extract letter answer (A/B/C/D) from response.

        Args:
            response: Model's response text

        Returns:
            Single letter answer (A, B, C, or D)
        """
        if response is None:
            return ""

        response = response.strip().upper()

        # Try to find explicit answer format
        # Common patterns: "A", "The answer is A", "(A)", "Answer: A"
        patterns = [
            r"\b(A|B|C|D)\b",  # Standalone letter
            r"answer\s*(?:is\s*)?\(?([A-D])\)?",  # "answer is A" or "answer: A"
            r"^\s*\(?([A-D])\)?[\.\)]?\s*$",  # Just the letter with optional punctuation
        ]

        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return match.group(1).upper()

        # If no clear pattern, take first letter if it's A-D
        if response and response[0] in "ABCD":
            return response[0]

        return ""

    def verify(self, predicted: str, ground_truth: str) -> bool:
        """Verify if predicted answer matches ground truth.

        Args:
            predicted: Model's predicted answer
            ground_truth: Correct answer (A, B, C, or D)

        Returns:
            True if answers match, False if either is empty/None
        """
        # Guard against empty comparisons - empty answer is always wrong
        if not predicted or not ground_truth:
            return False

        pred_letter = self.extract_answer(predicted)
        truth_letter = ground_truth.strip().upper()

        # After extraction, if either is empty, return False
        if not pred_letter or not truth_letter:
            return False

        return pred_letter == truth_letter


def get_loader(benchmark: str):
    """Get appropriate loader for benchmark.

    Args:
        benchmark: Benchmark name ("gsm8k" or "mmlu")

    Returns:
        Loader instance
    """
    loaders = {
        "gsm8k": GSM8KLoader,
        "mmlu": MMLULoader,
    }

    if benchmark.lower() not in loaders:
        raise ValueError(f"Unknown benchmark: {benchmark}. Supported: {list(loaders.keys())}")

    return loaders[benchmark.lower()]()
