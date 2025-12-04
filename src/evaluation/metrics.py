"""Evaluation metrics for MAD research.

Provides EvalResult aggregation and analysis utilities.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..common.schema import MADDebateRecord


@dataclass
class EvalResult:
    """Aggregated evaluation results for an experiment run."""

    # Core metrics
    accuracy: float
    total_problems: int

    # Cost metrics
    total_tokens: int
    total_cost_usd: float
    avg_tokens_per_problem: float

    # Latency metrics
    avg_latency_ms: float
    total_latency_ms: int

    # Debate-specific metrics
    challenge_rate: float  # % of problems that triggered Pro/Con
    avg_confidence: float

    # Per-problem records (for detailed analysis)
    per_problem: List[MADDebateRecord] = field(default_factory=list)

    # Breakdown by category
    accuracy_by_category: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "accuracy": self.accuracy,
            "total_problems": self.total_problems,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "avg_tokens_per_problem": self.avg_tokens_per_problem,
            "avg_latency_ms": self.avg_latency_ms,
            "total_latency_ms": self.total_latency_ms,
            "challenge_rate": self.challenge_rate,
            "avg_confidence": self.avg_confidence,
            "accuracy_by_category": self.accuracy_by_category,
        }


def compute_metrics(records: List[MADDebateRecord]) -> EvalResult:
    """Compute evaluation metrics from debate records.

    Args:
        records: List of completed debate records

    Returns:
        EvalResult with aggregated metrics
    """
    if not records:
        return EvalResult(
            accuracy=0.0,
            total_problems=0,
            total_tokens=0,
            total_cost_usd=0.0,
            avg_tokens_per_problem=0.0,
            avg_latency_ms=0.0,
            total_latency_ms=0,
            challenge_rate=0.0,
            avg_confidence=0.0,
        )

    n = len(records)

    # Core accuracy
    correct = sum(1 for r in records if r.is_correct)
    accuracy = correct / n

    # Token/cost totals
    total_tokens = sum(r.total_tokens for r in records)
    total_cost = sum(r.total_cost_usd for r in records)

    # Latency
    total_latency = sum(r.latency_ms for r in records)

    # Challenge rate
    challenged = sum(1 for r in records if r.challenge_triggered)
    challenge_rate = challenged / n

    # Average confidence
    confidences = [r.som_synthesis_confidence for r in records if r.som_synthesis_confidence > 0]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    # Accuracy by category
    accuracy_by_category = {}
    category_counts = {}
    for r in records:
        if r.category:
            if r.category not in category_counts:
                category_counts[r.category] = {"correct": 0, "total": 0}
            category_counts[r.category]["total"] += 1
            if r.is_correct:
                category_counts[r.category]["correct"] += 1

    for cat, counts in category_counts.items():
        accuracy_by_category[cat] = counts["correct"] / counts["total"]

    return EvalResult(
        accuracy=accuracy,
        total_problems=n,
        total_tokens=total_tokens,
        total_cost_usd=total_cost,
        avg_tokens_per_problem=total_tokens / n,
        avg_latency_ms=total_latency / n,
        total_latency_ms=total_latency,
        challenge_rate=challenge_rate,
        avg_confidence=avg_confidence,
        per_problem=records,
        accuracy_by_category=accuracy_by_category,
    )


def compare_methods(
    results: Dict[str, EvalResult],
    baseline: str = "single_cot",
) -> Dict[str, dict]:
    """Compare multiple methods against a baseline.

    Args:
        results: Dict mapping method name to EvalResult
        baseline: Name of baseline method for comparison

    Returns:
        Dict with comparison statistics
    """
    if baseline not in results:
        raise ValueError(f"Baseline '{baseline}' not found in results")

    base = results[baseline]
    comparison = {}

    for method, result in results.items():
        comparison[method] = {
            "accuracy": result.accuracy,
            "accuracy_delta": result.accuracy - base.accuracy,
            "accuracy_relative": (
                (result.accuracy - base.accuracy) / base.accuracy * 100
                if base.accuracy > 0
                else 0.0
            ),
            "tokens": result.total_tokens,
            "tokens_ratio": (
                result.total_tokens / base.total_tokens
                if base.total_tokens > 0
                else 0.0
            ),
            "cost_usd": result.total_cost_usd,
            "cost_ratio": (
                result.total_cost_usd / base.total_cost_usd
                if base.total_cost_usd > 0
                else 0.0
            ),
            "latency_ms": result.avg_latency_ms,
            "challenge_rate": result.challenge_rate,
        }

    return comparison


def format_comparison_table(comparison: Dict[str, dict]) -> str:
    """Format comparison results as a table.

    Args:
        comparison: Dict from compare_methods

    Returns:
        Formatted string table
    """
    lines = [
        "| Method | Accuracy | Δ Accuracy | Tokens | Token Ratio | Cost ($) | Challenge % |",
        "|--------|----------|------------|--------|-------------|----------|-------------|",
    ]

    for method, stats in comparison.items():
        lines.append(
            f"| {method:12} | {stats['accuracy']:>6.2%} | "
            f"{stats['accuracy_delta']:>+6.2%} | {stats['tokens']:>6} | "
            f"{stats['tokens_ratio']:>6.2f}x | ${stats['cost_usd']:>6.2f} | "
            f"{stats['challenge_rate']:>6.2%} |"
        )

    return "\n".join(lines)


def analyze_errors(records: List[MADDebateRecord]) -> Dict[str, list]:
    """Analyze error patterns in debate records.

    Args:
        records: List of debate records

    Returns:
        Dict with error analysis
    """
    errors = {
        "wrong_answer": [],
        "low_confidence_correct": [],
        "high_confidence_wrong": [],
        "challenge_helped": [],
        "challenge_hurt": [],
    }

    for r in records:
        if not r.is_correct:
            errors["wrong_answer"].append(r.query_id)

            if r.som_synthesis_confidence > 0.8:
                errors["high_confidence_wrong"].append(r.query_id)
        else:
            if r.som_synthesis_confidence < 0.5:
                errors["low_confidence_correct"].append(r.query_id)

        # Analyze challenge impact (would need pre/post challenge comparison)
        # This is a placeholder for more detailed analysis
        if r.challenge_triggered:
            # Would compare synthesis answer vs final answer
            pass

    return errors
