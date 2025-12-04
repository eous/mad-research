"""Comprehensive report generation for MAD experiment results.

Generates reports with comparison tables, visualizations, and statistical analysis
from parquet experiment result files.
"""

import base64
import io
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common.schema import MADDebateRecord
from ..common.storage import read_results
from .metrics import EvalResult, compute_metrics

# Use non-interactive backend for headless environments
matplotlib.use("Agg")

# Consistent color scheme for visualizations
COLORS = {
    "single_cot": "#1f77b4",  # Blue
    "self_consistency_k3": "#ff7f0e",  # Orange
    "self_consistency_k5": "#ff7f0e",  # Orange
    "self_consistency": "#ff7f0e",  # Orange
    "som": "#2ca02c",  # Green
    "heterogeneous_som": "#2ca02c",  # Green
    "hybrid_mad": "#d62728",  # Red
    "hybrid": "#d62728",  # Red
    "procon": "#9467bd",  # Purple
    "default": "#7f7f7f",  # Gray
}

# Matplotlib style settings for publication-ready figures
PLOT_STYLE = {
    "figure.figsize": (10, 6),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
}


@dataclass
class ReportConfig:
    """Configuration for report generation."""

    output_dir: Path
    title: str = "MAD Experiment Report"
    include_visualizations: bool = True
    include_statistical_tests: bool = True
    confidence_level: float = 0.95
    baseline_method: Optional[str] = None  # For comparison tests


@dataclass
class MethodSummary:
    """Summary statistics for a single method."""

    method: str
    accuracy: float
    accuracy_ci_lower: float
    accuracy_ci_upper: float
    total_problems: int
    correct_problems: int
    avg_tokens: float
    avg_cost: float
    avg_latency_ms: float
    challenge_rate: float
    avg_confidence: float


@dataclass
class SignificanceResult:
    """Result of statistical significance test."""

    method1: str
    method2: str
    statistic: float
    p_value: float
    is_significant: bool
    test_name: str


class ExperimentReport:
    """Generate comprehensive reports from experiment results."""

    def __init__(
        self,
        results_path: Path,
        config: Optional[ReportConfig] = None,
    ):
        """Initialize report generator.

        Args:
            results_path: Path to parquet results file
            config: Optional report configuration
        """
        self.results_path = Path(results_path)
        self.df, self.metadata = read_results(self.results_path)
        self.config = config or ReportConfig(output_dir=self.results_path.parent)
        self.figures: Dict[str, plt.Figure] = {}
        self._summary_cache: Optional[pd.DataFrame] = None

        # Apply plot style
        plt.rcParams.update(PLOT_STYLE)

    def _get_method_color(self, method: str) -> str:
        """Get consistent color for a method."""
        return COLORS.get(method, COLORS["default"])

    def _wilson_confidence_interval(
        self,
        successes: int,
        trials: int,
        confidence: float = 0.95,
    ) -> Tuple[float, float]:
        """Compute Wilson score confidence interval for a proportion.

        Args:
            successes: Number of successes
            trials: Total number of trials
            confidence: Confidence level (default 0.95)

        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if trials == 0:
            return (0.0, 0.0)

        # Z-score for confidence level
        z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(confidence, 1.96)

        p_hat = successes / trials
        n = trials

        denominator = 1 + z**2 / n
        center = (p_hat + z**2 / (2 * n)) / denominator
        spread = z * math.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n) / denominator

        lower = max(0.0, center - spread)
        upper = min(1.0, center + spread)

        return (lower, upper)

    def _bootstrap_confidence_interval(
        self,
        data: pd.Series,
        statistic_func: callable,
        n_bootstrap: int = 1000,
        confidence: float = 0.95,
    ) -> Tuple[float, float]:
        """Compute bootstrap confidence interval.

        Args:
            data: Data series
            statistic_func: Function to compute statistic
            n_bootstrap: Number of bootstrap samples
            confidence: Confidence level

        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if len(data) == 0:
            return (0.0, 0.0)

        np.random.seed(42)  # For reproducibility
        bootstrap_stats = []

        for _ in range(n_bootstrap):
            sample = data.sample(n=len(data), replace=True)
            bootstrap_stats.append(statistic_func(sample))

        alpha = 1 - confidence
        lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
        upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))

        return (float(lower), float(upper))

    def _mcnemar_test(
        self,
        method1_correct: pd.Series,
        method2_correct: pd.Series,
    ) -> Tuple[float, float]:
        """Perform McNemar's test for paired nominal data.

        Args:
            method1_correct: Boolean series for method 1 correctness
            method2_correct: Boolean series for method 2 correctness

        Returns:
            Tuple of (chi2_statistic, p_value)
        """
        # Build contingency table
        # b: method1 correct, method2 wrong
        # c: method1 wrong, method2 correct
        b = ((method1_correct == True) & (method2_correct == False)).sum()
        c = ((method1_correct == False) & (method2_correct == True)).sum()

        # McNemar's test with continuity correction
        if b + c == 0:
            return (0.0, 1.0)

        chi2 = (abs(b - c) - 1) ** 2 / (b + c)

        # P-value from chi-squared distribution with 1 df
        # Using approximation: chi2 distribution
        try:
            from scipy import stats

            p_value = stats.chi2.sf(chi2, df=1)
        except ImportError:
            # Fallback approximation if scipy not available
            p_value = math.exp(-chi2 / 2) if chi2 > 0 else 1.0

        return (float(chi2), float(p_value))

    def compute_method_summary(self) -> pd.DataFrame:
        """Compute summary statistics by method.

        Returns:
            DataFrame with method-level summary statistics
        """
        if self._summary_cache is not None:
            return self._summary_cache

        if "method" not in self.df.columns:
            # Single method - use "unknown"
            self.df["method"] = "unknown"

        methods = self.df["method"].unique()
        summaries = []

        for method in methods:
            method_df = self.df[self.df["method"] == method]
            n = len(method_df)

            if n == 0:
                continue

            correct = method_df["is_correct"].sum() if "is_correct" in method_df.columns else 0
            accuracy = correct / n if n > 0 else 0.0

            # Confidence interval for accuracy
            ci_lower, ci_upper = self._wilson_confidence_interval(
                int(correct), n, self.config.confidence_level
            )

            # Challenge rate
            challenge_rate = 0.0
            if "challenge_triggered" in method_df.columns:
                challenge_rate = method_df["challenge_triggered"].mean()

            # Average confidence
            avg_confidence = 0.0
            if "som_synthesis_confidence" in method_df.columns:
                conf_values = method_df["som_synthesis_confidence"]
                conf_values = conf_values[conf_values > 0]
                avg_confidence = conf_values.mean() if len(conf_values) > 0 else 0.0

            summaries.append(
                {
                    "method": method,
                    "accuracy": accuracy,
                    "accuracy_ci_lower": ci_lower,
                    "accuracy_ci_upper": ci_upper,
                    "total_problems": n,
                    "correct_problems": int(correct),
                    "avg_tokens": (
                        method_df["total_tokens"].mean()
                        if "total_tokens" in method_df.columns
                        else 0
                    ),
                    "avg_cost": (
                        method_df["total_cost_usd"].mean()
                        if "total_cost_usd" in method_df.columns
                        else 0
                    ),
                    "avg_latency_ms": (
                        method_df["latency_ms"].mean()
                        if "latency_ms" in method_df.columns
                        else 0
                    ),
                    "challenge_rate": challenge_rate,
                    "avg_confidence": avg_confidence,
                }
            )

        result = pd.DataFrame(summaries)
        self._summary_cache = result
        return result

    def compute_category_breakdown(self) -> pd.DataFrame:
        """Compute accuracy breakdown by category.

        Returns:
            DataFrame with accuracy by category and method
        """
        if "category" not in self.df.columns or self.df["category"].isna().all():
            return pd.DataFrame()

        # Filter out empty categories
        df_with_category = self.df[self.df["category"].notna() & (self.df["category"] != "")]

        if len(df_with_category) == 0:
            return pd.DataFrame()

        results = []

        for category in df_with_category["category"].unique():
            cat_df = df_with_category[df_with_category["category"] == category]

            if "method" in cat_df.columns:
                for method in cat_df["method"].unique():
                    method_cat_df = cat_df[cat_df["method"] == method]
                    n = len(method_cat_df)
                    correct = (
                        method_cat_df["is_correct"].sum()
                        if "is_correct" in method_cat_df.columns
                        else 0
                    )

                    results.append(
                        {
                            "category": category,
                            "method": method,
                            "accuracy": correct / n if n > 0 else 0.0,
                            "count": n,
                            "correct": int(correct),
                        }
                    )
            else:
                n = len(cat_df)
                correct = cat_df["is_correct"].sum() if "is_correct" in cat_df.columns else 0
                results.append(
                    {
                        "category": category,
                        "method": "all",
                        "accuracy": correct / n if n > 0 else 0.0,
                        "count": n,
                        "correct": int(correct),
                    }
                )

        return pd.DataFrame(results)

    def compute_challenge_analysis(self) -> pd.DataFrame:
        """Analyze challenge trigger patterns.

        Returns:
            DataFrame with challenge analysis by method
        """
        if "challenge_triggered" not in self.df.columns:
            return pd.DataFrame()

        if "method" not in self.df.columns:
            self.df["method"] = "unknown"

        results = []

        for method in self.df["method"].unique():
            method_df = self.df[self.df["method"] == method]
            n = len(method_df)

            if n == 0:
                continue

            challenged = method_df["challenge_triggered"].sum()
            challenge_rate = challenged / n if n > 0 else 0.0

            # Success rate when challenged
            challenged_df = method_df[method_df["challenge_triggered"] == True]
            if len(challenged_df) > 0:
                challenge_success_rate = (
                    challenged_df["is_correct"].mean()
                    if "is_correct" in challenged_df.columns
                    else 0.0
                )
            else:
                challenge_success_rate = 0.0

            # Success rate when not challenged
            unchallenged_df = method_df[method_df["challenge_triggered"] == False]
            if len(unchallenged_df) > 0:
                unchallenged_success_rate = (
                    unchallenged_df["is_correct"].mean()
                    if "is_correct" in unchallenged_df.columns
                    else 0.0
                )
            else:
                unchallenged_success_rate = 0.0

            # Confidence when challenged vs not
            avg_conf_challenged = 0.0
            avg_conf_unchallenged = 0.0

            if "som_synthesis_confidence" in method_df.columns:
                if len(challenged_df) > 0:
                    conf = challenged_df["som_synthesis_confidence"]
                    avg_conf_challenged = conf[conf > 0].mean() if (conf > 0).any() else 0.0
                if len(unchallenged_df) > 0:
                    conf = unchallenged_df["som_synthesis_confidence"]
                    avg_conf_unchallenged = conf[conf > 0].mean() if (conf > 0).any() else 0.0

            results.append(
                {
                    "method": method,
                    "total_problems": n,
                    "challenged_count": int(challenged),
                    "challenge_rate": challenge_rate,
                    "challenged_accuracy": challenge_success_rate,
                    "unchallenged_accuracy": unchallenged_success_rate,
                    "avg_confidence_challenged": avg_conf_challenged,
                    "avg_confidence_unchallenged": avg_conf_unchallenged,
                }
            )

        return pd.DataFrame(results)

    def compute_cost_efficiency(self) -> pd.DataFrame:
        """Compute cost efficiency metrics.

        Returns:
            DataFrame with cost efficiency metrics by method
        """
        summary = self.compute_method_summary()

        if len(summary) == 0:
            return pd.DataFrame()

        results = []

        for _, row in summary.iterrows():
            accuracy = row["accuracy"]
            avg_cost = row["avg_cost"]
            avg_tokens = row["avg_tokens"]
            correct = row["correct_problems"]
            total = row["total_problems"]

            # Accuracy per dollar (percentage points per dollar)
            accuracy_per_dollar = (accuracy * 100) / avg_cost if avg_cost > 0 else float("inf")

            # Correct answers per 1K tokens
            total_tokens_est = avg_tokens * total
            correct_per_1k_tokens = (correct / (total_tokens_est / 1000)) if total_tokens_est > 0 else 0

            # Cost per correct answer
            total_cost_est = avg_cost * total
            cost_per_correct = total_cost_est / correct if correct > 0 else float("inf")

            results.append(
                {
                    "method": row["method"],
                    "accuracy": accuracy,
                    "avg_cost": avg_cost,
                    "avg_tokens": avg_tokens,
                    "accuracy_per_dollar": accuracy_per_dollar,
                    "correct_per_1k_tokens": correct_per_1k_tokens,
                    "cost_per_correct": cost_per_correct,
                }
            )

        return pd.DataFrame(results)

    def compute_confidence_intervals(self) -> pd.DataFrame:
        """Compute confidence intervals for key metrics.

        Returns:
            DataFrame with confidence intervals
        """
        summary = self.compute_method_summary()

        # Already includes Wilson CI for accuracy
        # Add bootstrap CI for other metrics if needed
        results = []

        for _, row in summary.iterrows():
            method = row["method"]
            method_df = self.df[self.df["method"] == method]

            # Bootstrap CI for average tokens
            tokens_ci = (0.0, 0.0)
            if "total_tokens" in method_df.columns and len(method_df) > 1:
                tokens_ci = self._bootstrap_confidence_interval(
                    method_df["total_tokens"],
                    lambda x: x.mean(),
                    confidence=self.config.confidence_level,
                )

            # Bootstrap CI for average latency
            latency_ci = (0.0, 0.0)
            if "latency_ms" in method_df.columns and len(method_df) > 1:
                latency_ci = self._bootstrap_confidence_interval(
                    method_df["latency_ms"],
                    lambda x: x.mean(),
                    confidence=self.config.confidence_level,
                )

            results.append(
                {
                    "method": method,
                    "accuracy": row["accuracy"],
                    "accuracy_ci_lower": row["accuracy_ci_lower"],
                    "accuracy_ci_upper": row["accuracy_ci_upper"],
                    "avg_tokens": row["avg_tokens"],
                    "tokens_ci_lower": tokens_ci[0],
                    "tokens_ci_upper": tokens_ci[1],
                    "avg_latency_ms": row["avg_latency_ms"],
                    "latency_ci_lower": latency_ci[0],
                    "latency_ci_upper": latency_ci[1],
                }
            )

        return pd.DataFrame(results)

    def compute_error_analysis(self) -> Dict[str, Any]:
        """Analyze error patterns across methods.

        Identifies:
        - Unanimous failures: All methods got same wrong answer (potential ground truth errors)
        - Unanimous correct: All methods correct (easy problems)
        - Divergent: Methods disagree (interesting for analysis)

        Returns:
            Dict with error analysis results
        """
        if "query_id" not in self.df.columns or "method" not in self.df.columns:
            return {"unanimous_failures": [], "unanimous_correct": [], "divergent": []}

        methods = self.df["method"].unique()
        if len(methods) < 2:
            return {"unanimous_failures": [], "unanimous_correct": [], "divergent": []}

        # Group by query_id to analyze per-problem
        query_ids = self.df["query_id"].unique()

        unanimous_failures = []
        unanimous_correct = []
        divergent = []

        for qid in query_ids:
            problem_df = self.df[self.df["query_id"] == qid]

            if len(problem_df) < len(methods):
                continue  # Not all methods ran on this problem

            all_correct = problem_df["is_correct"].all() if "is_correct" in problem_df.columns else False
            all_wrong = not problem_df["is_correct"].any() if "is_correct" in problem_df.columns else False

            # Get problem details
            first_row = problem_df.iloc[0]
            problem_info = {
                "query_id": qid,
                "problem": first_row.get("problem", "")[:200] + "..." if len(str(first_row.get("problem", ""))) > 200 else first_row.get("problem", ""),
                "ground_truth": first_row.get("ground_truth", ""),
                "category": first_row.get("category", ""),
            }

            if all_correct:
                unanimous_correct.append(problem_info)
            elif all_wrong:
                # Check if all methods gave the same wrong answer
                answers = problem_df["final_answer"].unique()
                problem_info["method_answers"] = {
                    row["method"]: row["final_answer"]
                    for _, row in problem_df.iterrows()
                }
                problem_info["unanimous_wrong_answer"] = answers[0] if len(answers) == 1 else None
                problem_info["potential_ground_truth_error"] = len(answers) == 1
                unanimous_failures.append(problem_info)
            else:
                # Methods disagree
                problem_info["method_results"] = {
                    row["method"]: {"answer": row["final_answer"], "correct": row["is_correct"]}
                    for _, row in problem_df.iterrows()
                }
                divergent.append(problem_info)

        return {
            "unanimous_failures": unanimous_failures,
            "unanimous_correct": unanimous_correct,
            "divergent": divergent,
            "summary": {
                "total_problems": len(query_ids),
                "unanimous_correct_count": len(unanimous_correct),
                "unanimous_failure_count": len(unanimous_failures),
                "potential_ground_truth_errors": sum(
                    1 for f in unanimous_failures if f.get("potential_ground_truth_error", False)
                ),
                "divergent_count": len(divergent),
            }
        }

    def compute_adjudication_analysis(self) -> Dict[str, Any]:
        """Analyze adjudication patterns from debate results.

        Extracts and analyzes:
        - Per-problem adjudication details (challenger/defender scores, decisions)
        - Experiment-level bias stats from metadata
        - Adjudication outcome distribution

        Returns:
            Dict with adjudication analysis results
        """
        result = {
            "per_problem": [],
            "outcome_distribution": {},
            "bias_stats": {},
            "summary": {},
        }

        # Extract experiment-level bias stats from metadata
        if "bias_stats" in self.metadata:
            try:
                result["bias_stats"] = json.loads(self.metadata["bias_stats"])
            except json.JSONDecodeError:
                pass

        # Analyze per-problem adjudication details
        if "adjudication_details" not in self.df.columns:
            result["summary"]["has_adjudication_data"] = False
            return result

        # Parse adjudication details from each row
        adjudications = []
        outcome_counts = {"accept": 0, "revise": 0, "replace": 0}
        challenger_scores = []
        defender_scores = []

        for _, row in self.df.iterrows():
            adj_str = row.get("adjudication_details", "{}")
            if not adj_str or adj_str == "{}":
                continue

            try:
                adj = json.loads(adj_str)
                if not adj:
                    continue

                adjudications.append({
                    "query_id": row.get("query_id", ""),
                    "method": row.get("method", ""),
                    "decision": adj.get("decision", ""),
                    "challenger_score": adj.get("challenger_score", 0),
                    "defender_score": adj.get("defender_score", 0),
                    "critique_validity": adj.get("critique_validity", ""),
                    "defense_adequacy": adj.get("defense_adequacy", ""),
                    "confidence": adj.get("confidence", 0),
                    "is_correct": row.get("is_correct", False),
                })

                decision = adj.get("decision", "")
                if decision in outcome_counts:
                    outcome_counts[decision] += 1

                if "challenger_score" in adj:
                    challenger_scores.append(adj["challenger_score"])
                if "defender_score" in adj:
                    defender_scores.append(adj["defender_score"])

            except json.JSONDecodeError:
                continue

        result["per_problem"] = adjudications
        result["outcome_distribution"] = outcome_counts

        # Compute summary statistics
        total = sum(outcome_counts.values())
        result["summary"] = {
            "has_adjudication_data": len(adjudications) > 0,
            "total_adjudications": total,
            "accept_rate": outcome_counts["accept"] / total if total > 0 else 0,
            "revise_rate": outcome_counts["revise"] / total if total > 0 else 0,
            "replace_rate": outcome_counts["replace"] / total if total > 0 else 0,
            "avg_challenger_score": sum(challenger_scores) / len(challenger_scores) if challenger_scores else 0,
            "avg_defender_score": sum(defender_scores) / len(defender_scores) if defender_scores else 0,
        }

        # Analyze correlation between adjudication outcomes and correctness
        if adjudications:
            correct_by_decision = {"accept": [], "revise": [], "replace": []}
            for adj in adjudications:
                decision = adj.get("decision", "")
                if decision in correct_by_decision:
                    correct_by_decision[decision].append(adj.get("is_correct", False))

            result["summary"]["accuracy_by_decision"] = {
                decision: sum(vals) / len(vals) if vals else 0
                for decision, vals in correct_by_decision.items()
            }

        return result

    def run_significance_tests(self) -> pd.DataFrame:
        """Run pairwise statistical significance tests.

        Returns:
            DataFrame with significance test results
        """
        if not self.config.include_statistical_tests:
            return pd.DataFrame()

        if "method" not in self.df.columns:
            return pd.DataFrame()

        methods = self.df["method"].unique()

        if len(methods) < 2:
            return pd.DataFrame()

        # Determine baseline
        baseline = self.config.baseline_method
        if baseline is None or baseline not in methods:
            baseline = methods[0]

        results = []
        alpha = 1 - self.config.confidence_level

        for method in methods:
            if method == baseline:
                continue

            # Get correctness vectors for paired comparison
            # Match by query_id
            baseline_df = self.df[self.df["method"] == baseline][["query_id", "is_correct"]]
            method_df = self.df[self.df["method"] == method][["query_id", "is_correct"]]

            merged = baseline_df.merge(
                method_df,
                on="query_id",
                suffixes=("_baseline", "_method"),
            )

            if len(merged) == 0:
                continue

            chi2, p_value = self._mcnemar_test(
                merged["is_correct_baseline"],
                merged["is_correct_method"],
            )

            results.append(
                {
                    "method1": baseline,
                    "method2": method,
                    "test": "McNemar",
                    "statistic": chi2,
                    "p_value": p_value,
                    "is_significant": p_value < alpha,
                    "n_paired": len(merged),
                }
            )

        return pd.DataFrame(results)

    def plot_accuracy_comparison(self) -> plt.Figure:
        """Create accuracy comparison bar chart.

        Returns:
            Matplotlib figure
        """
        summary = self.compute_method_summary()

        if len(summary) == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No data available", ha="center", va="center")
            return fig

        fig, ax = plt.subplots(figsize=(10, 6))

        methods = summary["method"].tolist()
        accuracies = summary["accuracy"].tolist()
        ci_lower = summary["accuracy_ci_lower"].tolist()
        ci_upper = summary["accuracy_ci_upper"].tolist()

        # Calculate error bars
        errors_lower = [acc - ci_l for acc, ci_l in zip(accuracies, ci_lower)]
        errors_upper = [ci_u - acc for acc, ci_u in zip(accuracies, ci_upper)]

        colors = [self._get_method_color(m) for m in methods]

        x = range(len(methods))
        bars = ax.bar(x, accuracies, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)

        # Add error bars
        ax.errorbar(
            x,
            accuracies,
            yerr=[errors_lower, errors_upper],
            fmt="none",
            color="black",
            capsize=4,
            capthick=1.5,
        )

        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{acc:.1%}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy Comparison by Method")
        ax.set_ylim(0, 1.15)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.grid(axis="y", alpha=0.3, linestyle="--")

        plt.tight_layout()

        self.figures["accuracy_comparison"] = fig
        return fig

    def plot_cost_vs_accuracy(self) -> plt.Figure:
        """Create cost vs accuracy scatter plot with Pareto frontier.

        Returns:
            Matplotlib figure
        """
        summary = self.compute_method_summary()

        if len(summary) == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No data available", ha="center", va="center")
            return fig

        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot each method
        for _, row in summary.iterrows():
            method = row["method"]
            accuracy = row["accuracy"]
            cost = row["avg_cost"]
            color = self._get_method_color(method)

            ax.scatter(
                cost,
                accuracy,
                s=150,
                c=color,
                label=method,
                edgecolors="black",
                linewidth=1,
                alpha=0.8,
            )

            # Add method label
            ax.annotate(
                method,
                (cost, accuracy),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
            )

        # Compute and plot Pareto frontier
        if len(summary) > 1:
            points = summary[["avg_cost", "accuracy"]].values
            # Sort by cost
            sorted_idx = np.argsort(points[:, 0])
            sorted_points = points[sorted_idx]

            # Find Pareto-optimal points (minimize cost, maximize accuracy)
            pareto_points = []
            max_acc = -1
            for point in sorted_points:
                if point[1] > max_acc:
                    pareto_points.append(point)
                    max_acc = point[1]

            if len(pareto_points) > 1:
                pareto_points = np.array(pareto_points)
                ax.plot(
                    pareto_points[:, 0],
                    pareto_points[:, 1],
                    "k--",
                    alpha=0.5,
                    linewidth=1.5,
                    label="Pareto frontier",
                )

        ax.set_xlabel("Average Cost per Problem ($)")
        ax.set_ylabel("Accuracy")
        ax.set_title("Cost vs Accuracy Trade-off")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3, linestyle="--")

        plt.tight_layout()

        self.figures["cost_vs_accuracy"] = fig
        return fig

    def plot_challenge_rate(self) -> plt.Figure:
        """Plot challenge rate by confidence level.

        Returns:
            Matplotlib figure
        """
        if "challenge_triggered" not in self.df.columns:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No challenge data available", ha="center", va="center")
            return fig

        if "som_synthesis_confidence" not in self.df.columns:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No confidence data available", ha="center", va="center")
            return fig

        # Filter valid confidence values
        df_valid = self.df[self.df["som_synthesis_confidence"] > 0].copy()

        if len(df_valid) == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No valid confidence data", ha="center", va="center")
            return fig

        fig, ax = plt.subplots(figsize=(10, 6))

        # Bin confidence values
        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
        df_valid["conf_bin"] = pd.cut(
            df_valid["som_synthesis_confidence"], bins=bins, labels=labels, include_lowest=True
        )

        # Compute challenge rate by bin
        challenge_rates = df_valid.groupby("conf_bin", observed=True)["challenge_triggered"].mean()

        x = range(len(challenge_rates))
        ax.bar(x, challenge_rates.values, color="#d62728", alpha=0.8, edgecolor="black")

        # Add value labels
        for i, rate in enumerate(challenge_rates.values):
            ax.text(i, rate + 0.02, f"{rate:.1%}", ha="center", va="bottom", fontsize=10)

        ax.set_xticks(x)
        ax.set_xticklabels(challenge_rates.index)
        ax.set_xlabel("Confidence Level")
        ax.set_ylabel("Challenge Trigger Rate")
        ax.set_title("Challenge Rate by SoM Synthesis Confidence")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3, linestyle="--")

        plt.tight_layout()

        self.figures["challenge_rate"] = fig
        return fig

    def plot_latency_distribution(self) -> plt.Figure:
        """Plot latency distribution by method.

        Returns:
            Matplotlib figure
        """
        if "latency_ms" not in self.df.columns:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No latency data available", ha="center", va="center")
            return fig

        if "method" not in self.df.columns:
            self.df["method"] = "unknown"

        methods = self.df["method"].unique()

        fig, ax = plt.subplots(figsize=(10, 6))

        data = []
        labels = []
        colors = []

        for method in methods:
            method_df = self.df[self.df["method"] == method]
            latencies = method_df["latency_ms"].dropna() / 1000  # Convert to seconds
            if len(latencies) > 0:
                data.append(latencies.values)
                labels.append(method)
                colors.append(self._get_method_color(method))

        if len(data) == 0:
            ax.text(0.5, 0.5, "No latency data available", ha="center", va="center")
            return fig

        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)

        # Color the boxes
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel("Latency (seconds)")
        ax.set_title("Latency Distribution by Method")
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.3, linestyle="--")

        plt.tight_layout()

        self.figures["latency_distribution"] = fig
        return fig

    def plot_accuracy_by_difficulty(self) -> plt.Figure:
        """Plot accuracy by problem difficulty if available.

        Uses total_tokens as a proxy for difficulty if explicit difficulty not available.

        Returns:
            Matplotlib figure
        """
        if "method" not in self.df.columns:
            self.df["method"] = "unknown"

        fig, ax = plt.subplots(figsize=(10, 6))

        # Use tokens as difficulty proxy if no explicit difficulty
        if "total_tokens" not in self.df.columns:
            ax.text(0.5, 0.5, "No difficulty proxy available", ha="center", va="center")
            return fig

        # Bin by token usage (as proxy for difficulty)
        df_valid = self.df[self.df["total_tokens"] > 0].copy()

        if len(df_valid) == 0:
            ax.text(0.5, 0.5, "No valid token data", ha="center", va="center")
            return fig

        # Calculate problem-level difficulty using baseline method (single_cot) or min tokens
        # This ensures the same problem has the same difficulty across all methods
        if "query_id" in df_valid.columns:
            # Try to use single_cot as reference, otherwise use minimum tokens per problem
            if "single_cot" in df_valid["method"].values:
                baseline_df = df_valid[df_valid["method"] == "single_cot"]
                problem_difficulty = baseline_df.set_index("query_id")["total_tokens"]
            else:
                # Use minimum tokens across methods as proxy for inherent problem difficulty
                problem_difficulty = df_valid.groupby("query_id")["total_tokens"].min()

            # Map difficulty back to all rows
            df_valid["problem_tokens"] = df_valid["query_id"].map(problem_difficulty)
            tokens_for_binning = df_valid["problem_tokens"]
        else:
            tokens_for_binning = df_valid["total_tokens"]

        # Create quantile-based bins on problem difficulty, not method tokens
        try:
            df_valid["difficulty_bin"] = pd.qcut(
                tokens_for_binning,
                q=4,
                labels=["Easy", "Medium", "Hard", "Very Hard"],
                duplicates="drop",
            )
        except ValueError:
            # Not enough unique values for binning
            ax.text(0.5, 0.5, "Insufficient data variation for difficulty analysis", ha="center", va="center")
            return fig

        # Build accuracy matrix for heatmap (methods × difficulties)
        methods = sorted(df_valid["method"].unique())
        # Only include difficulty bins that have data
        present_difficulties = df_valid["difficulty_bin"].dropna().unique()
        all_difficulties = ["Easy", "Medium", "Hard", "Very Hard"]
        difficulties = [d for d in all_difficulties if d in present_difficulties]

        if not difficulties:
            ax.text(0.5, 0.5, "No difficulty bins with data", ha="center", va="center")
            return fig

        # Create matrices for accuracy and sample counts
        accuracy_matrix = []
        count_matrix = []

        for method in methods:
            method_df = df_valid[df_valid["method"] == method]
            acc_row = []
            count_row = []

            for diff in difficulties:
                diff_df = method_df[method_df["difficulty_bin"] == diff]
                n = len(diff_df)
                count_row.append(n)
                if n > 0:
                    acc = diff_df["is_correct"].mean() if "is_correct" in diff_df.columns else 0
                    acc_row.append(acc)
                else:
                    acc_row.append(np.nan)  # No data for this cell

            accuracy_matrix.append(acc_row)
            count_matrix.append(count_row)

        accuracy_matrix = np.array(accuracy_matrix)
        count_matrix = np.array(count_matrix)

        # Create heatmap
        im = ax.imshow(
            accuracy_matrix,
            cmap="RdYlGn",  # Red (0%) -> Yellow (50%) -> Green (100%)
            aspect="auto",
            vmin=0,
            vmax=1,
        )

        # Add colorbar
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Accuracy")
        cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

        # Add cell annotations with accuracy % and sample count
        for i in range(len(methods)):
            for j in range(len(difficulties)):
                acc = accuracy_matrix[i, j]
                n = count_matrix[i, j]
                if np.isnan(acc):
                    text = "n/a"
                    color = "gray"
                else:
                    text = f"{acc:.0%}\n(n={n})"
                    # Use white text on dark backgrounds, black on light
                    color = "white" if acc < 0.5 else "black"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)

        # Configure axes
        ax.set_xticks(np.arange(len(difficulties)))
        ax.set_yticks(np.arange(len(methods)))
        ax.set_xticklabels(difficulties)
        ax.set_yticklabels(methods)
        ax.set_xlabel("Difficulty (based on baseline token usage)")
        ax.set_ylabel("Method")
        ax.set_title("Accuracy by Problem Difficulty")

        plt.tight_layout()

        self.figures["accuracy_by_difficulty"] = fig
        return fig

    def plot_adjudication_outcomes(self) -> plt.Figure:
        """Plot adjudication outcome distribution and scores.

        Returns:
            Matplotlib figure with adjudication analysis
        """
        adj_analysis = self.compute_adjudication_analysis()

        if not adj_analysis["summary"].get("has_adjudication_data", False):
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No adjudication data available", ha="center", va="center")
            ax.set_axis_off()
            self.figures["adjudication_outcomes"] = fig
            return fig

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Plot 1: Outcome distribution
        outcomes = adj_analysis["outcome_distribution"]
        labels = list(outcomes.keys())
        values = list(outcomes.values())
        colors = ["#2ca02c", "#ff7f0e", "#d62728"]  # accept=green, revise=orange, replace=red

        axes[0].bar(labels, values, color=colors, edgecolor="black", alpha=0.8)
        axes[0].set_title("Adjudication Outcome Distribution")
        axes[0].set_ylabel("Count")

        # Add value labels
        for i, v in enumerate(values):
            axes[0].text(i, v + 0.5, str(v), ha="center", fontweight="bold")

        # Plot 2: Accuracy by decision
        if "accuracy_by_decision" in adj_analysis["summary"]:
            acc_by_dec = adj_analysis["summary"]["accuracy_by_decision"]
            labels = list(acc_by_dec.keys())
            values = [acc_by_dec[k] * 100 for k in labels]

            axes[1].bar(labels, values, color=colors, edgecolor="black", alpha=0.8)
            axes[1].set_title("Accuracy by Adjudication Decision")
            axes[1].set_ylabel("Accuracy (%)")
            axes[1].set_ylim(0, 100)

            for i, v in enumerate(values):
                axes[1].text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")

        # Plot 3: Challenger vs Defender scores
        if adj_analysis["per_problem"]:
            challenger_scores = [a["challenger_score"] for a in adj_analysis["per_problem"]]
            defender_scores = [a["defender_score"] for a in adj_analysis["per_problem"]]

            axes[2].scatter(challenger_scores, defender_scores, alpha=0.6, edgecolor="black")
            axes[2].plot([0, 1], [0, 1], "k--", alpha=0.3, label="Equal")
            axes[2].set_xlabel("Challenger Score")
            axes[2].set_ylabel("Defender Score")
            axes[2].set_title("Challenger vs Defender Scores")
            axes[2].set_xlim(0, 1)
            axes[2].set_ylim(0, 1)

            # Add means
            avg_c = adj_analysis["summary"]["avg_challenger_score"]
            avg_d = adj_analysis["summary"]["avg_defender_score"]
            axes[2].axvline(avg_c, color="blue", linestyle="--", alpha=0.5, label=f"Avg C: {avg_c:.2f}")
            axes[2].axhline(avg_d, color="red", linestyle="--", alpha=0.5, label=f"Avg D: {avg_d:.2f}")
            axes[2].legend(loc="upper left", fontsize=8)

        plt.tight_layout()

        self.figures["adjudication_outcomes"] = fig
        return fig

    def _fig_to_base64(self, fig: plt.Figure) -> str:
        """Convert matplotlib figure to base64 PNG."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def generate_markdown(self) -> str:
        """Generate markdown report.

        Returns:
            Markdown formatted report string
        """
        lines = []

        # Header
        lines.append(f"# {self.config.title}")
        lines.append("")
        lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        lines.append(f"Source: `{self.results_path}`")
        lines.append("")

        # Metadata if available
        if self.metadata:
            lines.append("## Experiment Metadata")
            lines.append("")
            for key, value in self.metadata.items():
                if not key.startswith("pandas"):  # Skip pandas internal metadata
                    lines.append(f"- **{key}**: {value}")
            lines.append("")

        # Method Comparison
        lines.append("## Method Comparison")
        lines.append("")

        summary = self.compute_method_summary()
        if len(summary) > 0:
            lines.append(
                "| Method | Accuracy | 95% CI | Avg Tokens | Avg Cost | Avg Latency | Challenge Rate |"
            )
            lines.append(
                "|--------|----------|--------|------------|----------|-------------|----------------|"
            )

            for _, row in summary.iterrows():
                ci_str = f"[{row['accuracy_ci_lower']:.1%}, {row['accuracy_ci_upper']:.1%}]"
                challenge_str = f"{row['challenge_rate']:.1%}" if row["challenge_rate"] > 0 else "-"
                lines.append(
                    f"| {row['method']} | {row['accuracy']:.1%} | {ci_str} | "
                    f"{row['avg_tokens']:,.0f} | ${row['avg_cost']:.4f} | "
                    f"{row['avg_latency_ms'] / 1000:.2f}s | {challenge_str} |"
                )
            lines.append("")

        # Category Breakdown
        category_df = self.compute_category_breakdown()
        if len(category_df) > 0:
            lines.append("## Accuracy by Category")
            lines.append("")
            lines.append("| Category | Method | Accuracy | Count |")
            lines.append("|----------|--------|----------|-------|")

            for _, row in category_df.iterrows():
                lines.append(
                    f"| {row['category']} | {row['method']} | "
                    f"{row['accuracy']:.1%} | {row['count']} |"
                )
            lines.append("")

        # Challenge Analysis
        challenge_df = self.compute_challenge_analysis()
        if len(challenge_df) > 0:
            lines.append("## Challenge Analysis")
            lines.append("")
            lines.append(
                "| Method | Challenge Rate | Challenged Acc | Unchallenged Acc | "
                "Avg Conf (Challenged) | Avg Conf (Unchallenged) |"
            )
            lines.append(
                "|--------|---------------|----------------|------------------|"
                "-----------------------|-------------------------|"
            )

            for _, row in challenge_df.iterrows():
                lines.append(
                    f"| {row['method']} | {row['challenge_rate']:.1%} | "
                    f"{row['challenged_accuracy']:.1%} | {row['unchallenged_accuracy']:.1%} | "
                    f"{row['avg_confidence_challenged']:.2f} | {row['avg_confidence_unchallenged']:.2f} |"
                )
            lines.append("")

        # Cost Efficiency
        efficiency_df = self.compute_cost_efficiency()
        if len(efficiency_df) > 0:
            lines.append("## Cost Efficiency")
            lines.append("")
            lines.append("| Method | Accuracy/$ | Correct/1K Tokens | Cost/Correct |")
            lines.append("|--------|------------|-------------------|--------------|")

            for _, row in efficiency_df.iterrows():
                acc_per_dollar = (
                    f"{row['accuracy_per_dollar']:.0f}%"
                    if row["accuracy_per_dollar"] < float("inf")
                    else "N/A"
                )
                cost_per_correct = (
                    f"${row['cost_per_correct']:.4f}"
                    if row["cost_per_correct"] < float("inf")
                    else "N/A"
                )
                lines.append(
                    f"| {row['method']} | {acc_per_dollar} | "
                    f"{row['correct_per_1k_tokens']:.1f} | {cost_per_correct} |"
                )
            lines.append("")

        # Statistical Tests
        if self.config.include_statistical_tests:
            sig_df = self.run_significance_tests()
            if len(sig_df) > 0:
                lines.append("## Statistical Significance Tests")
                lines.append("")
                lines.append(
                    f"Significance level: {(1 - self.config.confidence_level):.2f}"
                )
                lines.append("")
                lines.append("| Comparison | Test | Statistic | p-value | Significant |")
                lines.append("|------------|------|-----------|---------|-------------|")

                for _, row in sig_df.iterrows():
                    sig_str = "Yes" if row["is_significant"] else "No"
                    lines.append(
                        f"| {row['method1']} vs {row['method2']} | {row['test']} | "
                        f"{row['statistic']:.3f} | {row['p_value']:.4f} | {sig_str} |"
                    )
                lines.append("")

        # Error Analysis
        error_analysis = self.compute_error_analysis()
        if error_analysis["summary"]["total_problems"] > 0:
            lines.append("## Error Analysis")
            lines.append("")
            summary = error_analysis["summary"]
            lines.append(f"- **Total problems**: {summary['total_problems']}")
            lines.append(f"- **Unanimous correct**: {summary['unanimous_correct_count']} ({summary['unanimous_correct_count']/summary['total_problems']:.1%})")
            lines.append(f"- **Unanimous failures**: {summary['unanimous_failure_count']} ({summary['unanimous_failure_count']/summary['total_problems']:.1%})")
            lines.append(f"- **Potential ground truth errors**: {summary['potential_ground_truth_errors']}")
            lines.append(f"- **Divergent (methods disagree)**: {summary['divergent_count']} ({summary['divergent_count']/summary['total_problems']:.1%})")
            lines.append("")

            # Detail potential ground truth errors
            potential_errors = [f for f in error_analysis["unanimous_failures"] if f.get("potential_ground_truth_error")]
            if potential_errors:
                lines.append("### Potential Ground Truth Errors")
                lines.append("")
                lines.append("These problems were marked incorrect but ALL methods agreed on the same answer:")
                lines.append("")
                for item in potential_errors[:5]:  # Limit to 5
                    lines.append(f"#### {item['query_id']}")
                    lines.append("")
                    lines.append(f"**Problem**: {item['problem']}")
                    lines.append("")
                    lines.append(f"**Ground Truth**: `{item['ground_truth']}`")
                    lines.append("")
                    lines.append(f"**All Methods Answered**: `{item['unanimous_wrong_answer']}`")
                    lines.append("")
                if len(potential_errors) > 5:
                    lines.append(f"*...and {len(potential_errors) - 5} more*")
                    lines.append("")

            # Detail divergent cases (most interesting for analysis)
            if error_analysis["divergent"]:
                lines.append("### Divergent Results")
                lines.append("")
                lines.append("Problems where methods disagreed:")
                lines.append("")
                for item in error_analysis["divergent"][:5]:  # Limit to 5
                    lines.append(f"#### {item['query_id']}")
                    lines.append("")
                    lines.append(f"**Problem**: {item['problem']}")
                    lines.append("")
                    lines.append(f"**Ground Truth**: `{item['ground_truth']}`")
                    lines.append("")
                    lines.append("| Method | Answer | Correct |")
                    lines.append("|--------|--------|---------|")
                    for method, result in item["method_results"].items():
                        correct_str = "Yes" if result["correct"] else "No"
                        lines.append(f"| {method} | `{result['answer']}` | {correct_str} |")
                    lines.append("")
                if len(error_analysis["divergent"]) > 5:
                    lines.append(f"*...and {len(error_analysis['divergent']) - 5} more*")
                    lines.append("")

        # Adjudication Analysis
        adj_analysis = self.compute_adjudication_analysis()
        if adj_analysis["summary"].get("has_adjudication_data", False):
            lines.append("## Adjudication Analysis")
            lines.append("")

            summary = adj_analysis["summary"]
            lines.append(f"**Total Adjudications**: {summary['total_adjudications']}")
            lines.append("")
            lines.append("### Outcome Distribution")
            lines.append("")
            lines.append("| Outcome | Count | Rate |")
            lines.append("|---------|-------|------|")
            lines.append(f"| Accept (defender wins) | {adj_analysis['outcome_distribution']['accept']} | {summary['accept_rate']:.1%} |")
            lines.append(f"| Revise (partial) | {adj_analysis['outcome_distribution']['revise']} | {summary['revise_rate']:.1%} |")
            lines.append(f"| Replace (challenger wins) | {adj_analysis['outcome_distribution']['replace']} | {summary['replace_rate']:.1%} |")
            lines.append("")

            lines.append("### Scores")
            lines.append("")
            lines.append(f"- **Average Challenger Score**: {summary['avg_challenger_score']:.2f}")
            lines.append(f"- **Average Defender Score**: {summary['avg_defender_score']:.2f}")
            lines.append("")

            if "accuracy_by_decision" in summary:
                lines.append("### Accuracy by Decision")
                lines.append("")
                lines.append("| Decision | Accuracy |")
                lines.append("|----------|----------|")
                for decision, acc in summary["accuracy_by_decision"].items():
                    lines.append(f"| {decision.capitalize()} | {acc:.1%} |")
                lines.append("")

            # Show bias stats if available
            if adj_analysis["bias_stats"]:
                lines.append("### Moderator Bias Detection")
                lines.append("")
                for method, stats in adj_analysis["bias_stats"].items():
                    lines.append(f"#### {method}")
                    lines.append("")
                    lines.append(f"- **Total Adjudications**: {stats['total_adjudications']}")
                    lines.append(f"- **Challenger Win Rate**: {stats['challenger_win_rate']:.1%}")
                    lines.append(f"- **Defender Win Rate**: {stats['defender_win_rate']:.1%}")
                    lines.append(f"- **Revision Rate**: {stats['revision_rate']:.1%}")
                    if stats["is_biased"]:
                        lines.append(f"- **⚠️ BIAS DETECTED**: Moderator favors {stats['bias_direction']}")
                    else:
                        lines.append("- **No significant bias detected**")
                    lines.append("")

        # Visualization placeholders (for markdown, just note that figures are saved)
        if self.config.include_visualizations:
            lines.append("## Visualizations")
            lines.append("")
            lines.append("Figures saved to output directory:")
            lines.append("")
            for name in [
                "accuracy_comparison",
                "cost_vs_accuracy",
                "challenge_rate",
                "latency_distribution",
                "accuracy_by_difficulty",
                "adjudication_outcomes",
            ]:
                lines.append(f"- `{name}.png`")
            lines.append("")

        return "\n".join(lines)

    def generate_html(self) -> str:
        """Generate HTML report with embedded charts.

        Returns:
            HTML formatted report string
        """
        # Generate all figures
        if self.config.include_visualizations:
            self.plot_accuracy_comparison()
            self.plot_cost_vs_accuracy()
            self.plot_challenge_rate()
            self.plot_latency_distribution()
            self.plot_accuracy_by_difficulty()
            self.plot_adjudication_outcomes()

        html_parts = []

        # HTML header
        html_parts.append(
            """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            line-height: 1.6;
            color: #333;
        }}
        h1, h2, h3 {{
            color: #1a1a1a;
            border-bottom: 2px solid #eee;
            padding-bottom: 8px;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #f5f5f5;
            font-weight: 600;
        }}
        tr:nth-child(even) {{
            background-color: #fafafa;
        }}
        tr:hover {{
            background-color: #f0f0f0;
        }}
        .figure {{
            margin: 20px 0;
            text-align: center;
        }}
        .figure img {{
            max-width: 100%;
            border: 1px solid #ddd;
            border-radius: 4px;
        }}
        .metadata {{
            background-color: #f9f9f9;
            padding: 15px;
            border-radius: 4px;
            margin: 10px 0;
        }}
        .significant {{ color: #2e7d32; font-weight: bold; }}
        .not-significant {{ color: #757575; }}
        .timestamp {{
            color: #666;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
""".format(
                title=self.config.title
            )
        )

        # Title and timestamp
        html_parts.append(f"<h1>{self.config.title}</h1>")
        html_parts.append(
            f"<p class='timestamp'>Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}</p>"
        )
        html_parts.append(f"<p>Source: <code>{self.results_path}</code></p>")

        # Metadata
        if self.metadata:
            html_parts.append("<h2>Experiment Metadata</h2>")
            html_parts.append("<div class='metadata'>")
            for key, value in self.metadata.items():
                if not key.startswith("pandas"):
                    html_parts.append(f"<strong>{key}:</strong> {value}<br>")
            html_parts.append("</div>")

        # Method Comparison Table
        html_parts.append("<h2>Method Comparison</h2>")
        summary = self.compute_method_summary()
        if len(summary) > 0:
            html_parts.append("<table>")
            html_parts.append(
                "<tr><th>Method</th><th>Accuracy</th><th>95% CI</th>"
                "<th>Avg Tokens</th><th>Avg Cost</th><th>Avg Latency</th>"
                "<th>Challenge Rate</th></tr>"
            )
            for _, row in summary.iterrows():
                ci_str = f"[{row['accuracy_ci_lower']:.1%}, {row['accuracy_ci_upper']:.1%}]"
                challenge_str = f"{row['challenge_rate']:.1%}" if row["challenge_rate"] > 0 else "-"
                html_parts.append(
                    f"<tr><td>{row['method']}</td><td>{row['accuracy']:.1%}</td>"
                    f"<td>{ci_str}</td><td>{row['avg_tokens']:,.0f}</td>"
                    f"<td>${row['avg_cost']:.4f}</td>"
                    f"<td>{row['avg_latency_ms'] / 1000:.2f}s</td>"
                    f"<td>{challenge_str}</td></tr>"
                )
            html_parts.append("</table>")

        # Accuracy Comparison Figure
        if "accuracy_comparison" in self.figures:
            html_parts.append("<h2>Accuracy Comparison</h2>")
            html_parts.append("<div class='figure'>")
            img_data = self._fig_to_base64(self.figures["accuracy_comparison"])
            html_parts.append(f"<img src='data:image/png;base64,{img_data}' alt='Accuracy Comparison'>")
            html_parts.append("</div>")

        # Cost vs Accuracy Figure
        if "cost_vs_accuracy" in self.figures:
            html_parts.append("<h2>Cost vs Accuracy Trade-off</h2>")
            html_parts.append("<div class='figure'>")
            img_data = self._fig_to_base64(self.figures["cost_vs_accuracy"])
            html_parts.append(f"<img src='data:image/png;base64,{img_data}' alt='Cost vs Accuracy'>")
            html_parts.append("</div>")

        # Category Breakdown
        category_df = self.compute_category_breakdown()
        if len(category_df) > 0:
            html_parts.append("<h2>Accuracy by Category</h2>")
            html_parts.append("<table>")
            html_parts.append("<tr><th>Category</th><th>Method</th><th>Accuracy</th><th>Count</th></tr>")
            for _, row in category_df.iterrows():
                html_parts.append(
                    f"<tr><td>{row['category']}</td><td>{row['method']}</td>"
                    f"<td>{row['accuracy']:.1%}</td><td>{row['count']}</td></tr>"
                )
            html_parts.append("</table>")

        # Challenge Analysis
        challenge_df = self.compute_challenge_analysis()
        if len(challenge_df) > 0:
            html_parts.append("<h2>Challenge Analysis</h2>")
            html_parts.append("<table>")
            html_parts.append(
                "<tr><th>Method</th><th>Challenge Rate</th><th>Challenged Acc</th>"
                "<th>Unchallenged Acc</th><th>Avg Conf (Challenged)</th>"
                "<th>Avg Conf (Unchallenged)</th></tr>"
            )
            for _, row in challenge_df.iterrows():
                html_parts.append(
                    f"<tr><td>{row['method']}</td><td>{row['challenge_rate']:.1%}</td>"
                    f"<td>{row['challenged_accuracy']:.1%}</td>"
                    f"<td>{row['unchallenged_accuracy']:.1%}</td>"
                    f"<td>{row['avg_confidence_challenged']:.2f}</td>"
                    f"<td>{row['avg_confidence_unchallenged']:.2f}</td></tr>"
                )
            html_parts.append("</table>")

            # Challenge Rate Figure
            if "challenge_rate" in self.figures:
                html_parts.append("<div class='figure'>")
                img_data = self._fig_to_base64(self.figures["challenge_rate"])
                html_parts.append(f"<img src='data:image/png;base64,{img_data}' alt='Challenge Rate'>")
                html_parts.append("</div>")

        # Cost Efficiency
        efficiency_df = self.compute_cost_efficiency()
        if len(efficiency_df) > 0:
            html_parts.append("<h2>Cost Efficiency</h2>")
            html_parts.append("<table>")
            html_parts.append(
                "<tr><th>Method</th><th>Accuracy/$</th><th>Correct/1K Tokens</th>"
                "<th>Cost/Correct</th></tr>"
            )
            for _, row in efficiency_df.iterrows():
                acc_per_dollar = (
                    f"{row['accuracy_per_dollar']:.0f}%"
                    if row["accuracy_per_dollar"] < float("inf")
                    else "N/A"
                )
                cost_per_correct = (
                    f"${row['cost_per_correct']:.4f}"
                    if row["cost_per_correct"] < float("inf")
                    else "N/A"
                )
                html_parts.append(
                    f"<tr><td>{row['method']}</td><td>{acc_per_dollar}</td>"
                    f"<td>{row['correct_per_1k_tokens']:.1f}</td>"
                    f"<td>{cost_per_correct}</td></tr>"
                )
            html_parts.append("</table>")

        # Latency Distribution Figure
        if "latency_distribution" in self.figures:
            html_parts.append("<h2>Latency Distribution</h2>")
            html_parts.append("<div class='figure'>")
            img_data = self._fig_to_base64(self.figures["latency_distribution"])
            html_parts.append(f"<img src='data:image/png;base64,{img_data}' alt='Latency Distribution'>")
            html_parts.append("</div>")

        # Accuracy by Difficulty Figure
        if "accuracy_by_difficulty" in self.figures:
            html_parts.append("<h2>Accuracy by Difficulty</h2>")
            html_parts.append("<div class='figure'>")
            img_data = self._fig_to_base64(self.figures["accuracy_by_difficulty"])
            html_parts.append(f"<img src='data:image/png;base64,{img_data}' alt='Accuracy by Difficulty'>")
            html_parts.append("</div>")

        # Statistical Tests
        if self.config.include_statistical_tests:
            sig_df = self.run_significance_tests()
            if len(sig_df) > 0:
                html_parts.append("<h2>Statistical Significance Tests</h2>")
                html_parts.append(f"<p>Significance level: {(1 - self.config.confidence_level):.2f}</p>")
                html_parts.append("<table>")
                html_parts.append(
                    "<tr><th>Comparison</th><th>Test</th><th>Statistic</th>"
                    "<th>p-value</th><th>Significant</th></tr>"
                )
                for _, row in sig_df.iterrows():
                    sig_class = "significant" if row["is_significant"] else "not-significant"
                    sig_str = "Yes" if row["is_significant"] else "No"
                    html_parts.append(
                        f"<tr><td>{row['method1']} vs {row['method2']}</td>"
                        f"<td>{row['test']}</td><td>{row['statistic']:.3f}</td>"
                        f"<td>{row['p_value']:.4f}</td>"
                        f"<td class='{sig_class}'>{sig_str}</td></tr>"
                    )
                html_parts.append("</table>")

        # Close HTML
        html_parts.append("</body></html>")

        return "\n".join(html_parts)

    def save_figures(self) -> List[Path]:
        """Save all generated figures as PNG files.

        Returns:
            List of saved file paths
        """
        saved = []
        output_dir = self.config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        for name, fig in self.figures.items():
            path = output_dir / f"{name}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            saved.append(path)
            plt.close(fig)

        return saved

    def save_report(self, format: str = "both") -> List[Path]:
        """Save report in specified format(s).

        Args:
            format: "markdown", "html", or "both"

        Returns:
            List of saved file paths
        """
        saved = []
        output_dir = self.config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        if format in ("markdown", "both"):
            md_path = output_dir / "report.md"
            md_content = self.generate_markdown()
            md_path.write_text(md_content)
            saved.append(md_path)

        if format in ("html", "both"):
            html_path = output_dir / "report.html"
            html_content = self.generate_html()
            html_path.write_text(html_content)
            saved.append(html_path)

        # Save figures if visualizations enabled
        if self.config.include_visualizations:
            # Generate figures if not already generated
            if not self.figures:
                self.plot_accuracy_comparison()
                self.plot_cost_vs_accuracy()
                self.plot_challenge_rate()
                self.plot_latency_distribution()
                self.plot_accuracy_by_difficulty()
                self.plot_adjudication_outcomes()
            saved.extend(self.save_figures())

        return saved

    def generate(self, format: str = "both") -> None:
        """Generate full report with all components.

        Args:
            format: Report format - "markdown", "html", or "both"

        Generates reports in specified format, saves figures,
        and prints summary to console.
        """
        print(f"Generating report from: {self.results_path}")
        print(f"Output directory: {self.config.output_dir}")
        print()

        # Generate and save reports
        saved_files = self.save_report(format=format)

        # Print summary to console
        print("=" * 60)
        print(f"  {self.config.title}")
        print("=" * 60)
        print()

        summary = self.compute_method_summary()
        if len(summary) > 0:
            print("Method Summary:")
            print("-" * 60)
            for _, row in summary.iterrows():
                print(f"  {row['method']:20} | Accuracy: {row['accuracy']:.1%} | "
                      f"Tokens: {row['avg_tokens']:,.0f} | Cost: ${row['avg_cost']:.4f}")
            print()

        challenge_df = self.compute_challenge_analysis()
        if len(challenge_df) > 0:
            print("Challenge Analysis:")
            print("-" * 60)
            for _, row in challenge_df.iterrows():
                if row["challenge_rate"] > 0:
                    print(f"  {row['method']:20} | Rate: {row['challenge_rate']:.1%} | "
                          f"Success when challenged: {row['challenged_accuracy']:.1%}")
            print()

        if self.config.include_statistical_tests:
            sig_df = self.run_significance_tests()
            if len(sig_df) > 0:
                print("Statistical Tests:")
                print("-" * 60)
                for _, row in sig_df.iterrows():
                    sig_marker = "*" if row["is_significant"] else " "
                    print(f"  {sig_marker} {row['method1']} vs {row['method2']}: "
                          f"p={row['p_value']:.4f}")
                print()

        print("Saved files:")
        for path in saved_files:
            print(f"  - {path}")
        print()

    def print_summary(self) -> None:
        """Print summary statistics to console."""
        summary = self.compute_method_summary()

        print("\n" + "=" * 70)
        print(f"  EXPERIMENT RESULTS SUMMARY")
        print("=" * 70)
        print(f"\nSource: {self.results_path}")
        print(f"Total records: {len(self.df)}")
        print()

        if len(summary) > 0:
            print("Method Comparison:")
            print("-" * 70)
            print(f"{'Method':<20} {'Accuracy':>10} {'Tokens':>12} {'Cost':>10} {'Latency':>10}")
            print("-" * 70)

            for _, row in summary.iterrows():
                print(
                    f"{row['method']:<20} {row['accuracy']:>10.1%} "
                    f"{row['avg_tokens']:>12,.0f} ${row['avg_cost']:>9.4f} "
                    f"{row['avg_latency_ms'] / 1000:>9.2f}s"
                )
            print()

        # Error analysis summary
        error_analysis = self.compute_error_analysis()
        if error_analysis["summary"]["total_problems"] > 0:
            s = error_analysis["summary"]
            print("Error Analysis:")
            print("-" * 70)
            print(f"  Unanimous correct:     {s['unanimous_correct_count']:>4} / {s['total_problems']} ({s['unanimous_correct_count']/s['total_problems']:.1%})")
            print(f"  Unanimous failures:    {s['unanimous_failure_count']:>4} / {s['total_problems']} ({s['unanimous_failure_count']/s['total_problems']:.1%})")
            if s['potential_ground_truth_errors'] > 0:
                print(f"  ⚠ Potential GT errors: {s['potential_ground_truth_errors']:>4} (all methods agreed on 'wrong' answer)")
            print(f"  Divergent:             {s['divergent_count']:>4} / {s['total_problems']} ({s['divergent_count']/s['total_problems']:.1%})")
            print()


def generate_report(
    results_path: str,
    output_dir: str = None,
    format: str = "both",
    title: str = "MAD Experiment Report",
    include_visualizations: bool = True,
    include_statistical_tests: bool = True,
    baseline_method: str = None,
) -> None:
    """CLI-friendly function to generate report.

    Args:
        results_path: Path to parquet results file
        output_dir: Output directory (defaults to results file directory)
        format: Report format - "markdown", "html", or "both"
        title: Report title
        include_visualizations: Whether to generate charts
        include_statistical_tests: Whether to run significance tests
        baseline_method: Baseline method for comparison tests
    """
    results_path = Path(results_path)

    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    if output_dir is None:
        output_dir = results_path.parent / "reports"
    else:
        output_dir = Path(output_dir)

    config = ReportConfig(
        output_dir=output_dir,
        title=title,
        include_visualizations=include_visualizations,
        include_statistical_tests=include_statistical_tests,
        baseline_method=baseline_method,
    )

    report = ExperimentReport(results_path, config)
    report.generate(format=format)


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate comprehensive reports from MAD experiment results"
    )
    parser.add_argument(
        "results_path",
        type=str,
        help="Path to parquet results file",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory for reports (default: results_dir/reports/)",
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        choices=["markdown", "html", "both"],
        default="both",
        help="Report format (default: both)",
    )
    parser.add_argument(
        "--title", "-t",
        type=str,
        default="MAD Experiment Report",
        help="Report title",
    )
    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Disable chart generation",
    )
    parser.add_argument(
        "--no-tests",
        action="store_true",
        help="Disable statistical significance tests",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Baseline method for significance tests",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print summary to console without saving files",
    )

    args = parser.parse_args()

    results_path = Path(args.results_path)

    if not results_path.exists():
        print(f"Error: Results file not found: {results_path}")
        return 1

    if args.summary_only:
        # Just print summary
        report = ExperimentReport(results_path)
        report.print_summary()
        return 0

    generate_report(
        results_path=args.results_path,
        output_dir=args.output,
        format=args.format,
        title=args.title,
        include_visualizations=not args.no_visualizations,
        include_statistical_tests=not args.no_tests,
        baseline_method=args.baseline,
    )

    return 0


if __name__ == "__main__":
    exit(main())
