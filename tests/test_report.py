"""Tests for the report generation module."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.common.schema import MADDebateRecord
from src.common.storage import write_results
from src.evaluation.report import (
    ExperimentReport,
    ReportConfig,
    generate_report,
)


@pytest.fixture
def sample_records():
    """Create sample debate records for testing.

    All methods use the same query_ids (q0-q19) to enable paired comparisons
    like McNemar's test.
    """
    records = []

    # Method 1: single_cot - baseline method
    for i in range(20):
        records.append(
            MADDebateRecord(
                query_id=f"q{i}",  # Same query_id across methods for paired tests
                split="gsm8k",
                category="arithmetic" if i < 10 else "algebra",
                problem=f"Problem {i}",
                ground_truth="42",
                method="single_cot",
                final_answer="42" if i < 17 else "wrong",
                is_correct=i < 17,  # 85% accuracy
                total_tokens=1000 + i * 10,
                total_cost_usd=0.02,
                latency_ms=1200 + i * 50,
                challenge_triggered=False,
                som_synthesis_confidence=0.0,
            )
        )

    # Method 2: hybrid_mad - higher accuracy, higher cost
    for i in range(20):
        records.append(
            MADDebateRecord(
                query_id=f"q{i}",  # Same query_id across methods for paired tests
                split="gsm8k",
                category="arithmetic" if i < 10 else "algebra",
                problem=f"Problem {i}",
                ground_truth="42",
                method="hybrid_mad",
                final_answer="42" if i < 18 else "wrong",
                is_correct=i < 18,  # 90% accuracy
                total_tokens=5000 + i * 100,
                total_cost_usd=0.08,
                latency_ms=2500 + i * 100,
                challenge_triggered=i % 3 == 0,  # ~33% challenge rate
                som_synthesis_confidence=0.7 + (i % 5) * 0.05,
            )
        )

    # Method 3: self_consistency - middle ground
    for i in range(20):
        records.append(
            MADDebateRecord(
                query_id=f"q{i}",  # Same query_id across methods for paired tests
                split="gsm8k",
                category="arithmetic" if i < 10 else "algebra",
                problem=f"Problem {i}",
                ground_truth="42",
                method="self_consistency",
                final_answer="42" if i < 17 else "wrong",
                is_correct=i < 17,  # 85% accuracy
                total_tokens=5000 + i * 50,
                total_cost_usd=0.10,
                latency_ms=5000 + i * 100,
                challenge_triggered=False,
                som_synthesis_confidence=0.0,
            )
        )

    return records


@pytest.fixture
def results_parquet(sample_records, tmp_path):
    """Create a temporary parquet file with sample records."""
    parquet_path = tmp_path / "test_results.parquet"
    metadata = {
        "experiment": "test_experiment",
        "model": "test-model",
        "split": "gsm8k",
    }
    write_results(sample_records, parquet_path, metadata)
    return parquet_path


class TestReportConfig:
    """Tests for ReportConfig."""

    def test_default_config(self, tmp_path):
        """Test default configuration values."""
        config = ReportConfig(output_dir=tmp_path)
        assert config.title == "MAD Experiment Report"
        assert config.include_visualizations is True
        assert config.include_statistical_tests is True
        assert config.confidence_level == 0.95

    def test_custom_config(self, tmp_path):
        """Test custom configuration."""
        config = ReportConfig(
            output_dir=tmp_path,
            title="Custom Report",
            include_visualizations=False,
            include_statistical_tests=False,
            confidence_level=0.90,
        )
        assert config.title == "Custom Report"
        assert config.include_visualizations is False
        assert config.confidence_level == 0.90


class TestExperimentReport:
    """Tests for ExperimentReport class."""

    def test_init(self, results_parquet):
        """Test report initialization."""
        report = ExperimentReport(results_parquet)
        assert report.df is not None
        assert len(report.df) == 60  # 20 records per method * 3 methods
        assert "experiment" in report.metadata

    def test_compute_method_summary(self, results_parquet):
        """Test method summary computation."""
        report = ExperimentReport(results_parquet)
        summary = report.compute_method_summary()

        assert len(summary) == 3
        assert set(summary["method"].tolist()) == {"single_cot", "hybrid_mad", "self_consistency"}

        # Check single_cot accuracy
        cot_row = summary[summary["method"] == "single_cot"].iloc[0]
        assert cot_row["accuracy"] == pytest.approx(0.85, abs=0.01)
        assert cot_row["total_problems"] == 20

        # Check hybrid_mad accuracy
        hybrid_row = summary[summary["method"] == "hybrid_mad"].iloc[0]
        assert hybrid_row["accuracy"] == pytest.approx(0.90, abs=0.01)
        assert hybrid_row["challenge_rate"] > 0

    def test_compute_category_breakdown(self, results_parquet):
        """Test category breakdown computation."""
        report = ExperimentReport(results_parquet)
        breakdown = report.compute_category_breakdown()

        assert len(breakdown) > 0
        assert "arithmetic" in breakdown["category"].values
        assert "algebra" in breakdown["category"].values

    def test_compute_challenge_analysis(self, results_parquet):
        """Test challenge analysis computation."""
        report = ExperimentReport(results_parquet)
        analysis = report.compute_challenge_analysis()

        assert len(analysis) > 0

        # hybrid_mad should have non-zero challenge rate
        hybrid_analysis = analysis[analysis["method"] == "hybrid_mad"]
        if len(hybrid_analysis) > 0:
            assert hybrid_analysis.iloc[0]["challenge_rate"] > 0

    def test_compute_cost_efficiency(self, results_parquet):
        """Test cost efficiency computation."""
        report = ExperimentReport(results_parquet)
        efficiency = report.compute_cost_efficiency()

        assert len(efficiency) == 3
        assert "accuracy_per_dollar" in efficiency.columns
        assert "correct_per_1k_tokens" in efficiency.columns
        assert "cost_per_correct" in efficiency.columns

    def test_compute_confidence_intervals(self, results_parquet):
        """Test confidence interval computation."""
        report = ExperimentReport(results_parquet)
        ci_df = report.compute_confidence_intervals()

        assert len(ci_df) == 3
        assert "accuracy_ci_lower" in ci_df.columns
        assert "accuracy_ci_upper" in ci_df.columns

        # CI should contain the point estimate
        for _, row in ci_df.iterrows():
            assert row["accuracy_ci_lower"] <= row["accuracy"]
            assert row["accuracy_ci_upper"] >= row["accuracy"]

    def test_run_significance_tests(self, results_parquet):
        """Test statistical significance tests."""
        config = ReportConfig(
            output_dir=results_parquet.parent,
            baseline_method="single_cot",
        )
        report = ExperimentReport(results_parquet, config)
        sig_df = report.run_significance_tests()

        # Should have tests for hybrid_mad and self_consistency vs baseline
        assert len(sig_df) == 2
        assert "p_value" in sig_df.columns
        assert "is_significant" in sig_df.columns

    def test_wilson_confidence_interval(self, results_parquet):
        """Test Wilson score interval calculation."""
        report = ExperimentReport(results_parquet)

        # Test with 50% success rate
        lower, upper = report._wilson_confidence_interval(50, 100, 0.95)
        assert lower < 0.5 < upper
        assert lower > 0.3
        assert upper < 0.7

        # Test edge cases
        lower, upper = report._wilson_confidence_interval(0, 100, 0.95)
        assert lower == 0.0
        assert upper > 0

        lower, upper = report._wilson_confidence_interval(100, 100, 0.95)
        assert lower < 1.0
        # Use approx for floating point comparison
        assert upper == pytest.approx(1.0, abs=1e-9)

        # Empty case
        lower, upper = report._wilson_confidence_interval(0, 0, 0.95)
        assert lower == 0.0
        assert upper == 0.0


class TestVisualization:
    """Tests for visualization generation."""

    def test_plot_accuracy_comparison(self, results_parquet):
        """Test accuracy comparison plot generation."""
        report = ExperimentReport(results_parquet)
        fig = report.plot_accuracy_comparison()

        assert fig is not None
        assert "accuracy_comparison" in report.figures

    def test_plot_cost_vs_accuracy(self, results_parquet):
        """Test cost vs accuracy plot generation."""
        report = ExperimentReport(results_parquet)
        fig = report.plot_cost_vs_accuracy()

        assert fig is not None
        assert "cost_vs_accuracy" in report.figures

    def test_plot_latency_distribution(self, results_parquet):
        """Test latency distribution plot generation."""
        report = ExperimentReport(results_parquet)
        fig = report.plot_latency_distribution()

        assert fig is not None
        assert "latency_distribution" in report.figures

    def test_plot_challenge_rate(self, results_parquet):
        """Test challenge rate plot generation."""
        report = ExperimentReport(results_parquet)
        fig = report.plot_challenge_rate()

        assert fig is not None
        assert "challenge_rate" in report.figures


class TestReportGeneration:
    """Tests for report generation and saving."""

    def test_generate_markdown(self, results_parquet):
        """Test markdown report generation."""
        report = ExperimentReport(results_parquet)
        md = report.generate_markdown()

        assert "# MAD Experiment Report" in md
        assert "## Method Comparison" in md
        assert "single_cot" in md
        assert "hybrid_mad" in md

    def test_generate_html(self, results_parquet):
        """Test HTML report generation."""
        config = ReportConfig(
            output_dir=results_parquet.parent,
            include_visualizations=True,
        )
        report = ExperimentReport(results_parquet, config)
        html = report.generate_html()

        assert "<!DOCTYPE html>" in html
        assert "<table>" in html
        assert "single_cot" in html
        # Should have embedded images
        assert "data:image/png;base64" in html

    def test_save_report_markdown(self, results_parquet, tmp_path):
        """Test saving markdown report."""
        config = ReportConfig(
            output_dir=tmp_path,
            include_visualizations=False,
        )
        report = ExperimentReport(results_parquet, config)
        saved = report.save_report(format="markdown")

        assert len(saved) == 1
        assert saved[0].suffix == ".md"
        assert saved[0].exists()

    def test_save_report_html(self, results_parquet, tmp_path):
        """Test saving HTML report."""
        config = ReportConfig(
            output_dir=tmp_path,
            include_visualizations=False,
        )
        report = ExperimentReport(results_parquet, config)
        saved = report.save_report(format="html")

        assert len(saved) == 1
        assert saved[0].suffix == ".html"
        assert saved[0].exists()

    def test_save_report_both(self, results_parquet, tmp_path):
        """Test saving both report formats with visualizations."""
        config = ReportConfig(
            output_dir=tmp_path,
            include_visualizations=True,
        )
        report = ExperimentReport(results_parquet, config)
        saved = report.save_report(format="both")

        # Should have md, html, and 6 PNG files (including adjudication_outcomes)
        assert len(saved) >= 2

        md_files = [f for f in saved if f.suffix == ".md"]
        html_files = [f for f in saved if f.suffix == ".html"]
        png_files = [f for f in saved if f.suffix == ".png"]

        assert len(md_files) == 1
        assert len(html_files) == 1
        assert len(png_files) == 6

    def test_save_figures(self, results_parquet, tmp_path):
        """Test saving figures as PNG files."""
        config = ReportConfig(output_dir=tmp_path)
        report = ExperimentReport(results_parquet, config)

        # Generate figures first
        report.plot_accuracy_comparison()
        report.plot_cost_vs_accuracy()

        saved = report.save_figures()

        assert len(saved) == 2
        for path in saved:
            assert path.exists()
            assert path.suffix == ".png"


class TestGenerateReportFunction:
    """Tests for the CLI-friendly generate_report function."""

    def test_generate_report_basic(self, results_parquet, tmp_path):
        """Test basic report generation via function."""
        output_dir = tmp_path / "reports"

        generate_report(
            results_path=str(results_parquet),
            output_dir=str(output_dir),
            include_visualizations=False,  # Faster for testing
        )

        assert output_dir.exists()
        assert (output_dir / "report.md").exists()
        assert (output_dir / "report.html").exists()

    def test_generate_report_markdown_only(self, results_parquet, tmp_path):
        """Test markdown-only report generation."""
        output_dir = tmp_path / "reports"

        generate_report(
            results_path=str(results_parquet),
            output_dir=str(output_dir),
            format="markdown",
            include_visualizations=False,
        )

        assert (output_dir / "report.md").exists()
        # HTML should not exist
        assert not (output_dir / "report.html").exists()

    def test_generate_report_file_not_found(self, tmp_path):
        """Test error handling for missing file."""
        with pytest.raises(FileNotFoundError):
            generate_report(
                results_path=str(tmp_path / "nonexistent.parquet"),
            )


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_results(self, tmp_path):
        """Test handling of minimal records."""
        # Create minimal record
        records = [
            MADDebateRecord(
                query_id="q1",
                split="test",
                is_correct=True,
                total_tokens=100,
                total_cost_usd=0.01,
                latency_ms=100,
            )
        ]

        parquet_path = tmp_path / "minimal.parquet"
        write_results(records, parquet_path)

        report = ExperimentReport(parquet_path)
        summary = report.compute_method_summary()

        # Should handle single record gracefully
        assert len(summary) == 1

    def test_single_method(self, tmp_path):
        """Test with only one method."""
        records = []
        for i in range(10):
            records.append(
                MADDebateRecord(
                    query_id=f"q{i}",
                    split="test",
                    method="single_method",
                    is_correct=i < 8,
                    total_tokens=1000,
                    total_cost_usd=0.01,
                    latency_ms=100,
                )
            )

        parquet_path = tmp_path / "single_method.parquet"
        write_results(records, parquet_path)

        report = ExperimentReport(parquet_path)
        summary = report.compute_method_summary()

        assert len(summary) == 1
        assert summary.iloc[0]["method"] == "single_method"

        # Significance tests should return empty since only one method
        sig_df = report.run_significance_tests()
        assert len(sig_df) == 0

    def test_missing_fields(self, tmp_path):
        """Test handling of records with minimal fields."""
        records = []
        for i in range(5):
            records.append(
                MADDebateRecord(
                    query_id=f"q{i}",
                    split="test",
                    # Many fields left as defaults
                )
            )

        parquet_path = tmp_path / "minimal_fields.parquet"
        write_results(records, parquet_path)

        report = ExperimentReport(parquet_path)

        # Should not raise errors
        summary = report.compute_method_summary()
        category = report.compute_category_breakdown()
        challenge = report.compute_challenge_analysis()
        efficiency = report.compute_cost_efficiency()

        # Category should be empty since no categories
        assert len(category) == 0

    def test_no_challenges(self, tmp_path):
        """Test with no challenge triggers."""
        records = []
        for i in range(10):
            records.append(
                MADDebateRecord(
                    query_id=f"q{i}",
                    split="test",
                    method="test_method",
                    is_correct=True,
                    total_tokens=1000,
                    challenge_triggered=False,
                )
            )

        parquet_path = tmp_path / "no_challenges.parquet"
        write_results(records, parquet_path)

        report = ExperimentReport(parquet_path)
        analysis = report.compute_challenge_analysis()

        assert len(analysis) == 1
        assert analysis.iloc[0]["challenge_rate"] == 0.0


class TestPrintSummary:
    """Tests for console output."""

    def test_print_summary(self, results_parquet, capsys):
        """Test that print_summary produces output."""
        report = ExperimentReport(results_parquet)
        report.print_summary()

        captured = capsys.readouterr()
        assert "EXPERIMENT RESULTS SUMMARY" in captured.out
        assert "single_cot" in captured.out
        assert "hybrid_mad" in captured.out
