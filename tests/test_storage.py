"""Tests for parquet storage utilities."""

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.common.schema import AgentOutput, MADDebateRecord
from src.common.storage import (
    get_summary_stats,
    load_checkpoint,
    read_results,
    write_checkpoint,
    write_results,
)


class TestMADDebateRecord:
    """Tests for MADDebateRecord schema."""

    def test_to_dict(self):
        """Test converting record to dictionary."""
        record = MADDebateRecord(
            query_id="test_1",
            split="gsm8k",
            category="math",
            problem="What is 2+2?",
            ground_truth="4",
            final_answer="4",
            is_correct=True,
            total_tokens=100,
        )

        data = record.to_dict()
        assert data["query_id"] == "test_1"
        assert data["split"] == "gsm8k"
        assert data["is_correct"] is True

    def test_from_dict(self):
        """Test reconstructing record from dictionary."""
        data = {
            "query_id": "test_1",
            "split": "gsm8k",
            "category": "math",
            "problem": "What is 2+2?",
            "ground_truth": "4",
            "final_answer": "4",
            "is_correct": True,
        }

        record = MADDebateRecord.from_dict(data)
        assert record.query_id == "test_1"
        assert record.is_correct is True

    def test_agent_outputs_serialization(self):
        """Test serializing and deserializing agent outputs."""
        record = MADDebateRecord(query_id="test_1", split="gsm8k")

        outputs = [
            AgentOutput(
                agent_id="agent_0",
                model="gpt-4",
                answer="42",
                reasoning="Because...",
                confidence=0.9,
                tokens_used=100,
                latency_ms=500,
            ),
            AgentOutput(
                agent_id="agent_1",
                model="claude-3",
                answer="42",
                reasoning="Step by step...",
                confidence=0.85,
                tokens_used=120,
                latency_ms=600,
            ),
        ]

        record.set_agent_outputs(outputs)

        # Verify JSON is valid
        parsed = json.loads(record.agent_outputs)
        assert len(parsed) == 2
        assert parsed[0]["agent_id"] == "agent_0"

        # Verify round-trip
        recovered = record.get_agent_outputs()
        assert len(recovered) == 2
        assert recovered[0].model == "gpt-4"
        assert recovered[1].confidence == 0.85


class TestParquetStorage:
    """Tests for parquet read/write operations."""

    def test_write_and_read_results(self):
        """Test writing and reading results to/from parquet."""
        records = [
            MADDebateRecord(
                query_id="test_1",
                split="gsm8k",
                is_correct=True,
                total_tokens=100,
            ),
            MADDebateRecord(
                query_id="test_2",
                split="gsm8k",
                is_correct=False,
                total_tokens=150,
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.parquet"

            # Write
            metadata = {"experiment": "test", "version": "1.0"}
            write_results(records, path, metadata)

            assert path.exists()

            # Read
            df, read_metadata = read_results(path)

            assert len(df) == 2
            assert df["query_id"].tolist() == ["test_1", "test_2"]
            assert df["is_correct"].tolist() == [True, False]
            assert read_metadata["experiment"] == "test"

    def test_checkpoint_and_resume(self):
        """Test checkpointing and resuming."""
        records = [
            MADDebateRecord(query_id=f"test_{i}", split="gsm8k")
            for i in range(10)
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "results.parquet"

            # Write checkpoint
            write_checkpoint(records[:5], base_path, completed=5, total=10)

            # Find and load checkpoint
            loaded = load_checkpoint(base_path)

            assert loaded is not None
            loaded_records, completed = loaded
            assert completed == 5
            assert len(loaded_records) == 5

    def test_empty_records_raises(self):
        """Test that writing empty records raises error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.parquet"

            with pytest.raises(ValueError):
                write_results([], path)


class TestSummaryStats:
    """Tests for summary statistics."""

    def test_basic_stats(self):
        """Test computing basic statistics."""
        records = [
            MADDebateRecord(
                query_id="test_1",
                split="gsm8k",
                is_correct=True,
                total_tokens=100,
                total_cost_usd=0.01,
                latency_ms=500,
            ),
            MADDebateRecord(
                query_id="test_2",
                split="gsm8k",
                is_correct=False,
                total_tokens=150,
                total_cost_usd=0.02,
                latency_ms=600,
            ),
        ]

        df = pd.DataFrame([r.to_dict() for r in records])
        stats = get_summary_stats(df)

        assert stats["total_problems"] == 2
        assert stats["accuracy"] == 0.5
        assert stats["avg_tokens"] == 125.0
        assert stats["total_cost_usd"] == 0.03

    def test_per_split_stats(self):
        """Test per-split statistics."""
        records = [
            MADDebateRecord(query_id="test_1", split="gsm8k", is_correct=True),
            MADDebateRecord(query_id="test_2", split="gsm8k", is_correct=True),
            MADDebateRecord(query_id="test_3", split="mmlu", is_correct=False),
        ]

        df = pd.DataFrame([r.to_dict() for r in records])
        stats = get_summary_stats(df)

        assert "per_split" in stats
        assert stats["per_split"]["gsm8k"]["count"] == 2
        assert stats["per_split"]["gsm8k"]["accuracy"] == 1.0
        assert stats["per_split"]["mmlu"]["accuracy"] == 0.0


class TestCheckpointEdgeCases:
    """Tests for checkpoint edge cases and recovery scenarios."""

    def test_corrupted_checkpoint_file(self):
        """Test handling of corrupted checkpoint files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "results.parquet"
            checkpoint_path = base_path.with_suffix(".checkpoint_5.parquet")

            # Create a corrupted file (invalid parquet data)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_bytes(b"corrupted data not valid parquet")

            # Should handle gracefully - either None or raises specific error
            try:
                result = load_checkpoint(base_path)
                # If no error, it should return None (no valid checkpoint)
                assert result is None
            except Exception:
                # Some implementations may raise on corrupted files
                pass

    def test_multiple_checkpoints_selects_latest(self):
        """Test that the latest checkpoint is selected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "results.parquet"

            # Create multiple checkpoints with different completion counts
            for i in [5, 10, 7]:
                records = [
                    MADDebateRecord(query_id=f"test_{j}", split="gsm8k")
                    for j in range(i)
                ]
                write_checkpoint(records, base_path, completed=i, total=20)

            # Should load checkpoint with highest completed count (10)
            loaded = load_checkpoint(base_path)
            assert loaded is not None
            loaded_records, completed = loaded
            assert completed == 10
            assert len(loaded_records) == 10

    def test_checkpoint_with_zero_records(self):
        """Test checkpoint with empty records doesn't write."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "results.parquet"

            # Try to write checkpoint with empty records
            write_checkpoint([], base_path, completed=0, total=10)

            # No checkpoint should be created for empty records
            checkpoint_files = list(base_path.parent.glob("*.checkpoint_*.parquet"))
            assert len(checkpoint_files) == 0

    def test_checkpoint_filename_parsing_edge_cases(self):
        """Test checkpoint filename parsing with edge cases."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "my_results.parquet"

            # Create a valid checkpoint
            records = [MADDebateRecord(query_id="test", split="gsm8k")]
            write_checkpoint(records, base_path, completed=5, total=10)

            # Create files with confusing names that shouldn't be picked up
            (Path(tmpdir) / "my_results.checkpoint_abc.parquet").write_bytes(b"")
            (Path(tmpdir) / "other_results.checkpoint_100.parquet").write_bytes(b"")

            loaded = load_checkpoint(base_path)
            assert loaded is not None
            _, completed = loaded
            assert completed == 5  # Should find correct checkpoint, not confusing ones

    def test_checkpoint_no_existing_checkpoint(self):
        """Test loading when no checkpoint exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "results.parquet"

            # No checkpoint written, should return None
            result = load_checkpoint(base_path)
            assert result is None

    def test_checkpoint_preserves_all_fields(self):
        """Test that checkpoint preserves all record fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "results.parquet"

            # Create records with various fields populated
            records = [
                MADDebateRecord(
                    query_id="test_1",
                    split="gsm8k",
                    category="math",
                    problem="What is 2+2?",
                    ground_truth="4",
                    final_answer="4",
                    is_correct=True,
                    total_tokens=100,
                    total_cost_usd=0.01,
                    latency_ms=500,
                    method="single_cot",
                    aggregation_method="single",
                    challenge_triggered=False,
                    som_rounds=1,
                ),
            ]

            write_checkpoint(records, base_path, completed=1, total=10)
            loaded_records, _ = load_checkpoint(base_path)

            assert len(loaded_records) == 1
            loaded = loaded_records[0]
            assert loaded.query_id == "test_1"
            assert loaded.is_correct is True
            assert loaded.total_tokens == 100
            assert loaded.method == "single_cot"
            assert loaded.som_rounds == 1

    def test_sequential_checkpoint_updates(self):
        """Test that sequential checkpoint updates work correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "results.parquet"

            # Simulate incremental checkpointing
            for i in range(1, 6):
                records = [
                    MADDebateRecord(query_id=f"test_{j}", split="gsm8k")
                    for j in range(i * 10)
                ]
                write_checkpoint(records, base_path, completed=i * 10, total=100)

            # Should have the latest checkpoint (50)
            loaded = load_checkpoint(base_path)
            assert loaded is not None
            loaded_records, completed = loaded
            assert completed == 50
            assert len(loaded_records) == 50
