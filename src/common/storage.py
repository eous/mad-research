"""Parquet storage utilities for MAD research results.

Provides functions for:
- Writing results to parquet with experiment metadata
- Reading results and metadata from parquet
- Checkpointing for crash recovery
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .schema import MADDebateRecord


def write_results(
    records: List[MADDebateRecord],
    path: Path,
    metadata: Dict[str, str] | None = None,
) -> None:
    """Write results to parquet with experiment metadata.

    Args:
        records: List of MADDebateRecord objects
        path: Output path for parquet file
        metadata: Optional experiment metadata to embed in schema
    """
    if not records:
        raise ValueError("Cannot write empty records list")

    # Convert records to dicts
    data = [r.to_dict() for r in records]

    # Create DataFrame and convert to PyArrow table
    df = pd.DataFrame(data)
    table = pa.Table.from_pandas(df)

    # Add metadata to schema
    if metadata:
        # Add generation timestamp if not present
        if "generated_at" not in metadata:
            metadata["generated_at"] = datetime.now(timezone.utc).isoformat()

        # Encode metadata as bytes
        existing_meta = table.schema.metadata or {}
        combined_meta = {
            **existing_meta,
            **{k.encode(): v.encode() for k, v in metadata.items()},
        }
        table = table.replace_schema_metadata(combined_meta)

    # Ensure parent directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write to parquet
    pq.write_table(table, path)


def read_results(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Read results and metadata from parquet.

    Args:
        path: Path to parquet file

    Returns:
        Tuple of (DataFrame, metadata dict)
    """
    # Read table
    table = pq.read_table(path)

    # Extract metadata
    metadata = {}
    if table.schema.metadata:
        for key, value in table.schema.metadata.items():
            key_str = key.decode() if isinstance(key, bytes) else key
            value_str = value.decode() if isinstance(value, bytes) else value
            metadata[key_str] = value_str

    # Convert to DataFrame
    df = table.to_pandas()

    return df, metadata


def write_checkpoint(
    records: List[MADDebateRecord],
    path: Path,
    completed: int,
    total: int,
) -> None:
    """Write checkpoint during long-running experiments.

    Args:
        records: Current list of completed records
        path: Base output path (checkpoint suffix will be added)
        completed: Number of completed problems
        total: Total number of problems
    """
    if not records:
        return

    # Generate checkpoint filename
    checkpoint_path = path.with_suffix(f".checkpoint_{completed}.parquet")

    metadata = {
        "checkpoint": "true",
        "completed": str(completed),
        "total": str(total),
        "checkpoint_at": datetime.now(timezone.utc).isoformat(),
    }

    write_results(records, checkpoint_path, metadata)


def load_checkpoint(path: Path) -> Tuple[List[MADDebateRecord], int] | None:
    """Load latest checkpoint if available.

    Args:
        path: Base output path

    Returns:
        Tuple of (records, completed_count) or None if no checkpoint
    """
    # Find checkpoint files
    checkpoint_pattern = path.stem + ".checkpoint_*.parquet"
    checkpoint_files = list(path.parent.glob(checkpoint_pattern))

    if not checkpoint_files:
        return None

    # Get latest checkpoint by completed count
    latest = None
    latest_completed = -1

    for cp_path in checkpoint_files:
        try:
            # Extract completed count from filename
            parts = cp_path.stem.split("_")
            completed = int(parts[-1])
            if completed > latest_completed:
                latest_completed = completed
                latest = cp_path
        except (IndexError, ValueError):
            continue

    if latest is None:
        return None

    # Load checkpoint
    df, metadata = read_results(latest)

    # Convert back to records
    records = [MADDebateRecord.from_dict(row) for _, row in df.iterrows()]

    return records, latest_completed


def merge_results(
    existing_path: Path,
    new_records: List[MADDebateRecord],
    output_path: Path | None = None,
) -> None:
    """Merge new records with existing parquet file.

    Args:
        existing_path: Path to existing parquet file
        new_records: New records to add
        output_path: Output path (defaults to existing_path)
    """
    if output_path is None:
        output_path = existing_path

    # Load existing
    df_existing, metadata = read_results(existing_path)

    # Convert new records
    new_data = [r.to_dict() for r in new_records]
    df_new = pd.DataFrame(new_data)

    # Merge (new records take precedence on query_id collision)
    df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    df_combined = df_combined.drop_duplicates(subset=["query_id"], keep="last")

    # Convert back to records and write
    records = [MADDebateRecord.from_dict(row) for _, row in df_combined.iterrows()]

    metadata["merged_at"] = datetime.now(timezone.utc).isoformat()
    metadata["merged_new_records"] = str(len(new_records))

    write_results(records, output_path, metadata)


def get_summary_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Get summary statistics from results DataFrame.

    Args:
        df: Results DataFrame

    Returns:
        Dictionary of summary statistics
    """
    stats = {
        "total_problems": len(df),
        "accuracy": df["is_correct"].mean() if "is_correct" in df.columns else None,
        "challenge_rate": (
            df["challenge_triggered"].mean()
            if "challenge_triggered" in df.columns
            else None
        ),
        "avg_tokens": df["total_tokens"].mean() if "total_tokens" in df.columns else None,
        "total_cost_usd": (
            df["total_cost_usd"].sum() if "total_cost_usd" in df.columns else None
        ),
        "avg_latency_ms": df["latency_ms"].mean() if "latency_ms" in df.columns else None,
    }

    # Per-split stats
    if "split" in df.columns:
        stats["per_split"] = {}
        for split in df["split"].unique():
            split_df = df[df["split"] == split]
            stats["per_split"][split] = {
                "count": len(split_df),
                "accuracy": (
                    split_df["is_correct"].mean()
                    if "is_correct" in split_df.columns
                    else None
                ),
            }

    # Per-method stats
    if "method" in df.columns:
        stats["per_method"] = {}
        for method in df["method"].unique():
            method_df = df[df["method"] == method]
            stats["per_method"][method] = {
                "count": len(method_df),
                "accuracy": (
                    method_df["is_correct"].mean()
                    if "is_correct" in method_df.columns
                    else None
                ),
                "avg_tokens": (
                    method_df["total_tokens"].mean()
                    if "total_tokens" in method_df.columns
                    else None
                ),
            }

    return stats
