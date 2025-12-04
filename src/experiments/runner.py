"""Experiment runner for MAD research.

Usage:
    python -m src.experiments.runner --config experiments/configs/hybrid_gsm8k.yaml
"""

import argparse
import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import yaml
from tqdm import tqdm

if TYPE_CHECKING:
    from ..agents.base import BaseAgent

from ..common.schema import MADDebateRecord
from ..common.storage import load_checkpoint, write_checkpoint, write_results
from ..evaluation import EvalResult, compute_metrics, format_comparison_table, get_loader
from .baselines import (
    BaselineMethod,
    HeterogeneousSoM,
    HomogeneousSoM,
    HybridMAD,
    SelfConsistency,
    SingleCoT,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def sanitize_filename(name: str) -> str:
    """Sanitize a string for use as a filename.

    Removes or replaces characters that could be used for path traversal
    or are invalid in filenames.

    Args:
        name: The string to sanitize

    Returns:
        A safe filename string
    """
    # Replace path separators and null bytes
    sanitized = name.replace("/", "_").replace("\\", "_").replace("\0", "_")
    # Remove leading dots to prevent hidden files
    sanitized = sanitized.lstrip(".")
    # Only allow alphanumeric, underscore, hyphen
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", sanitized)
    # Limit length
    sanitized = sanitized[:100]
    # Ensure non-empty
    return sanitized if sanitized else "unknown"


def flush_agent_histories(agents: List["BaseAgent"], history_dir: Path) -> int:
    """Flush history from all agents to storage.

    Args:
        agents: List of agents to flush histories from
        history_dir: Directory to store history files

    Returns:
        Total number of items flushed across all agents
    """
    history_dir.mkdir(parents=True, exist_ok=True)
    total_flushed = 0

    for agent in agents:
        # Sanitize agent_id to prevent path traversal
        safe_agent_id = sanitize_filename(agent.agent_id)
        storage_path = history_dir / f"{safe_agent_id}_history.json"

        # Additional safety: ensure path is within history_dir
        resolved_path = storage_path.resolve()
        if not str(resolved_path).startswith(str(history_dir.resolve())):
            logger.warning(f"Skipping agent {agent.agent_id}: path traversal detected")
            continue

        try:
            flushed = agent.flush_history(str(storage_path))
            total_flushed += flushed
        except ValueError:
            # No history to flush or path issue
            pass

    return total_flushed


@dataclass
class ExperimentConfig:
    """Configuration for an experiment run."""

    # Benchmark settings
    benchmark: str = "gsm8k"
    sample_size: int = 500
    seed: int = 42

    # Output settings
    output_dir: Path = field(default_factory=lambda: Path("experiments/results"))
    output_name: Optional[str] = None
    checkpoint_interval: int = 50

    # Methods to run
    methods: List[str] = field(default_factory=list)

    # Model configurations
    models: Dict[str, Any] = field(default_factory=dict)

    # Resume from checkpoint
    resume: bool = True

    # Parallelization settings
    max_concurrency: int = 4  # Max concurrent problem solves (0 = sequential)

    @classmethod
    def from_yaml(cls, path: Path) -> "ExperimentConfig":
        """Load configuration from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        # Convert output_dir to Path
        if "output_dir" in data:
            data["output_dir"] = Path(data["output_dir"])

        return cls(**data)

    def get_output_path(self) -> Path:
        """Get output path for results."""
        if self.output_name:
            name = self.output_name
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            name = f"{self.benchmark}_{timestamp}"

        return self.output_dir / f"{name}.parquet"


def _cleanup_checkpoints(output_path: Path, methods: List[str]) -> int:
    """Remove checkpoint files after successful completion.

    Args:
        output_path: The final output path (e.g., results/gsm8k.parquet)
        methods: List of method names that were run

    Returns:
        Number of checkpoint files deleted
    """
    deleted = 0
    output_dir = output_path.parent
    output_stem = output_path.stem

    for method in methods:
        # Find all checkpoint files for this method
        # Pattern: {output_stem}.{method}.checkpoint_*.parquet OR {output_stem}.{method}.parquet
        pattern = f"{output_stem}.{method}*.parquet"
        for checkpoint_file in output_dir.glob(pattern):
            # Don't delete the main output file
            if checkpoint_file == output_path:
                continue
            try:
                checkpoint_file.unlink()
                deleted += 1
                logger.debug(f"Deleted checkpoint: {checkpoint_file}")
            except OSError as e:
                logger.warning(f"Failed to delete checkpoint {checkpoint_file}: {e}")

    return deleted


def create_method(name: str, config: ExperimentConfig) -> BaselineMethod:
    """Create a baseline method from config.

    Args:
        name: Method name
        config: Experiment configuration

    Returns:
        Configured BaselineMethod instance
    """
    models = config.models

    if name == "single_cot":
        model = models.get("single", models.get("som", ["gpt-4"])[0])
        return SingleCoT(model=model)

    elif name == "self_consistency" or name.startswith("self_consistency_k"):
        model = models.get("single", models.get("som", ["gpt-4"])[0])
        k = 5  # Default
        if "_k" in name:
            k = int(name.split("_k")[1])
        return SelfConsistency(model=model, k=k)

    elif name == "homogeneous_som":
        model = models.get("homogeneous", models.get("som", ["gpt-4"])[0])
        num_agents = models.get("num_agents", 4)
        return HomogeneousSoM(model=model, num_agents=num_agents)

    elif name == "heterogeneous_som":
        som_models = models.get("som", ["gpt-4", "claude-3-sonnet"])
        return HeterogeneousSoM(models=som_models)

    elif name == "hybrid_mad" or name == "full_hybrid":
        som_models = models.get("som", ["gpt-4", "claude-3-sonnet"])
        challenger = models.get("challenger", "gpt-4")
        defender = models.get("defender", "claude-3-sonnet")
        moderator = models.get("moderator", "gpt-4")
        task_type = models.get("task_type", "reasoning")
        return HybridMAD(
            som_models=som_models,
            challenger_model=challenger,
            defender_model=defender,
            moderator_model=moderator,
            task_type=task_type,
        )

    else:
        raise ValueError(f"Unknown method: {name}")


async def _solve_with_semaphore(
    semaphore: asyncio.Semaphore,
    method: BaselineMethod,
    problem,
    method_name: str,
    idx: int,
) -> tuple[int, MADDebateRecord]:
    """Solve a single problem with semaphore-based rate limiting.

    Args:
        semaphore: Semaphore for limiting concurrency
        method: The method to run
        problem: Problem to solve
        method_name: Name for error records
        idx: Problem index for ordering

    Returns:
        Tuple of (index, record) to maintain ordering
    """
    async with semaphore:
        try:
            record = await method.solve(problem)
            return (idx, record)
        except Exception as e:
            logger.exception(f"Error on problem {problem.query_id}: {e}")
            return (
                idx,
                MADDebateRecord(
                    query_id=problem.query_id,
                    split=problem.split,
                    category=problem.category,
                    problem=problem.problem,
                    ground_truth=problem.ground_truth,
                    method=method_name,
                    final_answer="ERROR",
                    is_correct=False,
                    error_message=str(e),
                ),
            )


async def run_method(
    method: BaselineMethod,
    problems: List,
    config: ExperimentConfig,
    method_name: str,
) -> List[MADDebateRecord]:
    """Run a single method on all problems.

    Supports parallel processing with configurable concurrency.

    Args:
        method: The method to run
        problems: List of problems to solve
        config: Experiment configuration
        method_name: Name for logging/checkpointing

    Returns:
        List of debate records
    """
    output_path = config.get_output_path()
    checkpoint_path = output_path.with_suffix(f".{method_name}.parquet")

    # Check for existing checkpoint
    records = []
    start_idx = 0

    if config.resume:
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint:
            records, start_idx = checkpoint
            logger.info(f"Resuming {method_name} from checkpoint at {start_idx}/{len(problems)}")

    remaining_problems = problems[start_idx:]
    if not remaining_problems:
        return records

    # Determine concurrency
    max_concurrent = config.max_concurrency if config.max_concurrency > 0 else 1
    use_parallel = max_concurrent > 1

    if use_parallel:
        logger.info(f"Running {method_name} with max_concurrency={max_concurrent}")
        semaphore = asyncio.Semaphore(max_concurrent)

        # Process in batches for checkpointing
        batch_size = config.checkpoint_interval
        for batch_start in range(0, len(remaining_problems), batch_size):
            batch_end = min(batch_start + batch_size, len(remaining_problems))
            batch = remaining_problems[batch_start:batch_end]

            # Create tasks for this batch
            tasks = [
                _solve_with_semaphore(
                    semaphore,
                    method,
                    problem,
                    method_name,
                    batch_start + i,
                )
                for i, problem in enumerate(batch)
            ]

            # Run batch with progress bar
            batch_results = []
            with tqdm(total=len(tasks), desc=f"{method_name} [{start_idx + batch_start + 1}-{start_idx + batch_end}]") as pbar:
                for coro in asyncio.as_completed(tasks):
                    result = await coro
                    batch_results.append(result)
                    pbar.update(1)

            # Sort by index to maintain order
            batch_results.sort(key=lambda x: x[0])
            batch_records = [r[1] for r in batch_results]
            records.extend(batch_records)

            # Checkpoint after each batch
            current_idx = start_idx + batch_end
            write_checkpoint(records, checkpoint_path, current_idx, len(problems))
            logger.info(f"Checkpoint saved at {current_idx}/{len(problems)}")

            # Flush agent histories
            history_dir = config.output_dir / "agent_histories" / method_name
            if hasattr(method, "agents"):
                flushed = flush_agent_histories(method.agents, history_dir)
                if flushed > 0:
                    logger.info(f"Flushed {flushed} history items from agents")
    else:
        # Sequential processing (original behavior)
        for i, problem in enumerate(tqdm(remaining_problems, desc=method_name)):
            idx = start_idx + i

            try:
                record = await method.solve(problem)
                records.append(record)
            except Exception as e:
                logger.exception(f"Error on problem {problem.query_id}: {e}")
                records.append(
                    MADDebateRecord(
                        query_id=problem.query_id,
                        split=problem.split,
                        category=problem.category,
                        problem=problem.problem,
                        ground_truth=problem.ground_truth,
                        method=method_name,
                        final_answer="ERROR",
                        is_correct=False,
                        error_message=str(e),
                    )
                )

            # Checkpoint periodically
            if (idx + 1) % config.checkpoint_interval == 0:
                write_checkpoint(records, checkpoint_path, idx + 1, len(problems))
                logger.info(f"Checkpoint saved at {idx + 1}/{len(problems)}")

                # Flush agent histories
                history_dir = config.output_dir / "agent_histories" / method_name
                if hasattr(method, "agents"):
                    flushed = flush_agent_histories(method.agents, history_dir)
                    if flushed > 0:
                        logger.info(f"Flushed {flushed} history items from agents")

    return records


async def run_experiment(config: ExperimentConfig) -> Dict[str, EvalResult]:
    """Run a full experiment.

    Args:
        config: Experiment configuration

    Returns:
        Dict mapping method names to EvalResult
    """
    logger.info(f"Starting experiment: {config.benchmark} with {config.sample_size} samples")

    # Load benchmark
    loader = get_loader(config.benchmark)
    problems = loader.load(split="test", sample_size=config.sample_size, seed=config.seed)
    logger.info(f"Loaded {len(problems)} problems")

    # Run each method
    results = {}
    all_records = []

    bias_stats_by_method = {}

    for method_name in config.methods:
        logger.info(f"Running method: {method_name}")

        method = create_method(method_name, config)
        records = await run_method(method, problems, config, method_name)

        # Compute metrics
        eval_result = compute_metrics(records)
        results[method_name] = eval_result
        all_records.extend(records)

        # Collect bias stats if method supports it
        if hasattr(method, "get_bias_stats"):
            bias_stats = method.get_bias_stats()
            if bias_stats and bias_stats.get("total_adjudications", 0) > 0:
                bias_stats_by_method[method_name] = bias_stats
                logger.info(
                    f"  {method_name} bias stats: "
                    f"challenger_win_rate={bias_stats['challenger_win_rate']:.1%}, "
                    f"defender_win_rate={bias_stats['defender_win_rate']:.1%}, "
                    f"is_biased={bias_stats['is_biased']}"
                )

        logger.info(
            f"  {method_name}: accuracy={eval_result.accuracy:.2%}, "
            f"tokens={eval_result.total_tokens}, cost=${eval_result.total_cost_usd:.2f}"
        )

    # Save all results
    output_path = config.get_output_path()
    metadata = {
        "benchmark": config.benchmark,
        "sample_size": str(config.sample_size),
        "seed": str(config.seed),
        "methods": ",".join(config.methods),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    # Include bias stats in metadata if any were collected
    if bias_stats_by_method:
        import json
        metadata["bias_stats"] = json.dumps(bias_stats_by_method)

    write_results(all_records, output_path, metadata)
    logger.info(f"Results saved to {output_path}")

    # Clean up checkpoint files after successful completion
    cleanup_count = _cleanup_checkpoints(output_path, config.methods)
    if cleanup_count > 0:
        logger.info(f"Cleaned up {cleanup_count} checkpoint files")

    # Print comparison table
    if len(results) > 1:
        comparison = {}
        baseline = config.methods[0]
        for method, result in results.items():
            comparison[method] = {
                "accuracy": result.accuracy,
                "accuracy_delta": result.accuracy - results[baseline].accuracy,
                "tokens": result.total_tokens,
                "tokens_ratio": (
                    result.total_tokens / results[baseline].total_tokens
                    if results[baseline].total_tokens > 0
                    else 0
                ),
                "cost_usd": result.total_cost_usd,
                "cost_ratio": (
                    result.total_cost_usd / results[baseline].total_cost_usd
                    if results[baseline].total_cost_usd > 0
                    else 0
                ),
                "challenge_rate": result.challenge_rate,
            }
        print("\n" + format_comparison_table(comparison))

    return results


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(description="Run MAD research experiments")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Don't resume from checkpoint",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Max concurrent problem solves (overrides config, 0=sequential)",
    )
    args = parser.parse_args()

    # Load config
    config = ExperimentConfig.from_yaml(args.config)

    if args.no_resume:
        config.resume = False

    if args.concurrency is not None:
        config.max_concurrency = args.concurrency

    # Run experiment
    asyncio.run(run_experiment(config))


if __name__ == "__main__":
    main()
