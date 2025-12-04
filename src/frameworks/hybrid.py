"""
Hybrid SoM + Pro/Con Framework Implementation.

Combines the strengths of:
- Society of Mind: Collaborative exploration with diverse perspectives
- Pro/Con Debate: Adversarial challenge to break Degeneration-of-Thought

Architecture:
1. Phase 1: Diverse SoM exploration (1 round, heterogeneous models)
2. Phase 2: Difficulty-aware gating (skip challenge if high confidence)
3. Phase 3: Structured Pro/Con challenge (if needed)
4. Phase 4: Task-appropriate aggregation (vote for reasoning, consensus for knowledge)

Key insights from literature:
- Model diversity > debate depth
- 2-3 rounds optimal; more often hurts
- Sparse topology (D=2/5) achieves 40-50% cost savings
- Anonymization prevents sycophancy bias
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Literal
from enum import Enum

logger = logging.getLogger(__name__)

from ..agents.base import BaseAgent, Response, Context, AgentConfig, AgentRole
from .som import SoMFramework, SoMConfig, TopologyConfig, TopologyType
from .procon import ProConFramework, ProConConfig, ChallengeOutcome, ChallengeResult, BiasStats


class TaskType(Enum):
    """Type of task for aggregation strategy selection."""
    REASONING = "reasoning"  # Math, logic, deduction -> use voting
    KNOWLEDGE = "knowledge"  # Factual, retrieval -> use consensus


@dataclass
class HybridConfig:
    """Configuration for hybrid framework."""
    # Model selection
    som_models: List[str] = None  # Should be diverse!
    challenger_model: str = "gpt-4"
    defender_model: str = "claude-3-sonnet"
    moderator_model: str = "gpt-4"

    # Phase 1: SoM
    som_rounds: int = 1
    topology_type: TopologyType = TopologyType.SPARSE_RING
    topology_neighbors: int = 2
    anonymize: bool = True

    # Phase 2: Gating
    confidence_threshold: float = 0.75
    skip_challenge_on_consensus: bool = True
    consensus_threshold: float = 0.9

    # Phase 3: Pro/Con
    require_evidence: bool = True
    min_challenge_severity: str = "major"

    # Phase 4: Aggregation
    task_type: TaskType = TaskType.REASONING
    use_confidence_weighting: bool = True

    def __post_init__(self):
        if self.som_models is None:
            # Default to diverse set
            self.som_models = ["gpt-4", "claude-3-sonnet", "llama-3.1-70b"]


@dataclass
class HybridResult:
    """Result from hybrid framework."""
    final_answer: str
    final_response: Response
    som_responses: List[Response]
    challenge_triggered: bool
    challenge_outcome: Optional[ChallengeOutcome] = None
    challenge_result: Optional[ChallengeResult] = None  # Full result with adjudication
    total_tokens: int = 0
    total_latency_ms: int = 0


class HybridFramework:
    """
    Hybrid SoM + Pro/Con debate framework.

    Combines collaborative exploration (SoM) with adversarial challenge (Pro/Con)
    in a phased architecture that adapts to problem difficulty.

    Example:
        config = HybridConfig(
            som_models=["gpt-4", "claude-3-sonnet", "llama-3.1-70b"],
            confidence_threshold=0.75,
            task_type=TaskType.REASONING,
        )

        hybrid = HybridFramework(config)
        result = await hybrid.solve("What is 15% of 240?")
        print(f"Answer: {result.final_answer}")
        print(f"Challenge triggered: {result.challenge_triggered}")
    """

    def __init__(self, config: Optional[HybridConfig] = None):
        self.config = config or HybridConfig()

        # Initialize SoM framework
        som_config = SoMConfig(
            max_rounds=self.config.som_rounds,
            topology=TopologyConfig(
                topology_type=self.config.topology_type,
                neighbors_k=self.config.topology_neighbors,
            ),
            anonymize=self.config.anonymize,
            early_stop_on_consensus=self.config.skip_challenge_on_consensus,
            consensus_threshold=self.config.consensus_threshold,
        )

        # Create diverse agents for SoM
        self.som_agents = self._create_som_agents()
        self.som = SoMFramework(self.som_agents, som_config)

        # Initialize Pro/Con framework
        procon_config = ProConConfig(
            require_evidence=self.config.require_evidence,
            min_severity_for_revision=self.config.min_challenge_severity,
        )

        self.challenger = self._create_agent(
            "challenger",
            self.config.challenger_model,
            AgentRole.CHALLENGER
        )
        self.defender = self._create_agent(
            "defender",
            self.config.defender_model,
            AgentRole.DEFENDER
        )
        self.moderator = self._create_agent(
            "moderator",
            self.config.moderator_model,
            AgentRole.MODERATOR
        )

        self.procon = ProConFramework(
            self.challenger,
            self.defender,
            self.moderator,
            procon_config
        )

    def _create_som_agents(self) -> List[BaseAgent]:
        """Create diverse agents for SoM phase."""
        from ..agents.factory import create_agent

        agents = []
        for i, model in enumerate(self.config.som_models):
            config = AgentConfig(
                model=model,
                role=AgentRole.PROPOSER,
                anonymize_self=self.config.anonymize,
            )
            agents.append(create_agent(f"som_agent_{i}", config))
        return agents

    def _create_agent(self, name: str, model: str, role: AgentRole) -> BaseAgent:
        """Create a single agent."""
        from ..agents.factory import create_agent

        config = AgentConfig(model=model, role=role)
        return create_agent(name, config)

    async def solve(self, problem: str) -> HybridResult:
        """
        Solve a problem using the hybrid framework.

        Args:
            problem: The problem to solve

        Returns:
            HybridResult with final answer and metadata
        """
        total_tokens = 0
        total_latency = 0

        # ============================================
        # Phase 1: SoM Exploration
        # ============================================
        try:
            som_responses = await self.som.explore(problem)
        except Exception as e:
            # Graceful degradation: return error result
            logger.error(
                "SoM exploration failed for problem: %s. Error: %s",
                problem[:100] + "..." if len(problem) > 100 else problem,
                str(e),
                exc_info=True,
            )
            error_response = Response(
                agent_id="error",
                content=f"SoM exploration failed: {str(e)}",
                answer=None,
                reasoning=None,
                confidence=0.0,
                round_num=0,
            )
            return HybridResult(
                final_answer=f"Error: {str(e)}",
                final_response=error_response,
                som_responses=[error_response],
                challenge_triggered=False,
                challenge_outcome=None,
                total_tokens=0,
                total_latency_ms=0,
            )

        total_tokens += sum(r.tokens_used for r in som_responses)
        total_latency += sum(r.latency_ms for r in som_responses)

        # Synthesize SoM results
        synthesis = self.som.synthesize(som_responses)

        # ============================================
        # Phase 2: Difficulty-Aware Gating
        # ============================================
        should_challenge = self._should_challenge(synthesis, som_responses)

        challenge_triggered = False
        challenge_outcome = None
        challenge_result = None
        final_response = synthesis

        if should_challenge:
            # ============================================
            # Phase 3: Pro/Con Challenge
            # ============================================
            challenge_triggered = True

            context = Context(
                problem=problem,
                round_num=self.config.som_rounds + 1,
                previous_responses=som_responses,
            )

            try:
                challenge_result = await self.procon.challenge(synthesis, context)
                challenge_outcome = challenge_result.outcome
                final_response = challenge_result.response

                total_tokens += final_response.tokens_used
                total_latency += final_response.latency_ms
            except Exception as e:
                # Graceful degradation: skip challenge, use synthesis
                logger.warning(
                    "Pro/Con challenge failed, falling back to SoM synthesis. "
                    "Problem: %s. Error: %s",
                    problem[:100] + "..." if len(problem) > 100 else problem,
                    str(e),
                    exc_info=True,
                )
                challenge_triggered = False
                final_response = synthesis

        # ============================================
        # Phase 4: Aggregation
        # ============================================
        all_responses = som_responses + [final_response]
        final_answer = self._aggregate(all_responses)

        return HybridResult(
            final_answer=final_answer,
            final_response=final_response,
            som_responses=som_responses,
            challenge_triggered=challenge_triggered,
            challenge_outcome=challenge_outcome,
            challenge_result=challenge_result,
            total_tokens=total_tokens,
            total_latency_ms=total_latency,
        )

    def _should_challenge(
        self,
        synthesis: Response,
        som_responses: List[Response]
    ) -> bool:
        """
        Decide whether to trigger Pro/Con challenge.

        Skip challenge if:
        - High confidence in synthesis
        - Strong consensus among SoM agents
        """
        # Check synthesis confidence
        if synthesis.confidence >= self.config.confidence_threshold:
            return False

        # Check consensus
        if self.config.skip_challenge_on_consensus:
            answers = [r.answer for r in som_responses if r.answer is not None]
            if len(answers) > 0:
                from collections import Counter
                counter = Counter(answers)
                most_common_ratio = counter.most_common(1)[0][1] / len(answers)
                if most_common_ratio >= self.config.consensus_threshold:
                    return False

        return True

    def _aggregate(self, responses: List[Response]) -> str:
        """
        Aggregate responses into final answer.

        Uses voting for reasoning tasks, consensus for knowledge tasks.
        """
        answers = [(r.answer, r.confidence) for r in responses if r.answer]

        if not answers:
            return responses[-1].content if responses else "No answer generated"

        if self.config.task_type == TaskType.REASONING:
            return self._majority_vote(answers)
        else:
            return self._consensus_synthesis(responses)

    def _majority_vote(self, answers: List[tuple]) -> str:
        """
        Majority voting aggregation.

        If confidence weighting enabled, weight votes by confidence.
        """
        if self.config.use_confidence_weighting:
            # Confidence-weighted voting
            scores = {}
            for answer, confidence in answers:
                scores[answer] = scores.get(answer, 0) + confidence
            return max(scores.items(), key=lambda x: x[1])[0]
        else:
            # Simple majority
            from collections import Counter
            counter = Counter(a for a, _ in answers)
            return counter.most_common(1)[0][0]

    def get_bias_stats(self) -> BiasStats:
        """Get bias statistics from the Pro/Con framework.

        Returns:
            BiasStats with challenger/defender win rates and bias detection
        """
        return self.procon.get_bias_stats()

    def reset_bias_stats(self) -> None:
        """Reset bias tracking statistics."""
        self.procon.reset_bias_stats()

    def _consensus_synthesis(self, responses: List[Response]) -> str:
        """
        Consensus-based aggregation for knowledge tasks.

        Groups answers by normalized value and returns the best response
        from the group with the highest total confidence.
        """
        if not responses:
            return "No responses to synthesize"

        # Group responses by normalized answer (strip, lowercase)
        groups: dict[str, list[Response]] = {}
        for r in responses:
            if r.answer is not None:
                normalized = r.answer.strip().lower()
                if normalized not in groups:
                    groups[normalized] = []
                groups[normalized].append(r)

        if not groups:
            # No valid answers, return highest-confidence content
            best = max(responses, key=lambda r: r.confidence)
            return best.answer or best.content

        # Find group with highest total confidence
        best_group = max(
            groups.values(),
            key=lambda group: sum(r.confidence for r in group)
        )

        # Return best response from that group
        best_response = max(best_group, key=lambda r: r.confidence)
        return best_response.answer or best_response.content


class DifficultyRouter:
    """
    Routes problems to appropriate solving strategy based on difficulty.

    Based on DAAO paper: Simple problems get direct CoT, complex get full debate.

    Achieves 11% accuracy improvement at 64% of baseline cost.
    """

    def __init__(self, difficulty_threshold: float = 0.5):
        self.difficulty_threshold = difficulty_threshold

    def estimate_difficulty(self, problem: str) -> float:
        """
        Estimate problem difficulty.

        Would use trained VAE in production. Simple heuristics for now.
        """
        score = 0.5

        # Longer problems tend to be harder
        if len(problem) > 500:
            score += 0.2
        elif len(problem) < 100:
            score -= 0.1

        # Multi-step indicators
        step_words = ["then", "after", "next", "finally", "first", "second"]
        if any(word in problem.lower() for word in step_words):
            score += 0.15

        # Complex math indicators
        math_words = ["integral", "derivative", "proof", "theorem", "equation"]
        if any(word in problem.lower() for word in math_words):
            score += 0.2

        return min(max(score, 0.0), 1.0)

    def should_use_full_debate(self, problem: str) -> bool:
        """Decide whether to use full hybrid debate or simple approach."""
        difficulty = self.estimate_difficulty(problem)
        return difficulty >= self.difficulty_threshold


# Convenience function for quick usage
async def solve_with_hybrid(
    problem: str,
    models: List[str] = None,
    task_type: str = "reasoning"
) -> str:
    """
    Convenience function to solve a problem with hybrid framework.

    Args:
        problem: The problem to solve
        models: List of models for SoM (default: diverse set)
        task_type: "reasoning" or "knowledge"

    Returns:
        Final answer string
    """
    config = HybridConfig(
        som_models=models,
        task_type=TaskType[task_type.upper()],
    )

    framework = HybridFramework(config)
    result = await framework.solve(problem)

    return result.final_answer
