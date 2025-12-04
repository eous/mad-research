"""Baseline methods for MAD research experiments.

Implements:
1. Single-agent CoT - Direct prompting with chain-of-thought
2. Self-consistency (k=5) - Multiple samples with majority voting
3. Homogeneous SoM - Same model for all agents
4. Heterogeneous SoM - Diverse models for agents
5. Full Hybrid - SoM + Pro/Con with difficulty gating
"""

import json
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, asdict
from functools import lru_cache
from typing import Any, Dict, List, Optional

from ..agents import AgentConfig, AgentRole, Context, create_agent, estimate_cost
from ..agents.base import Response
from ..agents.factory import get_provider
from ..common.schema import AgentOutput, ConversationTurn, MADDebateRecord
from ..evaluation import Problem
from ..frameworks.hybrid import HybridConfig, HybridFramework, TaskType
from ..frameworks.som import SoMConfig, SoMFramework, TopologyConfig, TopologyType
from ..verifiers import MathVerifier, VerificationResult


@lru_cache(maxsize=16)
def _get_cached_loader(split: str):
    """Get a cached loader for the given split.

    Uses LRU cache to avoid recreating loaders for the same split.

    Args:
        split: The benchmark/split name (e.g., 'gsm8k', 'mmlu')

    Returns:
        Cached loader instance
    """
    from ..evaluation import get_loader

    return get_loader(split)


# Cached verifier instance
_math_verifier: Optional[MathVerifier] = None


def _get_math_verifier() -> MathVerifier:
    """Get a cached MathVerifier instance."""
    global _math_verifier
    if _math_verifier is None:
        _math_verifier = MathVerifier()
    return _math_verifier


def response_to_agent_output(response: Response, agent_id: str = None) -> AgentOutput:
    """Convert a Response to an AgentOutput with full tracking info."""
    return AgentOutput(
        agent_id=agent_id or response.agent_id,
        model=response.model or "",
        answer=response.answer,
        reasoning=response.reasoning,
        confidence=response.confidence,
        tokens_used=response.tokens_used,
        latency_ms=response.latency_ms,
        round_num=response.round_num,
        role=response.role or "",
        system_prompt=response.system_prompt or "",
    )


def response_to_turn(
    response: Response,
    turn_id: int,
    agent_id: str = None,
) -> ConversationTurn:
    """Convert a Response to a ConversationTurn for full transcript."""
    return ConversationTurn(
        turn_id=turn_id,
        round_num=response.round_num,
        agent_id=agent_id or response.agent_id,
        role=response.role or "",
        model=response.model or "",
        input_messages=response.input_messages or [],
        output_raw=response.content,
        answer=response.answer,
        reasoning=response.reasoning,
        confidence=response.confidence,
        tokens_used=response.tokens_used,
        latency_ms=response.latency_ms,
    )


@dataclass
class MethodConfig:
    """Configuration for a baseline method."""

    name: str
    models: List[str]
    temperature: float = 0.7
    max_tokens: int = 2048


class BaselineMethod(ABC):
    """Abstract base class for baseline methods."""

    def __init__(self, config: MethodConfig):
        self.config = config

    @abstractmethod
    async def solve(self, problem: Problem) -> MADDebateRecord:
        """Solve a problem and return a debate record.

        Args:
            problem: The problem to solve

        Returns:
            MADDebateRecord with results
        """
        pass

    def _create_record(
        self,
        problem: Problem,
        final_answer: str,
        agent_outputs: List[AgentOutput],
        is_correct: bool,
        transcript: List[ConversationTurn] = None,
        experiment_config: Dict[str, Any] = None,
        **kwargs,
    ) -> MADDebateRecord:
        """Create a MADDebateRecord with common fields.

        Args:
            problem: The problem being solved
            final_answer: Final answer string
            agent_outputs: List of AgentOutput objects
            is_correct: Whether answer is correct
            transcript: Optional list of ConversationTurn for full history
            experiment_config: Optional config dict for reproducibility
            **kwargs: Additional record fields
        """
        total_tokens = sum(o.tokens_used for o in agent_outputs)
        total_latency = sum(o.latency_ms for o in agent_outputs)

        # Estimate cost
        total_cost = 0.0
        for o in agent_outputs:
            # Rough split: 30% input, 70% output tokens
            input_tokens = int(o.tokens_used * 0.3)
            output_tokens = o.tokens_used - input_tokens
            total_cost += estimate_cost(o.model, input_tokens, output_tokens)

        record = MADDebateRecord(
            query_id=problem.query_id,
            split=problem.split,
            category=problem.category,
            problem=problem.problem,
            ground_truth=problem.ground_truth,
            method=self.config.name,
            final_answer=final_answer,
            is_correct=is_correct,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            latency_ms=total_latency,
        )

        record.set_agent_outputs(agent_outputs)

        # Store conversation transcript if provided
        if transcript:
            record.set_debate_transcript(transcript)

        # Store experiment config if provided
        if experiment_config:
            record.set_experiment_config(experiment_config)

        # Apply any additional fields
        for key, value in kwargs.items():
            if hasattr(record, key):
                setattr(record, key, value)

        return record

    def _get_experiment_config(self) -> Dict[str, Any]:
        """Get experiment configuration for reproducibility."""
        return {
            "method": self.config.name,
            "models": self.config.models,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

    def _verify(self, predicted: Optional[str], problem: Problem) -> bool:
        """Verify answer against ground truth using cached loader.

        Args:
            predicted: Predicted answer string
            problem: Problem with ground truth

        Returns:
            True if answer is correct, False otherwise
        """
        if predicted is None:
            return False
        loader = _get_cached_loader(problem.split)
        return loader.verify(predicted, problem.ground_truth)

    def _verify_with_details(
        self, predicted: Optional[str], problem: Problem
    ) -> tuple[bool, VerificationResult]:
        """Verify answer with detailed verification result.

        Uses MathVerifier for rich verification with method and explanation.

        Args:
            predicted: Predicted answer string
            problem: Problem with ground truth

        Returns:
            Tuple of (is_correct, VerificationResult with details)
        """
        if predicted is None:
            return False, VerificationResult.failure(
                verifier_name="math",
                explanation="No answer provided",
            )

        verifier = _get_math_verifier()
        result = verifier.verify(
            question=problem.problem,
            candidate=predicted,
            spec={"ground_truth": problem.ground_truth},
        )
        return result.is_correct, result


class SingleCoT(BaselineMethod):
    """Single agent with chain-of-thought prompting."""

    def __init__(self, model: str, **kwargs):
        config = MethodConfig(name="single_cot", models=[model], **kwargs)
        super().__init__(config)

    async def solve(self, problem: Problem) -> MADDebateRecord:
        """Solve using single agent CoT."""
        model = self.config.models[0]
        agent_config = AgentConfig(
            model=model,
            role=AgentRole.PROPOSER,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        agent = create_agent("single_cot", agent_config)

        context = Context(
            problem=problem.problem,
            round_num=0,
            anonymized=True,
        )

        response = await agent.generate(context)

        # Convert to AgentOutput with full tracking
        agent_output = response_to_agent_output(response, "single_cot")

        # Build conversation transcript
        transcript = [response_to_turn(response, turn_id=0, agent_id="single_cot")]

        # Verify answer with details
        is_correct, verification = self._verify_with_details(response.answer, problem)

        return self._create_record(
            problem=problem,
            final_answer=response.answer or "",
            agent_outputs=[agent_output],
            is_correct=is_correct,
            transcript=transcript,
            experiment_config=self._get_experiment_config(),
            aggregation_method="single",
            som_synthesis_answer=response.answer or "",
            som_synthesis_confidence=response.confidence,
            verification_method=verification.metadata.get("method", ""),
            verification_confidence=verification.confidence,
            verification_explanation=verification.explanation,
        )


class SelfConsistency(BaselineMethod):
    """Self-consistency with k samples and majority voting."""

    def __init__(self, model: str, k: int = 5, **kwargs):
        config = MethodConfig(name=f"self_consistency_k{k}", models=[model], **kwargs)
        super().__init__(config)
        self.k = k

    def _get_experiment_config(self) -> Dict[str, Any]:
        """Get experiment config with k parameter."""
        config = super()._get_experiment_config()
        config["k"] = self.k
        return config

    async def solve(self, problem: Problem) -> MADDebateRecord:
        """Solve using self-consistency."""
        import asyncio

        model = self.config.models[0]
        agent_config = AgentConfig(
            model=model,
            role=AgentRole.PROPOSER,
            temperature=0.7,  # Higher temperature for diversity
            max_tokens=self.config.max_tokens,
        )

        context = Context(
            problem=problem.problem,
            round_num=0,
            anonymized=True,
        )

        # Generate k samples in parallel
        agents = [create_agent(f"sc_{i}", agent_config) for i in range(self.k)]
        tasks = [agent.generate(context) for agent in agents]
        responses = await asyncio.gather(*tasks)

        # Collect outputs and build transcript
        agent_outputs = []
        transcript = []
        answers = []
        for i, response in enumerate(responses):
            agent_id = f"sc_{i}"
            agent_outputs.append(response_to_agent_output(response, agent_id))
            transcript.append(response_to_turn(response, turn_id=i, agent_id=agent_id))
            if response.answer:
                answers.append(response.answer)

        # Majority vote
        if answers:
            counter = Counter(answers)
            final_answer = counter.most_common(1)[0][0]
        else:
            final_answer = ""

        # Verify with details
        is_correct, verification = self._verify_with_details(final_answer, problem)

        return self._create_record(
            problem=problem,
            final_answer=final_answer,
            agent_outputs=agent_outputs,
            is_correct=is_correct,
            transcript=transcript,
            experiment_config=self._get_experiment_config(),
            aggregation_method="voting",
            som_rounds=1,
            verification_method=verification.metadata.get("method", ""),
            verification_confidence=verification.confidence,
            verification_explanation=verification.explanation,
        )


class HomogeneousSoM(BaselineMethod):
    """Society of Mind with same model for all agents."""

    def __init__(self, model: str, num_agents: int = 4, **kwargs):
        config = MethodConfig(
            name="homogeneous_som",
            models=[model] * num_agents,
            **kwargs,
        )
        super().__init__(config)
        self.num_agents = num_agents

    def _get_experiment_config(self) -> Dict[str, Any]:
        """Get experiment config with SoM parameters."""
        config = super()._get_experiment_config()
        config["num_agents"] = self.num_agents
        config["topology"] = "sparse_ring"
        config["neighbors_k"] = 2
        config["som_rounds"] = 1
        return config

    async def solve(self, problem: Problem) -> MADDebateRecord:
        """Solve using homogeneous SoM."""
        model = self.config.models[0]

        # Create agents
        agents = []
        for i in range(self.num_agents):
            agent_config = AgentConfig(
                model=model,
                role=AgentRole.PROPOSER,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                anonymize_self=True,
            )
            agents.append(create_agent(f"som_{i}", agent_config))

        # Create SoM framework
        som_config = SoMConfig(
            max_rounds=1,
            topology=TopologyConfig(
                topology_type=TopologyType.SPARSE_RING,
                neighbors_k=2,
            ),
            anonymize=True,
            early_stop_on_consensus=True,
        )

        framework = SoMFramework(agents, som_config)

        # Run exploration
        responses = await framework.explore(problem.problem)

        # Synthesize
        synthesis = framework.synthesize(responses)

        # Collect outputs and build transcript
        agent_outputs = []
        transcript = []
        for i, response in enumerate(responses):
            agent_id = f"som_{i}"
            agent_outputs.append(response_to_agent_output(response, agent_id))
            transcript.append(response_to_turn(response, turn_id=i, agent_id=agent_id))

        # Verify with details
        is_correct, verification = self._verify_with_details(synthesis.answer, problem)

        return self._create_record(
            problem=problem,
            final_answer=synthesis.answer or "",
            agent_outputs=agent_outputs,
            is_correct=is_correct,
            transcript=transcript,
            experiment_config=self._get_experiment_config(),
            debate_topology="sparse_ring",
            som_rounds=1,
            aggregation_method="voting",
            som_synthesis_answer=synthesis.answer or "",
            som_synthesis_confidence=synthesis.confidence,
            verification_method=verification.metadata.get("method", ""),
            verification_confidence=verification.confidence,
            verification_explanation=verification.explanation,
        )


class HeterogeneousSoM(BaselineMethod):
    """Society of Mind with diverse models."""

    def __init__(self, models: List[str], **kwargs):
        config = MethodConfig(name="heterogeneous_som", models=models, **kwargs)
        super().__init__(config)

    def _get_experiment_config(self) -> Dict[str, Any]:
        """Get experiment config with SoM parameters."""
        config = super()._get_experiment_config()
        config["num_agents"] = len(self.config.models)
        config["topology"] = "sparse_ring"
        config["neighbors_k"] = 2
        config["som_rounds"] = 1
        return config

    async def solve(self, problem: Problem) -> MADDebateRecord:
        """Solve using heterogeneous SoM."""
        # Create diverse agents
        agents = []
        for i, model in enumerate(self.config.models):
            agent_config = AgentConfig(
                model=model,
                role=AgentRole.PROPOSER,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                anonymize_self=True,
            )
            agents.append(create_agent(f"som_{i}", agent_config))

        # Create SoM framework
        som_config = SoMConfig(
            max_rounds=1,
            topology=TopologyConfig(
                topology_type=TopologyType.SPARSE_RING,
                neighbors_k=2,
            ),
            anonymize=True,
            early_stop_on_consensus=True,
        )

        framework = SoMFramework(agents, som_config)

        # Run exploration
        responses = await framework.explore(problem.problem)

        # Synthesize
        synthesis = framework.synthesize(responses)

        # Collect outputs and build transcript
        agent_outputs = []
        transcript = []
        for i, response in enumerate(responses):
            agent_id = f"som_{i}"
            agent_outputs.append(response_to_agent_output(response, agent_id))
            transcript.append(response_to_turn(response, turn_id=i, agent_id=agent_id))

        # Verify with details
        is_correct, verification = self._verify_with_details(synthesis.answer, problem)

        return self._create_record(
            problem=problem,
            final_answer=synthesis.answer or "",
            agent_outputs=agent_outputs,
            is_correct=is_correct,
            transcript=transcript,
            experiment_config=self._get_experiment_config(),
            debate_topology="sparse_ring",
            som_rounds=1,
            aggregation_method="voting",
            som_synthesis_answer=synthesis.answer or "",
            som_synthesis_confidence=synthesis.confidence,
            verification_method=verification.metadata.get("method", ""),
            verification_confidence=verification.confidence,
            verification_explanation=verification.explanation,
        )


class HybridMAD(BaselineMethod):
    """Full hybrid SoM + Pro/Con framework."""

    def __init__(
        self,
        som_models: List[str],
        challenger_model: str,
        defender_model: str,
        moderator_model: str,
        task_type: str = "reasoning",
        **kwargs,
    ):
        all_models = som_models + [challenger_model, defender_model, moderator_model]
        config = MethodConfig(name="hybrid_mad", models=all_models, **kwargs)
        super().__init__(config)

        self.som_models = som_models
        self.challenger_model = challenger_model
        self.defender_model = defender_model
        self.moderator_model = moderator_model
        self.task_type = TaskType[task_type.upper()]

        # Persistent framework for bias stats accumulation
        self._framework: Optional[HybridFramework] = None

    def _get_framework(self) -> HybridFramework:
        """Get or create the hybrid framework (lazy initialization)."""
        if self._framework is None:
            hybrid_config = HybridConfig(
                som_models=self.som_models,
                challenger_model=self.challenger_model,
                defender_model=self.defender_model,
                moderator_model=self.moderator_model,
                som_rounds=1,
                topology_type=TopologyType.SPARSE_RING,
                topology_neighbors=2,
                anonymize=True,
                confidence_threshold=0.75,
                skip_challenge_on_consensus=True,
                consensus_threshold=0.9,
                require_evidence=True,
                task_type=self.task_type,
            )
            self._framework = HybridFramework(hybrid_config)
        return self._framework

    def get_bias_stats(self) -> Optional[Dict[str, Any]]:
        """Get accumulated bias statistics from all adjudications.

        Returns:
            Dict with bias stats, or None if no framework initialized
        """
        if self._framework is None:
            return None

        stats = self._framework.get_bias_stats()
        return {
            "total_adjudications": stats.total_adjudications,
            "challenger_wins": stats.challenger_wins,
            "defender_wins": stats.defender_wins,
            "revisions": stats.revisions,
            "challenger_win_rate": stats.challenger_win_rate,
            "defender_win_rate": stats.defender_win_rate,
            "revision_rate": stats.revision_rate,
            "avg_challenger_score": stats.avg_challenger_score,
            "avg_defender_score": stats.avg_defender_score,
            "is_biased": stats.is_biased(),
            "bias_direction": stats.get_bias_direction(),
        }

    def _get_experiment_config(self) -> Dict[str, Any]:
        """Get experiment config with Hybrid parameters."""
        config = super()._get_experiment_config()
        config["som_models"] = self.som_models
        config["challenger_model"] = self.challenger_model
        config["defender_model"] = self.defender_model
        config["moderator_model"] = self.moderator_model
        config["task_type"] = self.task_type.value
        config["topology"] = "sparse_ring"
        config["neighbors_k"] = 2
        config["som_rounds"] = 1
        config["confidence_threshold"] = 0.75
        config["consensus_threshold"] = 0.9
        return config

    async def solve(self, problem: Problem) -> MADDebateRecord:
        """Solve using full hybrid framework."""
        # Use persistent framework for bias stats accumulation
        framework = self._get_framework()

        # Solve
        result = await framework.solve(problem.problem)

        # Collect outputs and build transcript from SoM responses
        agent_outputs = []
        transcript = []
        for i, response in enumerate(result.som_responses):
            agent_id = f"som_{i}"
            agent_outputs.append(response_to_agent_output(response, agent_id))
            transcript.append(response_to_turn(response, turn_id=i, agent_id=agent_id))

        # Add final response if challenge was triggered
        if result.challenge_triggered and result.final_response:
            final_turn_id = len(transcript)
            transcript.append(response_to_turn(
                result.final_response,
                turn_id=final_turn_id,
                agent_id="challenge_result"
            ))

        # Verify with details
        is_correct, verification = self._verify_with_details(result.final_answer, problem)

        # Compute phase tokens
        phase1_tokens = sum(r.tokens_used for r in result.som_responses)
        phase3_tokens = (
            result.final_response.tokens_used if result.challenge_triggered else 0
        )

        # Extract challenge details if available
        challenger_critique = ""
        defender_response = ""
        adjudication_details = "{}"

        if result.challenge_result:
            # Capture critique even if not substantive
            if result.challenge_result.challenge:
                critique = result.challenge_result.challenge
                challenger_critique = critique.content or ""

            # Capture defense
            if result.challenge_result.defense:
                defender_response = result.challenge_result.defense

            # Capture adjudication if available
            if result.challenge_result.adjudication:
                adj = result.challenge_result.adjudication
                adjudication_details = json.dumps({
                    "decision": adj.decision,
                    "challenger_score": adj.challenger_score,
                    "defender_score": adj.defender_score,
                    "reasoning": adj.reasoning,
                    "key_factors": adj.key_factors,
                    "critique_validity": adj.critique_validity,
                    "defense_adequacy": adj.defense_adequacy,
                    "confidence": adj.confidence,
                    "tokens_used": adj.tokens_used,
                    "latency_ms": adj.latency_ms,
                })

        return self._create_record(
            problem=problem,
            final_answer=result.final_answer,
            agent_outputs=agent_outputs,
            is_correct=is_correct,
            transcript=transcript,
            experiment_config=self._get_experiment_config(),
            debate_topology="sparse_ring",
            som_rounds=1,
            challenge_triggered=result.challenge_triggered,
            aggregation_method="voting" if self.task_type == TaskType.REASONING else "consensus",
            som_synthesis_answer=result.som_responses[-1].answer if result.som_responses else "",
            som_synthesis_confidence=result.final_response.confidence,
            phase1_tokens=phase1_tokens,
            phase3_tokens=phase3_tokens,
            moderator_decision=str(result.challenge_outcome) if result.challenge_outcome else "",
            challenger_critique=challenger_critique,
            defender_response=defender_response,
            adjudication_details=adjudication_details,
            verification_method=verification.metadata.get("method", ""),
            verification_confidence=verification.confidence,
            verification_explanation=verification.explanation,
        )


def get_method(name: str, **kwargs) -> BaselineMethod:
    """Get a baseline method by name.

    Args:
        name: Method name
        **kwargs: Method-specific configuration

    Returns:
        BaselineMethod instance
    """
    methods = {
        "single_cot": SingleCoT,
        "self_consistency": SelfConsistency,
        "homogeneous_som": HomogeneousSoM,
        "heterogeneous_som": HeterogeneousSoM,
        "hybrid_mad": HybridMAD,
    }

    if name not in methods:
        raise ValueError(f"Unknown method: {name}. Available: {list(methods.keys())}")

    return methods[name](**kwargs)
