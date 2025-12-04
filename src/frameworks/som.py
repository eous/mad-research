"""
Society of Mind (SoM) Framework Implementation.

Collaborative exploration where multiple diverse agents independently generate
solutions, then iteratively refine based on others' insights.

Key principles:
- Agent diversity (different models) > agent count
- Anonymized sharing prevents identity bias
- 1-2 rounds optimal; more often causes semantic drift
- Sparse topology (each agent sees k neighbors) reduces cost 40-50%
"""

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import List, Optional, Dict
from enum import Enum

logger = logging.getLogger(__name__)

from ..agents.base import BaseAgent, Response, Context, Critique


class TopologyType(Enum):
    """Communication topology types."""
    FULLY_CONNECTED = "fully_connected"  # All agents see all others
    SPARSE_RING = "sparse_ring"  # Each agent sees k neighbors in ring
    SPARSE_RANDOM = "sparse_random"  # Each agent sees k random others
    HIERARCHICAL = "hierarchical"  # Tree structure


@dataclass
class TopologyConfig:
    """Configuration for agent communication topology."""
    topology_type: TopologyType = TopologyType.SPARSE_RING
    neighbors_k: int = 2  # For sparse topologies
    seed: Optional[int] = None  # For reproducible random topologies


@dataclass
class SoMConfig:
    """Configuration for Society of Mind framework."""
    max_rounds: int = 2
    topology: TopologyConfig = None
    anonymize: bool = True
    early_stop_on_consensus: bool = True
    consensus_threshold: float = 0.9  # Agreement rate to stop early

    def __post_init__(self):
        if self.topology is None:
            self.topology = TopologyConfig()


class Topology:
    """Manages agent communication patterns."""

    def __init__(self, config: TopologyConfig, num_agents: int):
        self.config = config
        self.num_agents = num_agents
        # Create seeded random instance for reproducibility
        self._rng = random.Random(config.seed) if config.seed is not None else random.Random()
        self._adjacency = self._build_adjacency()

    def _build_adjacency(self) -> Dict[int, List[int]]:
        """Build adjacency list for the topology."""
        adjacency = {i: [] for i in range(self.num_agents)}

        if self.config.topology_type == TopologyType.FULLY_CONNECTED:
            for i in range(self.num_agents):
                adjacency[i] = [j for j in range(self.num_agents) if j != i]

        elif self.config.topology_type == TopologyType.SPARSE_RING:
            k = self.config.neighbors_k
            for i in range(self.num_agents):
                neighbors = []
                for offset in range(1, k + 1):
                    neighbors.append((i + offset) % self.num_agents)
                    neighbors.append((i - offset) % self.num_agents)
                adjacency[i] = list(set(neighbors))[:k]  # Limit to k

        elif self.config.topology_type == TopologyType.SPARSE_RANDOM:
            k = self.config.neighbors_k
            for i in range(self.num_agents):
                others = [j for j in range(self.num_agents) if j != i]
                adjacency[i] = self._rng.sample(others, min(k, len(others)))

        return adjacency

    def get_neighbors(self, agent_idx: int) -> List[int]:
        """Get indices of agents this agent can see."""
        return self._adjacency.get(agent_idx, [])

    def get_neighbor_responses(
        self,
        agent_idx: int,
        all_responses: List[Response]
    ) -> List[Response]:
        """Get responses from this agent's neighbors."""
        neighbor_indices = self.get_neighbors(agent_idx)
        return [all_responses[i] for i in neighbor_indices if i < len(all_responses)]


class SoMFramework:
    """
    Society of Mind debate framework.

    Implements collaborative exploration where agents:
    1. Independently generate initial responses
    2. See neighbors' responses (anonymized)
    3. Refine their own response incorporating useful insights
    4. Repeat for configured rounds

    Example:
        agents = [
            LLMAgent("gpt4", AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)),
            LLMAgent("claude", AgentConfig(model="claude-3-sonnet", role=AgentRole.PROPOSER)),
            LLMAgent("llama", AgentConfig(model="llama-3.1-70b", role=AgentRole.PROPOSER)),
        ]

        som = SoMFramework(agents, SoMConfig(max_rounds=2))
        responses = await som.explore("What is 15% of 240?")
    """

    def __init__(self, agents: List[BaseAgent], config: Optional[SoMConfig] = None):
        self.agents = agents
        self.config = config or SoMConfig()
        self.topology = Topology(self.config.topology, len(agents))

    async def explore(self, problem: str) -> List[Response]:
        """
        Run collaborative exploration on the problem.

        Args:
            problem: The problem to solve

        Returns:
            List of final responses from all agents
        """
        # Round 0: Independent generation (parallel)
        context = Context(problem=problem, round_num=0, anonymized=self.config.anonymize)
        responses = list(await asyncio.gather(*[
            agent.generate(context) for agent in self.agents
        ]))

        # Refinement rounds
        for round_num in range(1, self.config.max_rounds + 1):
            # Check for early stopping
            if self.config.early_stop_on_consensus:
                agreement = self._calculate_agreement(responses)
                if agreement >= self.config.consensus_threshold:
                    break

            # Each agent refines based on neighbors (parallel)
            async def refine_agent(i: int, agent: BaseAgent) -> Response:
                # Get neighbor responses
                neighbor_responses = self.topology.get_neighbor_responses(i, responses)

                # Anonymize if configured
                if self.config.anonymize:
                    neighbor_responses = [
                        agent.anonymize_response(r) for r in neighbor_responses
                    ]

                # Build context for refinement
                ctx = Context(
                    problem=problem,
                    round_num=round_num,
                    previous_responses=neighbor_responses,
                    anonymized=self.config.anonymize,
                )

                # Generate critiques from neighbors' perspectives
                critiques = []
                for nr in neighbor_responses:
                    # Implicit critique: if neighbor has different answer, that's feedback
                    if nr.answer and responses[i].answer and nr.answer != responses[i].answer:
                        critiques.append(Critique(
                            agent_id=nr.agent_id,
                            target_response_id=responses[i].agent_id,
                            critique_type="alternative",
                            content=f"Alternative answer proposed: {nr.answer}",
                            confidence=nr.confidence,
                        ))

                # Refine response
                refined = await agent.refine(responses[i], critiques, ctx)
                refined.round_num = round_num
                return refined

            refined_responses = list(await asyncio.gather(*[
                refine_agent(i, agent) for i, agent in enumerate(self.agents)
            ]))
            responses = refined_responses

        return responses

    def _calculate_agreement(self, responses: List[Response]) -> float:
        """Calculate agreement rate among responses."""
        if not responses:
            return 0.0

        answers = [r.answer for r in responses if r.answer is not None]
        if len(answers) == 0:
            return 0.0

        # Find most common answer
        from collections import Counter
        counter = Counter(answers)
        most_common_count = counter.most_common(1)[0][1]

        return most_common_count / len(answers)

    def synthesize(self, responses: List[Response]) -> Response:
        """
        Synthesize final answer from all responses.

        Uses confidence-weighted voting for reasoning tasks.
        """
        if not responses:
            raise ValueError("No responses to synthesize")

        # Confidence-weighted voting
        answer_scores: Dict[str, float] = {}
        for r in responses:
            if r.answer:
                answer_scores[r.answer] = answer_scores.get(r.answer, 0) + r.confidence

        if not answer_scores:
            # Fallback to first response
            return responses[0]

        # Select highest-scoring answer
        best_answer = max(answer_scores.items(), key=lambda x: x[1])[0]

        # Find response with this answer and highest confidence
        matching = [r for r in responses if r.answer == best_answer]
        best_response = max(matching, key=lambda r: r.confidence)

        return Response(
            agent_id="som_synthesis",
            content=best_response.content,
            answer=best_answer,
            reasoning=best_response.reasoning,
            confidence=answer_scores[best_answer] / len(responses),
            evidence=best_response.evidence,
            round_num=best_response.round_num,
        )
