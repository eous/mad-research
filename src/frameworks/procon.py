"""
Pro/Con Debate Framework Implementation.

Structured adversarial challenge where:
- Challenger must identify specific flaws with evidence
- Defender must justify with reasoning
- Meta-moderator adjudicates based on substance

Key principles:
- Evidence-based challenges (not just criticism)
- Substantiveness gating (ignore trivial challenges)
- Confidence calibration for fair judging
"""

import logging
from dataclasses import dataclass
from typing import Optional, List
from enum import Enum

logger = logging.getLogger(__name__)

from ..agents.base import Adjudication, BaseAgent, Response, Context, Critique, AgentRole


class ChallengeOutcome(Enum):
    """Outcome of a challenge round."""
    ACCEPTED = "accepted"  # Original response stands
    REVISED = "revised"  # Response modified based on challenge
    REPLACED = "replaced"  # Challenger's alternative adopted


@dataclass
class ChallengeResult:
    """Result of a Pro/Con challenge."""
    outcome: ChallengeOutcome
    response: Response
    challenge: Optional[Critique] = None
    defense: Optional[str] = None
    moderator_reasoning: Optional[str] = None
    adjudication: Optional[Adjudication] = None  # Full structured adjudication


@dataclass
class BiasStats:
    """Statistics for detecting moderator bias."""
    total_adjudications: int = 0
    challenger_wins: int = 0  # replaced outcomes
    defender_wins: int = 0  # accepted outcomes
    revisions: int = 0  # revised outcomes
    avg_challenger_score: float = 0.0
    avg_defender_score: float = 0.0

    def update(self, adjudication: Adjudication, outcome: ChallengeOutcome) -> None:
        """Update stats with a new adjudication result."""
        self.total_adjudications += 1

        if outcome == ChallengeOutcome.REPLACED:
            self.challenger_wins += 1
        elif outcome == ChallengeOutcome.ACCEPTED:
            self.defender_wins += 1
        else:
            self.revisions += 1

        # Update running averages
        n = self.total_adjudications
        self.avg_challenger_score = (
            (self.avg_challenger_score * (n - 1) + adjudication.challenger_score) / n
        )
        self.avg_defender_score = (
            (self.avg_defender_score * (n - 1) + adjudication.defender_score) / n
        )

    @property
    def challenger_win_rate(self) -> float:
        """Proportion of times challenger wins (replaced)."""
        if self.total_adjudications == 0:
            return 0.0
        return self.challenger_wins / self.total_adjudications

    @property
    def defender_win_rate(self) -> float:
        """Proportion of times defender wins (accepted)."""
        if self.total_adjudications == 0:
            return 0.0
        return self.defender_wins / self.total_adjudications

    @property
    def revision_rate(self) -> float:
        """Proportion of times response is revised."""
        if self.total_adjudications == 0:
            return 0.0
        return self.revisions / self.total_adjudications

    def is_biased(self, threshold: float = 0.8) -> bool:
        """Check if moderator shows significant bias toward one side.

        Args:
            threshold: Win rate above which we consider bias (default 0.8 = 80%)

        Returns:
            True if either side wins more than threshold of the time
        """
        if self.total_adjudications < 5:
            return False  # Not enough data

        return self.challenger_win_rate > threshold or self.defender_win_rate > threshold

    def get_bias_direction(self) -> Optional[str]:
        """Get direction of bias if any.

        Returns:
            "challenger", "defender", or None if no significant bias
        """
        if not self.is_biased():
            return None
        if self.challenger_win_rate > self.defender_win_rate:
            return "challenger"
        return "defender"


@dataclass
class ProConConfig:
    """Configuration for Pro/Con framework."""
    # Challenge requirements
    require_specific_spans: bool = True
    require_proposed_fix: bool = True
    require_evidence: bool = True

    # Substantiveness thresholds
    min_challenge_confidence: float = 0.6
    min_severity_for_revision: str = "major"  # minor, major, critical

    # Judge calibration
    use_confidence_weighting: bool = True
    position_swap_for_bias: bool = True  # Swap positions to detect bias

    # Bias detection
    bias_threshold: float = 0.8  # Warn if one side wins > 80% of time


class ProConFramework:
    """
    Pro/Con adversarial debate framework.

    Implements structured challenge where:
    1. Challenger reviews candidate response
    2. Challenger must cite specific spans and propose fixes
    3. Defender justifies the original response
    4. Meta-moderator decides outcome

    Example:
        challenger = LLMAgent("challenger", AgentConfig(
            model="gpt-4",
            role=AgentRole.CHALLENGER
        ))
        defender = LLMAgent("defender", AgentConfig(
            model="claude-3-sonnet",
            role=AgentRole.DEFENDER
        ))
        moderator = LLMAgent("moderator", AgentConfig(
            model="gpt-4",
            role=AgentRole.MODERATOR
        ))

        procon = ProConFramework(challenger, defender, moderator, ProConConfig())
        result = await procon.challenge(candidate_response, context)
    """

    def __init__(
        self,
        challenger: BaseAgent,
        defender: BaseAgent,
        moderator: BaseAgent,
        config: Optional[ProConConfig] = None
    ):
        self.challenger = challenger
        self.defender = defender
        self.moderator = moderator
        self.config = config or ProConConfig()
        self.bias_stats = BiasStats()

    async def challenge(
        self,
        candidate: Response,
        context: Context
    ) -> ChallengeResult:
        """
        Run adversarial challenge on a candidate response.

        Args:
            candidate: The response to challenge
            context: Current debate context

        Returns:
            ChallengeResult with outcome and final response
        """
        # Step 1: Challenger generates critique
        critique = await self.challenger.critique(candidate, context)

        # Step 2: Check if challenge is substantive
        if not self._is_substantive(critique):
            return ChallengeResult(
                outcome=ChallengeOutcome.ACCEPTED,
                response=candidate,
                challenge=critique,
                moderator_reasoning="Challenge not substantive; original accepted."
            )

        # Step 3: Defender responds
        defense = await self._generate_defense(candidate, critique, context)

        # Step 4: Moderator adjudicates
        return await self._adjudicate(candidate, critique, defense, context)

    def _is_substantive(self, critique: Critique) -> bool:
        """
        Check if a critique meets substantiveness requirements.

        A substantive critique must:
        - Have sufficient confidence
        - Meet severity threshold
        - Cite specific spans (if required)
        - Propose a fix (if required)
        """
        # Confidence check
        if critique.confidence < self.config.min_challenge_confidence:
            return False

        # Severity check
        severity_order = ["minor", "major", "critical"]
        try:
            min_idx = severity_order.index(self.config.min_severity_for_revision)
        except ValueError:
            # Invalid config severity, default to "major"
            min_idx = severity_order.index("major")

        try:
            critique_idx = severity_order.index(critique.severity)
        except ValueError:
            # Invalid critique severity, treat as minor (most conservative)
            critique_idx = 0

        if critique_idx < min_idx:
            return False

        # Specific spans required
        if self.config.require_specific_spans and not critique.specific_spans:
            return False

        # Proposed fix required
        if self.config.require_proposed_fix and not critique.proposed_fix:
            return False

        return True

    async def _generate_defense(
        self,
        candidate: Response,
        critique: Critique,
        context: Context
    ) -> str:
        """Generate defense for the candidate response."""
        defense_context = Context(
            problem=context.problem,
            round_num=context.round_num,
            previous_responses=[candidate],
            previous_critiques=[critique],
        )

        # Use defender agent to generate defense
        defense_response = await self.defender.generate(defense_context)
        return defense_response.content

    async def _adjudicate(
        self,
        candidate: Response,
        critique: Critique,
        defense: str,
        context: Context
    ) -> ChallengeResult:
        """
        Moderator adjudicates between challenge and defense.

        Uses structured adjudication for reliable decision parsing.
        Returns decision on whether to accept, revise, or replace.
        """
        # Get structured adjudication from moderator
        adjudication = await self.moderator.adjudicate(
            candidate, critique, defense, context
        )

        # Map decision string to outcome enum
        decision_map = {
            "accept": ChallengeOutcome.ACCEPTED,
            "revise": ChallengeOutcome.REVISED,
            "replace": ChallengeOutcome.REPLACED,
        }
        outcome = decision_map.get(adjudication.decision, ChallengeOutcome.ACCEPTED)

        # Log adjudication details
        logger.info(
            f"Adjudication: {outcome.value} "
            f"(challenger={adjudication.challenger_score:.2f}, "
            f"defender={adjudication.defender_score:.2f}, "
            f"critique={adjudication.critique_validity}, "
            f"defense={adjudication.defense_adequacy})"
        )

        if outcome == ChallengeOutcome.ACCEPTED:
            final_response = candidate
        elif outcome == ChallengeOutcome.REVISED:
            # Generate revised response incorporating valid critique points
            final_response = await self._generate_revision(
                candidate, critique, defense, context
            )
        else:  # REPLACED
            final_response = Response(
                agent_id="challenger_alternative",
                content=critique.proposed_fix or critique.content,
                answer=critique.proposed_fix,  # Use proposed fix as answer
                confidence=critique.confidence,
                round_num=context.round_num,
            )

        # Track bias statistics
        self.bias_stats.update(adjudication, outcome)

        # Warn if bias detected
        if self.bias_stats.is_biased(self.config.bias_threshold):
            bias_dir = self.bias_stats.get_bias_direction()
            logger.warning(
                f"Potential moderator bias detected toward {bias_dir}: "
                f"challenger_win_rate={self.bias_stats.challenger_win_rate:.1%}, "
                f"defender_win_rate={self.bias_stats.defender_win_rate:.1%} "
                f"(n={self.bias_stats.total_adjudications})"
            )

        return ChallengeResult(
            outcome=outcome,
            response=final_response,
            challenge=critique,
            defense=defense,
            moderator_reasoning=adjudication.reasoning,
            adjudication=adjudication,
        )

    def get_bias_stats(self) -> BiasStats:
        """Get current bias statistics.

        Returns:
            BiasStats with win rates and bias detection
        """
        return self.bias_stats

    def reset_bias_stats(self) -> None:
        """Reset bias tracking statistics."""
        self.bias_stats = BiasStats()

    async def _generate_revision(
        self,
        candidate: Response,
        critique: Critique,
        defense: str,
        context: Context
    ) -> Response:
        """Generate revised response incorporating valid critique points."""
        # Use defender to refine based on critique
        revised = await self.defender.refine(
            candidate,
            [critique],
            context
        )
        revised.agent_id = "revised"
        return revised


class CatfishAgent(BaseAgent):
    """
    Catfish Agent: Structured dissenter to prevent premature consensus.

    Based on "Silence is Not Consensus" paper (2025).

    Key mechanisms:
    - Complexity-aware intervention: Engage more on difficult problems
    - Tone-calibrated critique: Balance challenge with collaboration

    Uses a wrapped LLM agent for actual dissent and critique generation.
    """

    def __init__(
        self,
        agent_id: str,
        config,
        complexity_threshold: float = 0.5,
        wrapped_agent: Optional[BaseAgent] = None,
    ):
        super().__init__(agent_id, config)
        self.complexity_threshold = complexity_threshold

        # Create or use provided wrapped agent for LLM calls
        if wrapped_agent is not None:
            self._wrapped_agent = wrapped_agent
        else:
            from ..agents.factory import create_agent
            self._wrapped_agent = create_agent(f"{agent_id}_wrapped", config)

    async def generate(self, context: Context) -> Response:
        """Generate dissenting perspective (PLACEHOLDER - returns static response)."""
        # Assess problem complexity
        complexity = self._assess_complexity(context)

        if complexity < self.complexity_threshold:
            # Low complexity: Minimal intervention
            return Response(
                agent_id=self.agent_id,
                content="No significant concerns with current consensus.",
                confidence=0.3,
                round_num=context.round_num,
            )

        # High complexity: Active dissent
        return await self._generate_dissent(context)

    async def critique(self, response: Response, context: Context) -> Critique:
        """Generate critical but constructive critique using wrapped LLM agent."""
        # Assess complexity to calibrate critique
        complexity = self._assess_complexity(context)

        # Higher complexity = more aggressive critique
        severity = "critical" if complexity > 0.8 else "major" if complexity > 0.5 else "minor"

        # Use wrapped agent to generate LLM-backed critique
        llm_critique = await self._wrapped_agent.critique(response, context)

        # Override severity based on complexity assessment
        return Critique(
            agent_id=self.agent_id,
            target_response_id=response.agent_id,
            critique_type=llm_critique.critique_type,
            content=llm_critique.content,
            specific_spans=llm_critique.specific_spans,
            proposed_fix=llm_critique.proposed_fix,
            severity=severity,
            confidence=max(llm_critique.confidence, complexity),
        )

    async def refine(
        self,
        response: Response,
        critiques: List[Critique],
        context: Context
    ) -> Response:
        """Catfish doesn't refine own responses - maintains dissent."""
        return response

    def _assess_complexity(self, context: Context) -> float:
        """
        Assess problem complexity to calibrate intervention.

        Factors:
        - Problem length
        - Disagreement among previous responses
        - Average confidence of previous responses
        """
        score = 0.5  # Base complexity

        # Longer problems tend to be more complex
        if len(context.problem) > 500:
            score += 0.2

        # High disagreement indicates complexity
        if context.previous_responses:
            answers = [r.answer for r in context.previous_responses if r.answer]
            if len(set(answers)) > 1:
                score += 0.2

            # Low average confidence indicates uncertainty
            avg_conf = sum(r.confidence for r in context.previous_responses) / len(context.previous_responses)
            if avg_conf < 0.6:
                score += 0.1

        return min(score, 1.0)

    async def _generate_dissent(self, context: Context) -> Response:
        """Generate substantive dissenting perspective using wrapped LLM agent."""
        # Use wrapped agent to generate LLM-backed dissent
        llm_response = await self._wrapped_agent.generate(context)

        # Return response with catfish agent ID
        return Response(
            agent_id=self.agent_id,
            content=llm_response.content,
            answer=llm_response.answer,
            reasoning=llm_response.reasoning,
            confidence=llm_response.confidence,
            evidence=llm_response.evidence,
            round_num=context.round_num,
            tokens_used=llm_response.tokens_used,
            latency_ms=llm_response.latency_ms,
        )
