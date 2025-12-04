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

from dataclasses import dataclass
from typing import Optional, List
from enum import Enum

from ..agents.base import BaseAgent, Response, Context, Critique, AgentRole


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
        min_idx = severity_order.index(self.config.min_severity_for_revision)
        critique_idx = severity_order.index(critique.severity)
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

        Returns decision on whether to accept, revise, or replace.
        """
        # Build adjudication context
        adjudication_context = Context(
            problem=context.problem,
            round_num=context.round_num,
            previous_responses=[candidate],
            previous_critiques=[critique],
            moderator_synthesis=defense,
        )

        # Get moderator decision
        decision = await self.moderator.generate(adjudication_context)

        # Parse decision (simplified - real implementation would be more robust)
        outcome = self._parse_decision(decision)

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
                answer=None,  # Would need to extract
                confidence=critique.confidence,
                round_num=context.round_num,
            )

        return ChallengeResult(
            outcome=outcome,
            response=final_response,
            challenge=critique,
            defense=defense,
            moderator_reasoning=decision.reasoning,
        )

    def _parse_decision(self, decision: Response) -> ChallengeOutcome:
        """Parse moderator's decision into an outcome."""
        content_lower = decision.content.lower()

        if "replace" in content_lower or "challenger" in content_lower:
            return ChallengeOutcome.REPLACED
        elif "revise" in content_lower or "modify" in content_lower:
            return ChallengeOutcome.REVISED
        else:
            return ChallengeOutcome.ACCEPTED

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
    """

    def __init__(self, agent_id: str, config, complexity_threshold: float = 0.5):
        super().__init__(agent_id, config)
        self.complexity_threshold = complexity_threshold

    async def generate(self, context: Context) -> Response:
        """Generate dissenting perspective."""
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
        """Generate critical but constructive critique."""
        # Always look for potential issues, but calibrate tone
        complexity = self._assess_complexity(context)

        # Higher complexity = more aggressive critique
        severity = "critical" if complexity > 0.8 else "major" if complexity > 0.5 else "minor"

        return Critique(
            agent_id=self.agent_id,
            target_response_id=response.agent_id,
            critique_type="flaw",
            content="[Catfish critique would be generated here]",
            severity=severity,
            confidence=complexity,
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
        """Generate substantive dissenting perspective."""
        # Would use LLM to generate alternative viewpoint
        return Response(
            agent_id=self.agent_id,
            content="[Dissenting perspective would be generated here]",
            confidence=0.7,
            round_num=context.round_num,
        )
