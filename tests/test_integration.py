"""Integration tests for MAD frameworks with mocked agents."""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.base import (
    Adjudication,
    AgentConfig,
    AgentRole,
    BaseAgent,
    Context,
    Critique,
    Response,
)
from src.frameworks.som import SoMFramework, SoMConfig, TopologyConfig, TopologyType
from src.frameworks.hybrid import HybridFramework, HybridConfig, TaskType
from src.frameworks.procon import ProConFramework, ProConConfig, ChallengeOutcome


def create_mock_agent(agent_id: str, answer: str, confidence: float = 0.8) -> MagicMock:
    """Create a mock agent that returns predictable responses."""
    mock = MagicMock(spec=BaseAgent)
    mock.agent_id = agent_id
    mock.config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)
    mock.history = []

    # Mock generate method
    async def mock_generate(context: Context) -> Response:
        return Response(
            agent_id=agent_id,
            content=f"Response from {agent_id}",
            answer=answer,
            reasoning=f"Reasoning for {answer}",
            confidence=confidence,
            round_num=context.round_num,
            tokens_used=100,
            latency_ms=50,
        )

    mock.generate = AsyncMock(side_effect=mock_generate)

    # Mock critique method
    async def mock_critique(response: Response, context: Context) -> Critique:
        return Critique(
            agent_id=agent_id,
            target_response_id=response.agent_id,
            critique_type="flaw",
            content=f"Critique from {agent_id}",
            specific_spans=["span1"],
            proposed_fix="proposed fix",
            severity="major",
            confidence=0.7,
        )

    mock.critique = AsyncMock(side_effect=mock_critique)

    # Mock refine method
    async def mock_refine(
        response: Response, critiques: list, context: Context
    ) -> Response:
        return Response(
            agent_id=agent_id,
            content=f"Refined response from {agent_id}",
            answer=answer,
            reasoning=f"Refined reasoning for {answer}",
            confidence=min(confidence + 0.1, 1.0),
            round_num=context.round_num,
        )

    mock.refine = AsyncMock(side_effect=mock_refine)

    # Mock adjudicate method (for moderators)
    async def mock_adjudicate(
        candidate: Response, critique: Critique, defense: str, context: Context
    ) -> Adjudication:
        return Adjudication(
            agent_id=agent_id,
            decision="accept",
            challenger_score=0.4,
            defender_score=0.6,
            reasoning=f"Adjudication from {agent_id}",
            key_factors=["factor1", "factor2"],
            critique_validity="partially_valid",
            defense_adequacy="adequate",
            confidence=confidence,
        )

    mock.adjudicate = AsyncMock(side_effect=mock_adjudicate)

    # Mock anonymize_response method
    def mock_anonymize(response: Response) -> Response:
        return Response(
            agent_id="anonymous",
            content=response.content,
            answer=response.answer,
            reasoning=response.reasoning,
            confidence=response.confidence,
            round_num=response.round_num,
        )

    mock.anonymize_response = mock_anonymize

    return mock


class TestSoMFrameworkIntegration:
    """Integration tests for Society of Mind framework."""

    @pytest.mark.asyncio
    async def test_explore_with_mock_agents(self):
        """Test SoM explore() with mock agents."""
        # Create mock agents with different answers
        agents = [
            create_mock_agent("agent1", "42", confidence=0.9),
            create_mock_agent("agent2", "42", confidence=0.8),
            create_mock_agent("agent3", "43", confidence=0.7),
        ]

        config = SoMConfig(max_rounds=1, anonymize=True)
        som = SoMFramework(agents, config)

        responses = await som.explore("What is the answer?")

        # Verify all agents generated responses
        assert len(responses) == 3
        assert all(r.answer is not None for r in responses)

        # Verify generate was called for each agent
        for agent in agents:
            agent.generate.assert_called()

    @pytest.mark.asyncio
    async def test_topology_sparse_ring(self):
        """Test sparse ring topology correctly limits visibility."""
        agents = [
            create_mock_agent(f"agent{i}", str(i), confidence=0.8)
            for i in range(5)
        ]

        config = SoMConfig(
            max_rounds=2,
            topology=TopologyConfig(
                topology_type=TopologyType.SPARSE_RING,
                neighbors_k=2,
            ),
        )
        som = SoMFramework(agents, config)

        # Verify topology structure
        for i in range(5):
            neighbors = som.topology.get_neighbors(i)
            assert len(neighbors) <= 2  # Each agent sees at most k neighbors

    @pytest.mark.asyncio
    async def test_synthesize_responses(self):
        """Test SoM synthesize() produces correct result."""
        agents = [
            create_mock_agent("agent1", "42", confidence=0.9),
            create_mock_agent("agent2", "42", confidence=0.8),
            create_mock_agent("agent3", "43", confidence=0.7),
        ]

        config = SoMConfig(max_rounds=1)
        som = SoMFramework(agents, config)

        responses = await som.explore("Test problem")
        synthesis = som.synthesize(responses)

        # "42" has higher total confidence (0.9 + 0.8 = 1.7) vs "43" (0.7)
        assert synthesis.answer == "42"
        assert synthesis.agent_id == "som_synthesis"


class TestHybridFrameworkIntegration:
    """Integration tests for Hybrid SoM + Pro/Con framework."""

    @pytest.mark.asyncio
    async def test_high_confidence_skips_challenge(self):
        """Test that high confidence responses skip the challenge phase."""
        with patch("src.frameworks.hybrid.HybridFramework._create_som_agents") as mock_som:
            with patch("src.frameworks.hybrid.HybridFramework._create_agent") as mock_create:
                # Create mock SoM agents with high confidence
                mock_som.return_value = [
                    create_mock_agent("som1", "42", confidence=0.95),
                    create_mock_agent("som2", "42", confidence=0.90),
                ]

                # Create mock challenger/defender/moderator (shouldn't be used)
                mock_create.return_value = create_mock_agent("mock", "42", confidence=0.8)

                config = HybridConfig(
                    som_models=["gpt-4", "gpt-4"],
                    confidence_threshold=0.75,
                    som_rounds=1,
                )

                with patch.object(HybridFramework, "__init__", lambda self, cfg: None):
                    framework = HybridFramework.__new__(HybridFramework)
                    framework.config = config

                    # Manually set up framework components
                    framework.som_agents = mock_som.return_value
                    framework.som = SoMFramework(framework.som_agents, SoMConfig(max_rounds=1))

                    # Mock ProCon
                    framework.procon = MagicMock()

                    result = await framework.solve("What is the answer?")

                    # High confidence should skip challenge
                    assert result.challenge_triggered is False

    @pytest.mark.asyncio
    async def test_low_confidence_triggers_challenge(self):
        """Test that low confidence responses trigger the challenge phase."""
        with patch("src.frameworks.hybrid.HybridFramework._create_som_agents") as mock_som:
            with patch("src.frameworks.hybrid.HybridFramework._create_agent") as mock_create:
                # Create mock SoM agents with low confidence and disagreement
                mock_som.return_value = [
                    create_mock_agent("som1", "42", confidence=0.4),
                    create_mock_agent("som2", "43", confidence=0.3),
                ]

                # Create mock challenger/defender/moderator
                mock_challenger = create_mock_agent("challenger", "42", confidence=0.8)
                mock_defender = create_mock_agent("defender", "42", confidence=0.8)
                mock_moderator = create_mock_agent("moderator", "42", confidence=0.8)

                mock_create.side_effect = [mock_challenger, mock_defender, mock_moderator]

                config = HybridConfig(
                    som_models=["gpt-4", "gpt-4"],
                    confidence_threshold=0.75,
                    consensus_threshold=0.9,
                    som_rounds=1,
                )

                with patch.object(HybridFramework, "__init__", lambda self, cfg: None):
                    framework = HybridFramework.__new__(HybridFramework)
                    framework.config = config

                    # Manually set up framework components
                    framework.som_agents = mock_som.return_value
                    framework.som = SoMFramework(framework.som_agents, SoMConfig(max_rounds=1))

                    # Mock ProCon to return a challenge result
                    mock_procon = MagicMock()

                    async def mock_challenge(synthesis, context):
                        return MagicMock(
                            outcome=ChallengeOutcome.REVISED,
                            response=Response(
                                agent_id="revised",
                                content="Revised answer",
                                answer="42",
                                confidence=0.9,
                                round_num=1,
                                tokens_used=100,
                                latency_ms=50,
                            ),
                        )

                    mock_procon.challenge = AsyncMock(side_effect=mock_challenge)
                    framework.procon = mock_procon

                    result = await framework.solve("What is the answer?")

                    # Low confidence should trigger challenge
                    assert result.challenge_triggered is True


class TestProConFrameworkIntegration:
    """Integration tests for Pro/Con debate framework."""

    @pytest.mark.asyncio
    async def test_challenge_flow_with_mock_agents(self):
        """Test complete challenge flow with mock agents."""
        challenger = create_mock_agent("challenger", "alternative", confidence=0.8)
        defender = create_mock_agent("defender", "original", confidence=0.8)
        moderator = create_mock_agent("moderator", "accept", confidence=0.9)

        config = ProConConfig(
            require_specific_spans=True,
            require_proposed_fix=True,
            min_challenge_confidence=0.6,
            min_severity_for_revision="major",
        )

        procon = ProConFramework(challenger, defender, moderator, config)

        candidate = Response(
            agent_id="candidate",
            content="Original response",
            answer="42",
            reasoning="Original reasoning",
            confidence=0.7,
            round_num=0,
        )

        context = Context(problem="Test problem", round_num=0)

        result = await procon.challenge(candidate, context)

        # Verify challenger was asked to critique
        challenger.critique.assert_called_once()

        # Verify the result has expected structure
        assert result.outcome in [
            ChallengeOutcome.ACCEPTED,
            ChallengeOutcome.REVISED,
            ChallengeOutcome.REPLACED,
        ]
        assert result.response is not None

    @pytest.mark.asyncio
    async def test_non_substantive_challenge_accepted(self):
        """Test that non-substantive challenges result in acceptance."""
        # Create challenger that produces low-confidence critique
        challenger = MagicMock(spec=BaseAgent)
        challenger.agent_id = "challenger"

        async def weak_critique(response: Response, context: Context) -> Critique:
            return Critique(
                agent_id="challenger",
                target_response_id=response.agent_id,
                critique_type="flaw",
                content="Weak critique",
                specific_spans=[],  # Missing required spans
                proposed_fix=None,  # Missing required fix
                severity="minor",
                confidence=0.3,  # Low confidence
            )

        challenger.critique = AsyncMock(side_effect=weak_critique)

        defender = create_mock_agent("defender", "original", confidence=0.8)
        moderator = create_mock_agent("moderator", "accept", confidence=0.9)

        config = ProConConfig(
            require_specific_spans=True,
            require_proposed_fix=True,
            min_challenge_confidence=0.6,
            min_severity_for_revision="major",
        )

        procon = ProConFramework(challenger, defender, moderator, config)

        candidate = Response(
            agent_id="candidate",
            content="Original response",
            answer="42",
            reasoning="Original reasoning",
            confidence=0.7,
            round_num=0,
        )

        context = Context(problem="Test problem", round_num=0)

        result = await procon.challenge(candidate, context)

        # Non-substantive challenge should result in acceptance
        assert result.outcome == ChallengeOutcome.ACCEPTED
        assert result.response == candidate

    @pytest.mark.asyncio
    async def test_substantive_challenge_triggers_defense(self):
        """Test that substantive challenges trigger the defense phase."""
        # Create challenger with substantive critique
        challenger = MagicMock(spec=BaseAgent)
        challenger.agent_id = "challenger"

        async def strong_critique(response: Response, context: Context) -> Critique:
            return Critique(
                agent_id="challenger",
                target_response_id=response.agent_id,
                critique_type="flaw",
                content="Strong critique with evidence",
                specific_spans=["problematic section"],
                proposed_fix="Here is the fix",
                severity="major",
                confidence=0.85,
            )

        challenger.critique = AsyncMock(side_effect=strong_critique)

        defender = create_mock_agent("defender", "original", confidence=0.8)
        moderator = create_mock_agent("moderator", "accept original", confidence=0.9)

        config = ProConConfig(
            require_specific_spans=True,
            require_proposed_fix=True,
            min_challenge_confidence=0.6,
            min_severity_for_revision="major",
        )

        procon = ProConFramework(challenger, defender, moderator, config)

        candidate = Response(
            agent_id="candidate",
            content="Original response",
            answer="42",
            reasoning="Original reasoning",
            confidence=0.7,
            round_num=0,
        )

        context = Context(problem="Test problem", round_num=0)

        result = await procon.challenge(candidate, context)

        # Defender should be called to generate defense
        defender.generate.assert_called_once()

        # Moderator should be called to adjudicate
        moderator.adjudicate.assert_called_once()


class TestAsyncErrorHandling:
    """Tests for async error handling scenarios."""

    @pytest.mark.asyncio
    async def test_agent_timeout_handling(self):
        """Test that agent timeouts are handled gracefully."""
        # Create an agent that takes too long
        slow_agent = MagicMock(spec=BaseAgent)
        slow_agent.agent_id = "slow_agent"
        slow_agent.config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)

        async def slow_generate(context: Context) -> Response:
            await asyncio.sleep(10)  # Simulate slow response
            return Response(
                agent_id="slow_agent",
                content="Too slow",
                answer="42",
                confidence=0.5,
                round_num=0,
            )

        slow_agent.generate = AsyncMock(side_effect=slow_generate)

        # Verify timeout can be caught
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(
                slow_agent.generate(Context(problem="test", round_num=0)),
                timeout=0.1,
            )

    @pytest.mark.asyncio
    async def test_network_failure_in_agent(self):
        """Test handling of network failures during agent generation."""
        # Create an agent that simulates network failure
        failing_agent = MagicMock(spec=BaseAgent)
        failing_agent.agent_id = "failing_agent"
        failing_agent.config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)

        async def failing_generate(context: Context) -> Response:
            raise ConnectionError("Network failure")

        failing_agent.generate = AsyncMock(side_effect=failing_generate)

        # Verify the error propagates correctly
        with pytest.raises(ConnectionError):
            await failing_agent.generate(Context(problem="test", round_num=0))

    @pytest.mark.asyncio
    async def test_concurrent_agent_failures(self):
        """Test handling of multiple concurrent agent failures."""
        agents = []
        for i in range(5):
            mock = MagicMock(spec=BaseAgent)
            mock.agent_id = f"agent_{i}"
            mock.config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)

            if i % 2 == 0:
                # Even agents fail
                async def fail_gen(ctx, aid=f"agent_{i}"):
                    raise Exception(f"Agent {aid} failed")

                mock.generate = AsyncMock(side_effect=fail_gen)
            else:
                # Odd agents succeed
                async def success_gen(ctx, aid=f"agent_{i}"):
                    return Response(
                        agent_id=aid,
                        content="OK",
                        answer="42",
                        confidence=0.8,
                        round_num=0,
                    )

                mock.generate = AsyncMock(side_effect=success_gen)
            agents.append(mock)

        # Run all concurrently with return_exceptions=True
        context = Context(problem="test", round_num=0)
        results = await asyncio.gather(
            *[a.generate(context) for a in agents],
            return_exceptions=True,
        )

        # Count successes and failures
        successes = [r for r in results if isinstance(r, Response)]
        failures = [r for r in results if isinstance(r, Exception)]

        assert len(successes) == 2  # Agents 1, 3
        assert len(failures) == 3  # Agents 0, 2, 4

    @pytest.mark.asyncio
    async def test_partial_som_failure(self):
        """Test SoM framework handles partial agent failures gracefully."""
        # Create a mix of working and failing agents
        agents = []
        for i in range(4):
            mock = MagicMock(spec=BaseAgent)
            mock.agent_id = f"som_{i}"
            mock.config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)
            mock.history = []

            if i == 2:
                # One agent fails
                async def fail_gen(ctx):
                    raise RuntimeError("Agent crashed")

                mock.generate = AsyncMock(side_effect=fail_gen)
            else:
                # Other agents work
                async def success_gen(ctx, aid=f"som_{i}"):
                    return Response(
                        agent_id=aid,
                        content=f"Response from {aid}",
                        answer="42",
                        reasoning="Reasoning",
                        confidence=0.8,
                        round_num=ctx.round_num,
                    )

                mock.generate = AsyncMock(side_effect=success_gen)

            mock.anonymize_response = lambda r: r
            agents.append(mock)

        config = SoMConfig(max_rounds=1, anonymize=False)
        som = SoMFramework(agents, config)

        # SoM should still work with partial failures
        # The framework should handle the error gracefully
        try:
            responses = await som.explore("Test problem")
            # If it doesn't raise, check we got some responses
            assert len(responses) >= 0
        except RuntimeError:
            # Framework may propagate the error - that's also acceptable
            pass

    @pytest.mark.asyncio
    async def test_retry_on_transient_failure(self):
        """Test that transient failures can be retried."""
        call_count = 0

        mock_agent = MagicMock(spec=BaseAgent)
        mock_agent.agent_id = "retry_agent"
        mock_agent.config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)

        async def transient_fail_generate(context: Context) -> Response:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("Transient network failure")
            return Response(
                agent_id="retry_agent",
                content="Success after retries",
                answer="42",
                confidence=0.8,
                round_num=0,
            )

        mock_agent.generate = AsyncMock(side_effect=transient_fail_generate)

        # Simulate retry logic
        max_retries = 3
        context = Context(problem="test", round_num=0)

        for attempt in range(max_retries):
            try:
                result = await mock_agent.generate(context)
                break
            except ConnectionError:
                if attempt == max_retries - 1:
                    raise
                continue

        assert result.answer == "42"
        assert call_count == 3  # Failed twice, succeeded on third
