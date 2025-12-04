"""Tests for agent implementations."""

import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents import AgentConfig, AgentRole, Context, create_agent, get_provider
from src.agents.oai_cli.parsing import GenerationOutput, CritiqueOutput, RefinementOutput


class TestAgentFactory:
    """Tests for agent factory."""

    def test_get_provider_openai(self):
        """Test OpenAI provider detection."""
        assert get_provider("gpt-4") == "openai"
        assert get_provider("gpt-4o") == "openai"
        assert get_provider("gpt-4o-mini") == "openai"
        assert get_provider("o1") == "openai"
        assert get_provider("o3-mini") == "openai"

    def test_get_provider_anthropic(self):
        """Test Anthropic provider detection."""
        assert get_provider("claude-3-opus") == "anthropic"
        assert get_provider("claude-3-sonnet") == "anthropic"
        assert get_provider("claude-3-5-sonnet") == "anthropic"

    def test_get_provider_unknown(self):
        """Test unknown provider raises error."""
        with pytest.raises(ValueError):
            get_provider("llama-3")

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    def test_create_agent_openai(self):
        """Test creating OpenAI agent."""
        config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)
        agent = create_agent("test", config)
        assert agent.__class__.__name__ == "OpenAIAgent"

    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
    def test_create_agent_anthropic(self):
        """Test creating Anthropic agent."""
        config = AgentConfig(model="claude-3-sonnet", role=AgentRole.PROPOSER)
        agent = create_agent("test", config)
        assert agent.__class__.__name__ == "AnthropicAgent"


class TestOpenAIParsing:
    """Tests for OpenAI structured output parsing."""

    def test_generation_output_valid(self):
        """Test valid generation output parsing."""
        output = GenerationOutput(
            answer="42",
            reasoning="The answer is 42 because...",
            confidence=0.95,
            evidence=["fact 1", "fact 2"],
        )
        assert output.answer == "42"
        assert output.confidence == 0.95

    def test_generation_output_from_json(self):
        """Test parsing generation output from JSON."""
        json_str = '{"answer": "42", "reasoning": "step by step", "confidence": 0.8}'
        output = GenerationOutput.model_validate_json(json_str)
        assert output.answer == "42"
        assert output.confidence == 0.8

    def test_critique_output_valid(self):
        """Test valid critique output parsing."""
        output = CritiqueOutput(
            critique_type="flaw",
            issue="The reasoning is incorrect",
            span="step 2",
            fix="Should be X instead of Y",
            severity="major",
            confidence=0.9,
        )
        assert output.critique_type == "flaw"
        assert output.severity == "major"

    def test_refinement_output_valid(self):
        """Test valid refinement output parsing."""
        output = RefinementOutput(
            answer="43",
            reasoning="Updated reasoning...",
            changes="Fixed the calculation error",
            confidence=0.95,
        )
        assert output.answer == "43"
        assert output.changes == "Fixed the calculation error"


class TestAnthropicParsing:
    """Tests for Anthropic tool-based parsing."""

    def test_generation_tool_schema(self):
        """Test generation tool has required fields."""
        from src.agents.ant_cli.parsing import GENERATION_TOOL

        schema = GENERATION_TOOL["input_schema"]
        assert "answer" in schema["properties"]
        assert "reasoning" in schema["properties"]
        assert "confidence" in schema["properties"]
        assert "answer" in schema["required"]

    def test_critique_tool_schema(self):
        """Test critique tool has required fields."""
        from src.agents.ant_cli.parsing import CRITIQUE_TOOL

        schema = CRITIQUE_TOOL["input_schema"]
        assert "critique_type" in schema["properties"]
        assert "issue" in schema["properties"]
        assert "span" in schema["properties"]
        assert "severity" in schema["properties"]


class TestAgentConfig:
    """Tests for agent configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)
        assert config.temperature == 0.7
        assert config.max_tokens == 2048
        assert config.anonymize_self is True

    def test_custom_config(self):
        """Test custom configuration."""
        config = AgentConfig(
            model="gpt-4",
            role=AgentRole.CHALLENGER,
            temperature=0.5,
            max_tokens=1024,
            evidence_required=True,
        )
        assert config.temperature == 0.5
        assert config.role == AgentRole.CHALLENGER


class TestContext:
    """Tests for debate context."""

    def test_empty_context(self):
        """Test creating empty context."""
        context = Context(problem="What is 2+2?", round_num=0)
        assert context.problem == "What is 2+2?"
        assert context.round_num == 0
        assert context.previous_responses == []

    def test_anonymized_context(self):
        """Test anonymized context flag."""
        context = Context(problem="test", round_num=0, anonymized=True)
        assert context.anonymized is True
