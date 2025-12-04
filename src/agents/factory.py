"""Factory for creating agents based on model name.

Routes to the appropriate provider-specific implementation based on model prefix.
"""

from .base import AgentConfig, BaseAgent


def create_agent(agent_id: str, config: AgentConfig) -> BaseAgent:
    """Create an agent based on the model specified in config.

    Args:
        agent_id: Unique identifier for the agent
        config: Agent configuration including model name

    Returns:
        Appropriate BaseAgent subclass instance

    Raises:
        ValueError: If model prefix is not recognized
    """
    model = config.model.lower()

    # OpenAI models
    if model.startswith("gpt-") or model.startswith("o1") or model.startswith("o3"):
        from .oai_cli.agent import OpenAIAgent

        return OpenAIAgent(agent_id, config)

    # Anthropic models
    if model.startswith("claude-"):
        from .ant_cli.agent import AnthropicAgent

        return AnthropicAgent(agent_id, config)

    raise ValueError(
        f"Unknown model: {config.model}. "
        f"Supported prefixes: gpt-, o1, o3 (OpenAI), claude- (Anthropic)"
    )


def get_provider(model: str) -> str:
    """Get provider name for a model.

    Args:
        model: Model name/identifier

    Returns:
        Provider name: 'openai' or 'anthropic'
    """
    model_lower = model.lower()

    if model_lower.startswith("gpt-") or model_lower.startswith("o1") or model_lower.startswith("o3"):
        return "openai"

    if model_lower.startswith("claude-"):
        return "anthropic"

    raise ValueError(f"Unknown model provider for: {model}")


# Model pricing (per 1M tokens) - Updated December 2025
# Sources:
# - OpenAI: https://openai.com/api/pricing/
# - Anthropic: https://www.anthropic.com/pricing
MODEL_PRICING = {
    # OpenAI GPT-4 family
    "gpt-4": {"input": 30.0, "output": 60.0},
    "gpt-4-turbo": {"input": 10.0, "output": 30.0},
    "gpt-4o": {"input": 2.5, "output": 10.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.6},
    # OpenAI GPT-5 family (August 2025 release)
    "gpt-5": {"input": 1.25, "output": 10.0},
    "gpt-5-mini": {"input": 0.25, "output": 2.0},
    "gpt-5-nano": {"input": 0.05, "output": 0.4},
    "gpt-5.1": {"input": 1.25, "output": 10.0},  # Assumed same as GPT-5
    # OpenAI reasoning models
    "o1": {"input": 15.0, "output": 60.0},
    "o1-mini": {"input": 3.0, "output": 12.0},
    "o3-mini": {"input": 1.1, "output": 4.4},
    # Anthropic Claude 3 family
    "claude-3-opus": {"input": 15.0, "output": 75.0},
    "claude-3-sonnet": {"input": 3.0, "output": 15.0},
    "claude-3-haiku": {"input": 0.25, "output": 1.25},
    "claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
    "claude-3-5-haiku": {"input": 0.8, "output": 4.0},
    # Anthropic Claude 4 family
    "claude-opus-4-1": {"input": 15.0, "output": 75.0},
    "claude-opus-4-5": {"input": 5.0, "output": 25.0},
    "claude-sonnet-4-5": {"input": 3.0, "output": 15.0},
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0},
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate cost in USD for token usage.

    Args:
        model: Model name
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens

    Returns:
        Estimated cost in USD
    """
    # Try exact match first
    model_lower = model.lower()
    if model_lower in MODEL_PRICING:
        pricing = MODEL_PRICING[model_lower]
    else:
        # Try prefix match (sort by length descending to match longest prefix first)
        # This ensures "gpt-4o-mini" matches before "gpt-4"
        pricing = None
        for key in sorted(MODEL_PRICING.keys(), key=len, reverse=True):
            if model_lower.startswith(key):
                pricing = MODEL_PRICING[key]
                break
        if pricing is None:
            # Default pricing for unknown models
            pricing = {"input": 10.0, "output": 30.0}

    input_cost = (input_tokens / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]

    return input_cost + output_cost
