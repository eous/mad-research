"""Anthropic-specific agent implementation.

Uses tool_choice to force structured responses via tool calls.
"""

import json
import os
import time
from typing import List

import anthropic
from anthropic import AsyncAnthropic

from ..base import (
    Adjudication,
    AgentConfig,
    BaseAgent,
    Context,
    Critique,
    Response,
)
from ..retry import retry_with_backoff
from .parsing import (
    get_adjudication_tool,
    get_critique_tool,
    get_generation_tool,
    get_refinement_tool,
    get_tool_choice,
)


# Exception types that should trigger retry with backoff
RETRYABLE_EXCEPTIONS = (anthropic.RateLimitError, anthropic.APIConnectionError)


class AnthropicAgent(BaseAgent):
    """Anthropic-specific LLM agent using tool-based structured outputs."""

    def __init__(self, agent_id: str, config: AgentConfig):
        super().__init__(agent_id, config)

        # Validate API key exists
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is not set. "
                "Please set it before creating an Anthropic agent."
            )

        self.client = AsyncAnthropic()

    async def generate(self, context: Context) -> Response:
        """Generate response using Anthropic with forced tool use."""
        messages = self._build_generation_messages(context)
        system_prompt = self.config.system_prompt or self._default_generation_system()

        start_time = time.perf_counter()
        try:
            async def _call():
                return await self.client.messages.create(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=system_prompt,
                    messages=messages,
                    tools=[get_generation_tool()],
                    tool_choice=get_tool_choice("submit_answer"),
                )

            response = await retry_with_backoff(_call, RETRYABLE_EXCEPTIONS)
        except anthropic.APIError as e:
            return Response(
                agent_id=self.agent_id,
                content=f"API Error: {str(e)}",
                answer=None,
                reasoning=None,
                confidence=0.0,
                round_num=context.round_num,
                role=self.config.role.value,
                model=self.config.model,
                system_prompt=system_prompt,
                input_messages=messages,
            )

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Extract tool use from response
        tool_input = self._extract_tool_input(response, "submit_answer")
        if tool_input is None:
            return Response(
                agent_id=self.agent_id,
                content="Failed to parse tool response",
                answer=None,
                reasoning=None,
                confidence=0.0,
                round_num=context.round_num,
                role=self.config.role.value,
                model=self.config.model,
                system_prompt=system_prompt,
                input_messages=messages,
            )

        result = Response(
            agent_id=self.agent_id,
            content=json.dumps(tool_input),
            answer=tool_input.get("answer"),
            reasoning=tool_input.get("reasoning"),
            confidence=tool_input.get("confidence", 0.5),
            evidence=tool_input.get("evidence", []),
            round_num=context.round_num,
            tokens_used=self._count_tokens(response),
            latency_ms=latency_ms,
            role=self.config.role.value,
            model=self.config.model,
            system_prompt=system_prompt,
            input_messages=messages,
        )

        self.history.append(result)
        return result

    async def critique(self, response: Response, context: Context) -> Critique:
        """Generate critique using Anthropic with forced tool use."""
        messages = self._build_critique_messages(response, context)
        system_prompt = """You are a critical reviewer. Analyze the given response and identify specific issues.
You MUST cite specific spans from the response and propose fixes for any flaws found.
Be rigorous but fair in your assessment."""

        start_time = time.perf_counter()
        try:
            async def _call():
                return await self.client.messages.create(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=system_prompt,
                    messages=messages,
                    tools=[get_critique_tool()],
                    tool_choice=get_tool_choice("submit_critique"),
                )

            api_response = await retry_with_backoff(_call, RETRYABLE_EXCEPTIONS)
        except anthropic.APIError as e:
            return Critique(
                agent_id=self.agent_id,
                target_response_id=response.agent_id,
                critique_type="flaw",
                content=f"API Error: {str(e)}",
                confidence=0.0,
            )

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Extract tool use from response
        tool_input = self._extract_tool_input(api_response, "submit_critique")
        if tool_input is None:
            return Critique(
                agent_id=self.agent_id,
                target_response_id=response.agent_id,
                critique_type="flaw",
                content="Failed to parse tool response",
                confidence=0.0,
            )

        return Critique(
            agent_id=self.agent_id,
            target_response_id=response.agent_id,
            critique_type=tool_input.get("critique_type", "flaw"),
            content=tool_input.get("issue", ""),
            specific_spans=[tool_input.get("span")] if tool_input.get("span") else [],
            proposed_fix=tool_input.get("fix"),
            severity=tool_input.get("severity", "minor"),
            confidence=tool_input.get("confidence", 0.5),
        )

    async def refine(
        self, response: Response, critiques: List[Critique], context: Context
    ) -> Response:
        """Refine response based on critiques using Anthropic."""
        if not self.should_change_position(critiques):
            return response

        messages = self._build_refinement_messages(response, critiques, context)
        system_prompt = """You are refining your previous response based on feedback.
Consider each critique carefully and update your answer if the feedback is valid.
Explain what you changed and why."""

        start_time = time.perf_counter()
        try:
            async def _call():
                return await self.client.messages.create(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=system_prompt,
                    messages=messages,
                    tools=[get_refinement_tool()],
                    tool_choice=get_tool_choice("submit_refinement"),
                )

            api_response = await retry_with_backoff(_call, RETRYABLE_EXCEPTIONS)
        except anthropic.APIError as e:
            return response

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Extract tool use from response
        tool_input = self._extract_tool_input(api_response, "submit_refinement")
        if tool_input is None:
            return response

        result = Response(
            agent_id=self.agent_id,
            content=json.dumps(tool_input),
            answer=tool_input.get("answer"),
            reasoning=tool_input.get("reasoning"),
            confidence=tool_input.get("confidence", 0.5),
            round_num=context.round_num,
            tokens_used=self._count_tokens(api_response),
            latency_ms=latency_ms,
            role=self.config.role.value,
            model=self.config.model,
            system_prompt=system_prompt,
            input_messages=messages,
        )

        self.history.append(result)
        return result

    async def adjudicate(
        self, candidate: Response, critique: Critique, defense: str, context: Context
    ) -> Adjudication:
        """Adjudicate between challenger and defender using Anthropic with forced tool use."""
        messages = self._build_adjudication_messages(candidate, critique, defense, context)
        system_prompt = """You are an impartial moderator adjudicating a debate between a challenger and defender.

Your task is to evaluate:
1. Whether the challenger's critique identifies a genuine flaw in the original response
2. Whether the defender's response adequately addresses the critique
3. What the final decision should be

Be rigorous and fair. Base your decision on the substance of the arguments, not on rhetorical skill.
Consider the original problem carefully when evaluating both positions."""

        start_time = time.perf_counter()
        try:
            async def _call():
                return await self.client.messages.create(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=system_prompt,
                    messages=messages,
                    tools=[get_adjudication_tool()],
                    tool_choice=get_tool_choice("submit_adjudication"),
                )

            api_response = await retry_with_backoff(_call, RETRYABLE_EXCEPTIONS)
        except anthropic.APIError as e:
            return Adjudication(
                agent_id=self.agent_id,
                decision="accept",
                challenger_score=0.0,
                defender_score=0.0,
                reasoning=f"API Error: {str(e)}",
                confidence=0.0,
            )

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Extract tool use from response
        tool_input = self._extract_tool_input(api_response, "submit_adjudication")
        if tool_input is None:
            return Adjudication(
                agent_id=self.agent_id,
                decision="accept",
                challenger_score=0.0,
                defender_score=0.0,
                reasoning="Failed to parse tool response",
                confidence=0.0,
            )

        return Adjudication(
            agent_id=self.agent_id,
            decision=tool_input.get("decision", "accept"),
            challenger_score=tool_input.get("challenger_score", 0.0),
            defender_score=tool_input.get("defender_score", 0.0),
            reasoning=tool_input.get("reasoning", ""),
            key_factors=tool_input.get("key_factors", []),
            critique_validity=tool_input.get("critique_validity", "partially_valid"),
            defense_adequacy=tool_input.get("defense_adequacy", "partially_adequate"),
            confidence=tool_input.get("confidence", 0.5),
            tokens_used=self._count_tokens(api_response),
            latency_ms=latency_ms,
        )

    def _extract_tool_input(
        self, response: anthropic.types.Message, tool_name: str
    ) -> dict | None:
        """Extract tool input from Anthropic response."""
        for block in response.content:
            if block.type == "tool_use" and block.name == tool_name:
                return block.input
        return None

    def _count_tokens(self, response: anthropic.types.Message) -> int:
        """Count tokens from Anthropic response."""
        if response.usage:
            return response.usage.input_tokens + response.usage.output_tokens
        return 0

    def _build_generation_messages(self, context: Context) -> List[dict]:
        """Build messages for generation request."""
        user_content = f"Problem: {context.problem}"

        if context.previous_responses and not context.anonymized:
            user_content += "\n\nPrevious responses from other agents:"
            for r in context.previous_responses:
                user_content += f"\n- Answer: {r.answer}, Confidence: {r.confidence}"

        user_content += "\n\nUse the submit_answer tool to provide your response."

        return [{"role": "user", "content": user_content}]

    def _build_critique_messages(
        self, response: Response, context: Context
    ) -> List[dict]:
        """Build messages for critique request."""
        user_content = f"""Problem: {context.problem}

Response to critique:
Answer: {response.answer}
Reasoning: {response.reasoning}

Analyze this response and use the submit_critique tool to provide your critique."""

        return [{"role": "user", "content": user_content}]

    def _build_refinement_messages(
        self, response: Response, critiques: List[Critique], context: Context
    ) -> List[dict]:
        """Build messages for refinement request."""
        critiques_text = "\n".join(
            f"- [{c.severity}] {c.content}"
            + (f" (Fix: {c.proposed_fix})" if c.proposed_fix else "")
            for c in critiques
        )

        user_content = f"""Problem: {context.problem}

Your previous response:
Answer: {response.answer}
Reasoning: {response.reasoning}

Critiques received:
{critiques_text}

Use the submit_refinement tool to provide your refined response."""

        return [{"role": "user", "content": user_content}]

    def _build_adjudication_messages(
        self, candidate: Response, critique: Critique, defense: str, context: Context
    ) -> List[dict]:
        """Build messages for adjudication request."""
        user_content = f"""## Problem
{context.problem}

## Original Response (Being Defended)
Answer: {candidate.answer}
Reasoning: {candidate.reasoning}
Confidence: {candidate.confidence}

## Challenger's Critique
Type: {critique.critique_type}
Severity: {critique.severity}
Issue: {critique.content}
Cited Span: {', '.join(critique.specific_spans) if critique.specific_spans else 'None'}
Proposed Fix: {critique.proposed_fix or 'None'}
Confidence: {critique.confidence}

## Defender's Response
{defense}

## Your Task
Evaluate both arguments and use the submit_adjudication tool to provide your decision. Consider:
- Does the critique identify a real problem with the original answer?
- Does the defense adequately address the critique?
- What is the correct final decision?"""

        return [{"role": "user", "content": user_content}]

    def _default_generation_system(self) -> str:
        """Default system prompt for generation."""
        return """You are a reasoning agent participating in a multi-agent debate.
Provide clear, step-by-step reasoning to solve the problem.
Be precise and honest about your confidence level."""
