"""OpenAI-specific agent implementation.

Uses OpenAI's native structured outputs for reliable response parsing.
"""

import json
import os
import time
from typing import List

import openai
from openai import AsyncOpenAI
from pydantic import ValidationError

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
    AdjudicationOutput,
    CritiqueOutput,
    GenerationOutput,
    RefinementOutput,
    get_adjudication_schema,
    get_critique_schema,
    get_generation_schema,
    get_refinement_schema,
)


# Exception types that should trigger retry with backoff
RETRYABLE_EXCEPTIONS = (openai.RateLimitError, openai.APIConnectionError)


# Models that don't support temperature parameter
NO_TEMPERATURE_MODELS = ("gpt-5", "o1", "o3")

# Models that use max_completion_tokens instead of max_tokens
NEW_TOKEN_PARAM_MODELS = ("gpt-5", "o1", "o3")


class OpenAIAgent(BaseAgent):
    """OpenAI-specific LLM agent using structured outputs."""

    def _supports_temperature(self) -> bool:
        """Check if the model supports temperature parameter."""
        model = self.config.model.lower()
        return not any(model.startswith(prefix) for prefix in NO_TEMPERATURE_MODELS)

    def _uses_max_completion_tokens(self) -> bool:
        """Check if model uses max_completion_tokens instead of max_tokens."""
        model = self.config.model.lower()
        return any(model.startswith(prefix) for prefix in NEW_TOKEN_PARAM_MODELS)

    def __init__(self, agent_id: str, config: AgentConfig):
        super().__init__(agent_id, config)

        # Validate API key exists
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is not set. "
                "Please set it before creating an OpenAI agent."
            )

        self.client = AsyncOpenAI()

    async def generate(self, context: Context) -> Response:
        """Generate response using OpenAI with structured output."""
        system_prompt = self.config.system_prompt or self._default_generation_system()
        messages = self._build_generation_messages(context)

        start_time = time.perf_counter()
        try:
            async def _call():
                kwargs = {
                    "model": self.config.model,
                    "messages": messages,
                    "response_format": get_generation_schema(),
                }
                # Use correct token parameter based on model
                if self._uses_max_completion_tokens():
                    kwargs["max_completion_tokens"] = self.config.max_tokens
                else:
                    kwargs["max_tokens"] = self.config.max_tokens
                if self._supports_temperature():
                    kwargs["temperature"] = self.config.temperature
                return await self.client.chat.completions.create(**kwargs)

            response = await retry_with_backoff(_call, RETRYABLE_EXCEPTIONS)
        except openai.APIError as e:
            # Return error response with low confidence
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

        # Parse structured output
        content = response.choices[0].message.content
        if not content:
            return Response(
                agent_id=self.agent_id,
                content="Empty response from API",
                answer=None,
                reasoning=None,
                confidence=0.0,
                round_num=context.round_num,
                role=self.config.role.value,
                model=self.config.model,
                system_prompt=system_prompt,
                input_messages=messages,
            )
        try:
            output = GenerationOutput.model_validate_json(content)
        except (json.JSONDecodeError, ValidationError) as e:
            return Response(
                agent_id=self.agent_id,
                content=f"Parse error: {str(e)}",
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
            content=content,
            answer=output.answer,
            reasoning=output.reasoning,
            confidence=output.confidence,
            evidence=output.evidence,
            round_num=context.round_num,
            tokens_used=response.usage.total_tokens if response.usage else 0,
            latency_ms=latency_ms,
            role=self.config.role.value,
            model=self.config.model,
            system_prompt=system_prompt,
            input_messages=messages,
        )

        self.history.append(result)
        return result

    async def critique(self, response: Response, context: Context) -> Critique:
        """Generate critique using OpenAI with structured output."""
        messages = self._build_critique_messages(response, context)

        start_time = time.perf_counter()
        try:
            async def _call():
                kwargs = {
                    "model": self.config.model,
                    "messages": messages,
                    "response_format": get_critique_schema(),
                }
                if self._uses_max_completion_tokens():
                    kwargs["max_completion_tokens"] = self.config.max_tokens
                else:
                    kwargs["max_tokens"] = self.config.max_tokens
                if self._supports_temperature():
                    kwargs["temperature"] = self.config.temperature
                return await self.client.chat.completions.create(**kwargs)

            api_response = await retry_with_backoff(_call, RETRYABLE_EXCEPTIONS)
        except openai.APIError as e:
            return Critique(
                agent_id=self.agent_id,
                target_response_id=response.agent_id,
                critique_type="flaw",
                content=f"API Error: {str(e)}",
                confidence=0.0,
            )

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Parse structured output
        content = api_response.choices[0].message.content
        if not content:
            return Critique(
                agent_id=self.agent_id,
                target_response_id=response.agent_id,
                critique_type="flaw",
                content="Empty response from API",
                confidence=0.0,
            )
        try:
            output = CritiqueOutput.model_validate_json(content)
        except (json.JSONDecodeError, ValidationError) as e:
            return Critique(
                agent_id=self.agent_id,
                target_response_id=response.agent_id,
                critique_type="flaw",
                content=f"Parse error: {str(e)}",
                confidence=0.0,
            )

        return Critique(
            agent_id=self.agent_id,
            target_response_id=response.agent_id,
            critique_type=output.critique_type,
            content=output.issue,
            specific_spans=[output.span] if output.span else [],
            proposed_fix=output.fix,
            severity=output.severity,
            confidence=output.confidence,
        )

    async def refine(
        self, response: Response, critiques: List[Critique], context: Context
    ) -> Response:
        """Refine response based on critiques using OpenAI."""
        if not self.should_change_position(critiques):
            return response

        system_prompt = """You are refining your previous response based on feedback.
Consider each critique carefully and update your answer if the feedback is valid.
Explain what you changed and why."""
        messages = self._build_refinement_messages(response, critiques, context)

        start_time = time.perf_counter()
        try:
            async def _call():
                kwargs = {
                    "model": self.config.model,
                    "messages": messages,
                    "response_format": get_refinement_schema(),
                }
                if self._uses_max_completion_tokens():
                    kwargs["max_completion_tokens"] = self.config.max_tokens
                else:
                    kwargs["max_tokens"] = self.config.max_tokens
                if self._supports_temperature():
                    kwargs["temperature"] = self.config.temperature
                return await self.client.chat.completions.create(**kwargs)

            api_response = await retry_with_backoff(_call, RETRYABLE_EXCEPTIONS)
        except openai.APIError as e:
            # Return original response on error
            return response

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Parse structured output
        content = api_response.choices[0].message.content
        try:
            output = RefinementOutput.model_validate_json(content)
        except (json.JSONDecodeError, ValidationError):
            # Return original response on parse error
            return response

        result = Response(
            agent_id=self.agent_id,
            content=content,
            answer=output.answer,
            reasoning=output.reasoning,
            confidence=output.confidence,
            round_num=context.round_num,
            tokens_used=api_response.usage.total_tokens if api_response.usage else 0,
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
        """Adjudicate between challenger and defender using OpenAI with structured output."""
        messages = self._build_adjudication_messages(candidate, critique, defense, context)

        start_time = time.perf_counter()
        try:
            async def _call():
                kwargs = {
                    "model": self.config.model,
                    "messages": messages,
                    "response_format": get_adjudication_schema(),
                }
                if self._uses_max_completion_tokens():
                    kwargs["max_completion_tokens"] = self.config.max_tokens
                else:
                    kwargs["max_tokens"] = self.config.max_tokens
                if self._supports_temperature():
                    kwargs["temperature"] = self.config.temperature
                return await self.client.chat.completions.create(**kwargs)

            api_response = await retry_with_backoff(_call, RETRYABLE_EXCEPTIONS)
        except openai.APIError as e:
            # Return default adjudication on error
            return Adjudication(
                agent_id=self.agent_id,
                decision="accept",
                challenger_score=0.0,
                defender_score=0.0,
                reasoning=f"API Error: {str(e)}",
                confidence=0.0,
            )

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Parse structured output
        content = api_response.choices[0].message.content
        if not content:
            return Adjudication(
                agent_id=self.agent_id,
                decision="accept",
                challenger_score=0.0,
                defender_score=0.0,
                reasoning="Empty response from API",
                confidence=0.0,
            )
        try:
            output = AdjudicationOutput.model_validate_json(content)
        except (json.JSONDecodeError, ValidationError) as e:
            return Adjudication(
                agent_id=self.agent_id,
                decision="accept",
                challenger_score=0.0,
                defender_score=0.0,
                reasoning=f"Parse error: {str(e)}",
                confidence=0.0,
            )

        return Adjudication(
            agent_id=self.agent_id,
            decision=output.decision,
            challenger_score=output.challenger_score,
            defender_score=output.defender_score,
            reasoning=output.reasoning,
            key_factors=output.key_factors,
            critique_validity=output.critique_validity,
            defense_adequacy=output.defense_adequacy,
            confidence=output.confidence,
            tokens_used=api_response.usage.total_tokens if api_response.usage else 0,
            latency_ms=latency_ms,
        )

    def _build_generation_messages(self, context: Context) -> List[dict]:
        """Build messages for generation request."""
        system_prompt = self.config.system_prompt or self._default_generation_system()

        user_content = f"Problem: {context.problem}"

        if context.previous_responses and not context.anonymized:
            user_content += "\n\nPrevious responses from other agents:"
            for r in context.previous_responses:
                user_content += f"\n- Answer: {r.answer}, Confidence: {r.confidence}"

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _build_critique_messages(
        self, response: Response, context: Context
    ) -> List[dict]:
        """Build messages for critique request."""
        system_prompt = """You are a critical reviewer. Analyze the given response and identify specific issues.
You MUST cite specific spans from the response and propose fixes for any flaws found.
Be rigorous but fair in your assessment."""

        user_content = f"""Problem: {context.problem}

Response to critique:
Answer: {response.answer}
Reasoning: {response.reasoning}

Analyze this response and identify any issues."""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _build_refinement_messages(
        self, response: Response, critiques: List[Critique], context: Context
    ) -> List[dict]:
        """Build messages for refinement request."""
        system_prompt = """You are refining your previous response based on feedback.
Consider each critique carefully and update your answer if the feedback is valid.
Explain what you changed and why."""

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

Refine your response based on valid critiques."""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _build_adjudication_messages(
        self, candidate: Response, critique: Critique, defense: str, context: Context
    ) -> List[dict]:
        """Build messages for adjudication request."""
        system_prompt = """You are an impartial moderator adjudicating a debate between a challenger and defender.

Your task is to evaluate:
1. Whether the challenger's critique identifies a genuine flaw in the original response
2. Whether the defender's response adequately addresses the critique
3. What the final decision should be

Be rigorous and fair. Base your decision on the substance of the arguments, not on rhetorical skill.
Consider the original problem carefully when evaluating both positions."""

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
Evaluate both arguments and provide your adjudication. Consider:
- Does the critique identify a real problem with the original answer?
- Does the defense adequately address the critique?
- What is the correct final decision?"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _default_generation_system(self) -> str:
        """Default system prompt for generation."""
        return """You are a reasoning agent participating in a multi-agent debate.
Provide clear, step-by-step reasoning to solve the problem.
Be precise and honest about your confidence level."""
