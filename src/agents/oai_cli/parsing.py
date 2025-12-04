"""Pydantic models for OpenAI structured outputs.

OpenAI supports native structured outputs via response_format parameter.
These models define the JSON schema that the model must follow.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Literal


class GenerationOutput(BaseModel):
    """Structured output for initial response generation."""

    answer: str = Field(description="The final answer to the problem")
    reasoning: str = Field(description="Step-by-step reasoning leading to the answer")
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence score from 0.0 to 1.0"
    )
    evidence: List[str] = Field(
        default_factory=list,
        description="Supporting evidence or key facts used in reasoning",
    )


class CritiqueOutput(BaseModel):
    """Structured output for critique generation."""

    critique_type: Literal["flaw", "improvement", "agreement", "alternative"] = Field(
        description="Type of critique being made"
    )
    issue: str = Field(description="Description of the issue or observation")
    span: str = Field(description="Specific quoted text from the response being critiqued")
    fix: Optional[str] = Field(
        default=None, description="Proposed correction or improvement"
    )
    severity: Literal["minor", "major", "critical"] = Field(
        default="minor", description="Severity of the issue"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence in this critique"
    )


class RefinementOutput(BaseModel):
    """Structured output for response refinement."""

    answer: str = Field(description="The refined answer")
    reasoning: str = Field(description="Updated step-by-step reasoning")
    changes: str = Field(description="Summary of what was changed and why")
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence in the refined answer"
    )


class AdjudicationOutput(BaseModel):
    """Structured output for moderator adjudication between challenger and defender."""

    decision: Literal["accept", "revise", "replace"] = Field(
        description="Decision: accept (original wins), revise (incorporate critique), replace (challenger wins)"
    )
    challenger_score: float = Field(
        ge=0.0, le=1.0, description="Score for challenger's argument strength (0-1)"
    )
    defender_score: float = Field(
        ge=0.0, le=1.0, description="Score for defender's argument strength (0-1)"
    )
    reasoning: str = Field(
        description="Detailed reasoning for the decision, comparing both arguments"
    )
    key_factors: List[str] = Field(
        description="Key factors that influenced the decision"
    )
    critique_validity: Literal["valid", "partially_valid", "invalid"] = Field(
        description="Assessment of whether the critique identifies a real issue"
    )
    defense_adequacy: Literal["adequate", "partially_adequate", "inadequate"] = Field(
        description="Assessment of whether the defense addresses the critique"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence in this adjudication"
    )


# JSON schema format for OpenAI API
def _make_strict_schema(schema: dict) -> dict:
    """Make schema compatible with OpenAI strict mode.

    OpenAI's strict JSON mode requires:
    1. additionalProperties: false on all object types
    2. ALL properties must be in the required array

    Pydantic 2.x doesn't include these by default.
    """
    schema = schema.copy()
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        # Ensure all properties are required for strict mode
        if "properties" in schema:
            schema["required"] = list(schema["properties"].keys())
    # Handle nested $defs
    if "$defs" in schema:
        schema["$defs"] = {
            k: _make_strict_schema(v)
            for k, v in schema["$defs"].items()
        }
    # Handle nested properties that are objects
    if "properties" in schema:
        schema["properties"] = {
            k: _make_strict_schema(v) if isinstance(v, dict) else v
            for k, v in schema["properties"].items()
        }
    return schema


def get_generation_schema() -> dict:
    """Get JSON schema for generation output."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "generation_output",
            "strict": True,
            "schema": _make_strict_schema(
                GenerationOutput.model_json_schema()
            ),
        },
    }


def get_critique_schema() -> dict:
    """Get JSON schema for critique output."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "critique_output",
            "strict": True,
            "schema": _make_strict_schema(
                CritiqueOutput.model_json_schema()
            ),
        },
    }


def get_refinement_schema() -> dict:
    """Get JSON schema for refinement output."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "refinement_output",
            "strict": True,
            "schema": _make_strict_schema(
                RefinementOutput.model_json_schema()
            ),
        },
    }


def get_adjudication_schema() -> dict:
    """Get JSON schema for adjudication output."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "adjudication_output",
            "strict": True,
            "schema": _make_strict_schema(
                AdjudicationOutput.model_json_schema()
            ),
        },
    }
