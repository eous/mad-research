"""Tool definitions for Anthropic structured responses.

Anthropic doesn't have native structured outputs like OpenAI.
Instead, we use tool_choice to force the model to respond via a tool call,
which gives us structured JSON output.
"""

from typing import Literal

# Tool for generation output
GENERATION_TOOL = {
    "name": "submit_answer",
    "description": "Submit your answer with reasoning and confidence",
    "input_schema": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The final answer to the problem",
            },
            "reasoning": {
                "type": "string",
                "description": "Step-by-step reasoning leading to the answer",
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Confidence score from 0.0 to 1.0",
            },
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Supporting evidence or key facts used in reasoning",
            },
        },
        "required": ["answer", "reasoning", "confidence"],
    },
}

# Tool for critique output
CRITIQUE_TOOL = {
    "name": "submit_critique",
    "description": "Submit your critique of the response",
    "input_schema": {
        "type": "object",
        "properties": {
            "critique_type": {
                "type": "string",
                "enum": ["flaw", "improvement", "agreement", "alternative"],
                "description": "Type of critique being made",
            },
            "issue": {
                "type": "string",
                "description": "Description of the issue or observation",
            },
            "span": {
                "type": "string",
                "description": "Specific quoted text from the response being critiqued",
            },
            "fix": {
                "type": "string",
                "description": "Proposed correction or improvement",
            },
            "severity": {
                "type": "string",
                "enum": ["minor", "major", "critical"],
                "description": "Severity of the issue",
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Confidence in this critique",
            },
        },
        "required": ["critique_type", "issue", "span", "severity", "confidence"],
    },
}

# Tool for refinement output
REFINEMENT_TOOL = {
    "name": "submit_refinement",
    "description": "Submit your refined answer after considering critiques",
    "input_schema": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The refined answer",
            },
            "reasoning": {
                "type": "string",
                "description": "Updated step-by-step reasoning",
            },
            "changes": {
                "type": "string",
                "description": "Summary of what was changed and why",
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Confidence in the refined answer",
            },
        },
        "required": ["answer", "reasoning", "changes", "confidence"],
    },
}

# Tool for adjudication output
ADJUDICATION_TOOL = {
    "name": "submit_adjudication",
    "description": "Submit your adjudication decision between challenger and defender",
    "input_schema": {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "enum": ["accept", "revise", "replace"],
                "description": "Decision: accept (original wins), revise (incorporate critique), replace (challenger wins)",
            },
            "challenger_score": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Score for challenger's argument strength (0-1)",
            },
            "defender_score": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Score for defender's argument strength (0-1)",
            },
            "reasoning": {
                "type": "string",
                "description": "Detailed reasoning for the decision, comparing both arguments",
            },
            "key_factors": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Key factors that influenced the decision",
            },
            "critique_validity": {
                "type": "string",
                "enum": ["valid", "partially_valid", "invalid"],
                "description": "Assessment of whether the critique identifies a real issue",
            },
            "defense_adequacy": {
                "type": "string",
                "enum": ["adequate", "partially_adequate", "inadequate"],
                "description": "Assessment of whether the defense addresses the critique",
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Confidence in this adjudication",
            },
        },
        "required": [
            "decision",
            "challenger_score",
            "defender_score",
            "reasoning",
            "key_factors",
            "critique_validity",
            "defense_adequacy",
            "confidence",
        ],
    },
}


def get_generation_tool() -> dict:
    """Get tool definition for generation."""
    return GENERATION_TOOL


def get_critique_tool() -> dict:
    """Get tool definition for critique."""
    return CRITIQUE_TOOL


def get_refinement_tool() -> dict:
    """Get tool definition for refinement."""
    return REFINEMENT_TOOL


def get_adjudication_tool() -> dict:
    """Get tool definition for adjudication."""
    return ADJUDICATION_TOOL


def get_tool_choice(tool_name: str) -> dict:
    """Get tool_choice parameter to force specific tool use."""
    return {"type": "tool", "name": tool_name}
