"""Schema for MAD debate records.

Inspired by bestofn's proven parquet pattern with flattened fields
and JSON serialization for complex nested structures.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AgentOutput:
    """Single agent's output in a debate round."""

    agent_id: str
    model: str
    answer: Optional[str]
    reasoning: Optional[str]
    confidence: float
    tokens_used: int
    latency_ms: int
    round_num: int = 0  # Which round this output came from
    role: str = ""  # proposer, challenger, defender, moderator, catfish
    system_prompt: str = ""  # System prompt used for this generation

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "model": self.model,
            "answer": self.answer,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "tokens_used": self.tokens_used,
            "latency_ms": self.latency_ms,
            "round_num": self.round_num,
            "role": self.role,
            "system_prompt": self.system_prompt,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentOutput":
        return cls(
            agent_id=data["agent_id"],
            model=data["model"],
            answer=data.get("answer"),
            reasoning=data.get("reasoning"),
            confidence=data.get("confidence", 0.5),
            tokens_used=data.get("tokens_used", 0),
            latency_ms=data.get("latency_ms", 0),
            round_num=data.get("round_num", 0),
            role=data.get("role", ""),
            system_prompt=data.get("system_prompt", ""),
        )


@dataclass
class ConversationTurn:
    """A single turn in the debate conversation.

    Captures the full context: who spoke, what they saw, what they said.
    """

    turn_id: int  # Sequential turn number
    round_num: int  # Debate round (0 = initial, 1+ = refinement)
    agent_id: str
    role: str  # proposer, challenger, defender, moderator
    model: str

    # Input context
    input_messages: List[Dict[str, str]]  # Full messages sent to model

    # Output
    output_raw: str  # Raw model output (JSON string or text)
    answer: Optional[str] = None
    reasoning: Optional[str] = None
    confidence: float = 0.5

    # Metrics
    tokens_used: int = 0
    latency_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "round_num": self.round_num,
            "agent_id": self.agent_id,
            "role": self.role,
            "model": self.model,
            "input_messages": self.input_messages,
            "output_raw": self.output_raw,
            "answer": self.answer,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "tokens_used": self.tokens_used,
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationTurn":
        return cls(
            turn_id=data["turn_id"],
            round_num=data["round_num"],
            agent_id=data["agent_id"],
            role=data["role"],
            model=data["model"],
            input_messages=data.get("input_messages", []),
            output_raw=data.get("output_raw", ""),
            answer=data.get("answer"),
            reasoning=data.get("reasoning"),
            confidence=data.get("confidence", 0.5),
            tokens_used=data.get("tokens_used", 0),
            latency_ms=data.get("latency_ms", 0),
        )


@dataclass
class MADDebateRecord:
    """Flattened record for parquet storage.

    Design decisions:
    - Complex nested objects (agent_outputs) serialized as JSON strings
    - Flat field naming for direct column access in pandas
    - Boolean fields for quick filtering
    - Per-phase cost tracking for efficiency analysis
    """

    # Identifiers
    query_id: str
    split: str  # gsm8k, mmlu
    category: str = ""

    # Input
    problem: str = ""
    ground_truth: str = ""

    # Per-agent outputs (JSON-serialized list of AgentOutput)
    agent_outputs: str = "[]"

    # Full conversation transcript (JSON-serialized list of ConversationTurn)
    # This captures the complete multi-turn, multi-model conversation history
    debate_transcript: str = "[]"

    # Experiment configuration (JSON-serialized dict)
    # Captures all settings for reproducibility: models, temperatures, topologies, etc.
    experiment_config: str = "{}"

    # Debate metadata
    method: str = ""  # single_cot, self_consistency, som, hybrid
    debate_topology: str = ""  # sparse_ring, fully_connected
    som_rounds: int = 0
    challenge_triggered: bool = False

    # Phase-specific results
    som_synthesis_answer: str = ""
    som_synthesis_confidence: float = 0.0
    challenger_critique: str = ""
    defender_response: str = ""
    moderator_decision: str = ""

    # Adjudication details (JSON-serialized dict from Adjudication dataclass)
    # Includes: challenger_score, defender_score, key_factors, critique_validity,
    # defense_adequacy, reasoning, confidence
    adjudication_details: str = "{}"

    # Final result
    final_answer: str = ""
    aggregation_method: str = ""  # voting, consensus
    is_correct: bool = False

    # Verification details (from math verifier)
    verification_method: str = ""  # symbolic, numeric, regex
    verification_confidence: float = 1.0  # 0.0-1.0
    verification_explanation: str = ""  # Human-readable explanation

    # Cost tracking (per-phase tokens)
    phase1_tokens: int = 0  # SoM exploration
    phase2_tokens: int = 0  # gating (minimal)
    phase3_tokens: int = 0  # challenge
    phase4_tokens: int = 0  # aggregation
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    latency_ms: int = 0

    # Error tracking
    error_message: str = ""

    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Flatten to parquet-compatible dict."""
        return {
            # Identifiers
            "query_id": self.query_id,
            "split": self.split,
            "category": self.category,
            # Input
            "problem": self.problem,
            "ground_truth": self.ground_truth,
            # Nested as JSON
            "agent_outputs": self.agent_outputs,
            "debate_transcript": self.debate_transcript,
            "experiment_config": self.experiment_config,
            # Debate metadata
            "method": self.method,
            "debate_topology": self.debate_topology,
            "som_rounds": self.som_rounds,
            "challenge_triggered": self.challenge_triggered,
            # Phase results
            "som_synthesis_answer": self.som_synthesis_answer,
            "som_synthesis_confidence": self.som_synthesis_confidence,
            "challenger_critique": self.challenger_critique,
            "defender_response": self.defender_response,
            "moderator_decision": self.moderator_decision,
            "adjudication_details": self.adjudication_details,
            # Final result
            "final_answer": self.final_answer,
            "aggregation_method": self.aggregation_method,
            "is_correct": self.is_correct,
            # Verification details
            "verification_method": self.verification_method,
            "verification_confidence": self.verification_confidence,
            "verification_explanation": self.verification_explanation,
            # Cost tracking
            "phase1_tokens": self.phase1_tokens,
            "phase2_tokens": self.phase2_tokens,
            "phase3_tokens": self.phase3_tokens,
            "phase4_tokens": self.phase4_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "latency_ms": self.latency_ms,
            # Error tracking
            "error_message": self.error_message,
            # Metadata
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MADDebateRecord":
        """Reconstruct from flattened dict."""
        return cls(
            query_id=data["query_id"],
            split=data["split"],
            category=data.get("category", ""),
            problem=data.get("problem", ""),
            ground_truth=data.get("ground_truth", ""),
            agent_outputs=data.get("agent_outputs", "[]"),
            debate_transcript=data.get("debate_transcript", "[]"),
            experiment_config=data.get("experiment_config", "{}"),
            method=data.get("method", ""),
            debate_topology=data.get("debate_topology", ""),
            som_rounds=data.get("som_rounds", 0),
            challenge_triggered=data.get("challenge_triggered", False),
            som_synthesis_answer=data.get("som_synthesis_answer", ""),
            som_synthesis_confidence=data.get("som_synthesis_confidence", 0.0),
            challenger_critique=data.get("challenger_critique", ""),
            defender_response=data.get("defender_response", ""),
            moderator_decision=data.get("moderator_decision", ""),
            adjudication_details=data.get("adjudication_details", "{}"),
            final_answer=data.get("final_answer", ""),
            aggregation_method=data.get("aggregation_method", ""),
            is_correct=data.get("is_correct", False),
            verification_method=data.get("verification_method", ""),
            verification_confidence=data.get("verification_confidence", 1.0),
            verification_explanation=data.get("verification_explanation", ""),
            phase1_tokens=data.get("phase1_tokens", 0),
            phase2_tokens=data.get("phase2_tokens", 0),
            phase3_tokens=data.get("phase3_tokens", 0),
            phase4_tokens=data.get("phase4_tokens", 0),
            total_tokens=data.get("total_tokens", 0),
            total_cost_usd=data.get("total_cost_usd", 0.0),
            latency_ms=data.get("latency_ms", 0),
            error_message=data.get("error_message", ""),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
        )

    def set_agent_outputs(self, outputs: List[AgentOutput]) -> None:
        """Set agent outputs from list of AgentOutput objects."""
        self.agent_outputs = json.dumps([o.to_dict() for o in outputs])

    def get_agent_outputs(self) -> List[AgentOutput]:
        """Get agent outputs as list of AgentOutput objects.

        Returns:
            List of AgentOutput objects, or empty list if parsing fails.
        """
        try:
            data = json.loads(self.agent_outputs)
            return [AgentOutput.from_dict(o) for o in data]
        except json.JSONDecodeError:
            logger.warning(
                f"Failed to parse agent_outputs JSON for query_id={self.query_id}: "
                f"{self.agent_outputs[:100]}..."
            )
            return []

    def set_debate_transcript(self, turns: List[ConversationTurn]) -> None:
        """Set debate transcript from list of ConversationTurn objects."""
        self.debate_transcript = json.dumps([t.to_dict() for t in turns])

    def get_debate_transcript(self) -> List[ConversationTurn]:
        """Get debate transcript as list of ConversationTurn objects.

        Returns:
            List of ConversationTurn objects, or empty list if parsing fails.
        """
        try:
            data = json.loads(self.debate_transcript)
            return [ConversationTurn.from_dict(t) for t in data]
        except json.JSONDecodeError:
            logger.warning(
                f"Failed to parse debate_transcript JSON for query_id={self.query_id}: "
                f"{self.debate_transcript[:100]}..."
            )
            return []

    def set_experiment_config(self, config: Dict[str, Any]) -> None:
        """Set experiment configuration from dict."""
        self.experiment_config = json.dumps(config)

    def get_experiment_config(self) -> Dict[str, Any]:
        """Get experiment configuration as dict.

        Returns:
            Configuration dict, or empty dict if parsing fails.
        """
        try:
            return json.loads(self.experiment_config)
        except json.JSONDecodeError:
            logger.warning(
                f"Failed to parse experiment_config JSON for query_id={self.query_id}: "
                f"{self.experiment_config[:100]}..."
            )
            return {}

    def set_adjudication_details(self, adjudication: Dict[str, Any]) -> None:
        """Set adjudication details from dict.

        Expected keys: decision, challenger_score, defender_score, reasoning,
        key_factors, critique_validity, defense_adequacy, confidence
        """
        self.adjudication_details = json.dumps(adjudication)

    def get_adjudication_details(self) -> Dict[str, Any]:
        """Get adjudication details as dict.

        Returns:
            Adjudication dict, or empty dict if parsing fails.
        """
        try:
            return json.loads(self.adjudication_details)
        except json.JSONDecodeError:
            logger.warning(
                f"Failed to parse adjudication_details JSON for query_id={self.query_id}: "
                f"{self.adjudication_details[:100]}..."
            )
            return {}
