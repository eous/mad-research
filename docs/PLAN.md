# Implementation Plan: Hybrid SoM + Pro/Con Framework

## Executive Summary

This document outlines the implementation plan for a hybrid multi-agent debate framework combining Society of Mind (collaborative exploration) with Pro/Con Debate (adversarial challenge) for general LLM reasoning tasks.

---

## Phase 1: Foundation (Week 1-2)

### 1.1 Core Agent Infrastructure

```python
# Base agent interface
class BaseAgent:
    def __init__(self, model: str, role: str, config: AgentConfig)
    def generate(self, prompt: str, context: Context) -> Response
    def critique(self, response: Response) -> Critique
    def refine(self, response: Response, feedback: List[Critique]) -> Response
```

**Agents to implement:**
- `SoMAgent`: Collaborative agent that incorporates others' insights
- `ChallengerAgent`: Adversarial agent that finds specific flaws
- `DefenderAgent`: Justifies responses with evidence
- `ModeratorAgent`: Synthesizes and makes decisions

### 1.2 Communication Infrastructure

```python
# Message types
@dataclass
class Message:
    agent_id: str
    content: str
    message_type: Literal["proposal", "critique", "defense", "synthesis"]
    confidence: float
    evidence: List[str]
    round_num: int
    anonymized: bool = True  # Prevent identity bias
```

**Topology options:**
- `FullyConnected`: All agents see all messages
- `SparseNeighbor`: Each agent sees k neighbors (default k=2)
- `Hierarchical`: Tree structure with manager nodes

---

## Phase 2: Framework Implementation (Week 3-4)

### 2.1 Society of Mind Module

```python
class SoMFramework:
    """
    Collaborative exploration phase.
    Multiple diverse agents independently generate, then refine based on others.
    """

    def __init__(self, agents: List[SoMAgent], topology: Topology):
        self.agents = agents  # Should be heterogeneous (different LLMs)
        self.topology = topology

    def explore(self, problem: str, rounds: int = 1) -> List[Response]:
        # Round 1: Independent generation
        responses = [agent.generate(problem) for agent in self.agents]

        # Refinement: Agents see neighbors' responses (anonymized)
        for round in range(rounds):
            refined = []
            for i, agent in enumerate(self.agents):
                neighbor_responses = self.topology.get_neighbors(i, responses)
                anonymized = self.anonymize(neighbor_responses)
                refined.append(agent.refine(responses[i], anonymized))
            responses = refined

        return responses
```

### 2.2 Pro/Con Challenge Module

```python
class ProConFramework:
    """
    Structured adversarial challenge phase.
    Challenger must provide specific, evidenced critiques.
    Defender must justify with reasoning.
    """

    def __init__(self, challenger: ChallengerAgent, defender: DefenderAgent):
        self.challenger = challenger
        self.defender = defender

    def challenge(self, candidate: Response, problem: str) -> ChallengeResult:
        # Challenger finds specific flaws
        critique = self.challenger.critique(candidate, requirements={
            "must_cite_spans": True,  # Point to specific parts
            "must_propose_alternative": True,  # Not just criticism
            "evidence_required": True
        })

        if not critique.is_substantive():
            return ChallengeResult(accepted=True, response=candidate)

        # Defender responds to critique
        defense = self.defender.defend(candidate, critique)

        # Meta-moderator adjudicates
        return self.adjudicate(candidate, critique, defense)
```

### 2.3 Hybrid Framework

```python
class HybridFramework:
    """
    Combines SoM exploration with Pro/Con challenge.

    Architecture:
    1. Diverse SoM exploration (1 round)
    2. Difficulty-aware gating
    3. Structured Pro/Con challenge (if needed)
    4. Task-appropriate aggregation
    """

    def __init__(self, config: HybridConfig):
        self.som = SoMFramework(
            agents=self._create_diverse_agents(config.models),
            topology=SparseTopology(neighbors=2)
        )
        self.procon = ProConFramework(
            challenger=ChallengerAgent(config.challenger_model),
            defender=DefenderAgent(config.defender_model)
        )
        self.confidence_threshold = config.confidence_threshold
        self.task_type = config.task_type  # "reasoning" or "knowledge"

    def solve(self, problem: str) -> Solution:
        # Phase 1: SoM Exploration
        candidates = self.som.explore(problem, rounds=1)

        # Phase 2: Synthesize and assess confidence
        synthesis = self.moderator.synthesize(candidates)
        confidence = self.assess_confidence(synthesis, candidates)

        # Phase 3: Conditional Pro/Con Challenge
        if confidence < self.confidence_threshold:
            result = self.procon.challenge(synthesis, problem)
            synthesis = result.response

        # Phase 4: Aggregation
        if self.task_type == "reasoning":
            return self.majority_vote(candidates + [synthesis])
        else:
            return self.consensus_synthesis(candidates + [synthesis])
```

---

## Phase 3: Evaluation Infrastructure (Week 5)

### 3.1 Benchmarks

| Benchmark | Type | Size | Metric |
|-----------|------|------|--------|
| GSM8K | Math reasoning | 1,319 | Exact match |
| MATH | Advanced math | 5,000 | Exact match |
| MMLU | Knowledge | 14,042 | Accuracy |
| StrategyQA | Strategic reasoning | 2,290 | Accuracy |

### 3.2 Baselines

1. **Single Agent CoT**: Chain-of-thought prompting
2. **Self-Consistency**: k=5 samples, majority vote
3. **Pure SoM**: Collaborative only, no challenge
4. **Pure Pro/Con**: Adversarial only, no collaboration
5. **Full MAD**: All agents see all others (expensive baseline)

### 3.3 Metrics

```python
@dataclass
class EvaluationMetrics:
    accuracy: float
    cost_tokens: int
    cost_usd: float
    latency_seconds: float
    rounds_used: float  # Average rounds before termination
    challenge_rate: float  # % that triggered Pro/Con
    agreement_rate: float  # Final agent agreement
```

---

## Phase 4: Experiments (Week 6-7)

### 4.1 Ablation Studies

| Experiment | Variable | Values |
|------------|----------|--------|
| Model diversity | Homogeneous vs Heterogeneous | Same model × 3 vs GPT-4 + Claude + Llama |
| Topology | Connectivity | Full (D=1) vs Sparse (D=0.4) vs Ring |
| Rounds | SoM rounds | 1, 2, 3 |
| Gating | Confidence threshold | 0.6, 0.7, 0.8, 0.9 |
| Anonymization | Identity masking | On vs Off |

### 4.2 Main Experiments

1. **Hybrid vs Baselines** on GSM8K, MATH, MMLU
2. **Cost-Accuracy Pareto** frontier analysis
3. **Difficulty stratification**: Easy/Medium/Hard subsets
4. **Failure mode analysis**: When does hybrid fail?

---

## Phase 5: Optimization (Week 8)

### 5.1 Cost Reduction

- **Sparse topology**: Target 40-50% token reduction
- **Difficulty-aware routing**: Skip debate for easy problems
- **Early stopping**: Terminate on high agreement
- **Context compression**: Summarize between rounds

### 5.2 Quality Improvement

- **Catfish agent**: Add structured dissenter
- **Confidence calibration**: Train confidence estimator
- **Judge ensemble**: Multiple moderators for tie-breaking

---

## Success Criteria

| Metric | Target |
|--------|--------|
| GSM8K accuracy | ≥ 90% (match diverse MAD baseline) |
| Cost vs Full MAD | ≤ 60% tokens |
| Latency vs Full MAD | ≤ 70% wall-clock |
| Improvement over self-consistency | ≥ 3% on hard problems |

---

## Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| Hybrid no better than self-consistency | Focus on hard problem subsets; add difficulty routing |
| API costs too high | Use sparse topology; implement local model fallbacks |
| Premature consensus | Add catfish agent; tune anonymization |
| Challenge phase too aggressive | Gate by confidence; require evidence |

---

## Timeline

```
Week 1-2: Foundation (agents, communication, topology)
Week 3-4: Framework implementation (SoM, Pro/Con, Hybrid)
Week 5:   Evaluation infrastructure (benchmarks, metrics)
Week 6-7: Experiments (ablations, main results)
Week 8:   Optimization and paper writing
```
