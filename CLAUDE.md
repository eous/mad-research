# MAD Research: Multi-Agent Debate Frameworks for LLM Reasoning

## Project Overview

This repository explores **hybrid multi-agent debate architectures** for improving LLM reasoning capabilities. The focus is on combining the strengths of:

- **Society of Mind (SoM)**: Collaborative exploration through diverse agent perspectives
- **Pro/Con Debate**: Adversarial challenge to break "Degeneration-of-Thought" patterns
- **Specialized/Decoupled**: Dimension-specific evaluation and critique

## Key Research Insights

### What Works
- **Model diversity** > debate depth (heterogeneous models can beat GPT-4)
- **Sparse communication** (D=2/5 topology) achieves 40-50% cost savings with equal accuracy
- **Phased approach**: Adversarial (exploration) → Collaborative (consolidation)
- **Anonymization** prevents sycophancy bias
- **2-3 rounds optimal**; more rounds often degrades performance

### What Doesn't Work
- Homogeneous agents (same model, different prompts) don't provide true diversity
- Fixed adversarial stance throughout (causes unnecessary conflict)
- Majority voting alone for knowledge tasks (consensus works better)
- Extended debate rounds (semantic drift, premature consensus)

## Architecture

```
Phase 1: Diverse SoM Exploration (1 round, heterogeneous models)
    ↓
Phase 2: Difficulty-Aware Gating (skip challenge if high confidence)
    ↓
Phase 3: Structured Adversarial Challenge (Pro/Con with evidence)
    ↓
Phase 4: Task-Appropriate Aggregation (vote for reasoning, consensus for knowledge)
```

## Repository Structure

```
mad-research/
├── CLAUDE.md           # This file - project context
├── docs/
│   ├── PLAN.md         # Implementation plan and architecture
│   ├── PROGRESS.md     # Research progress tracking
│   └── LITERATURE.md   # Paper summaries and citations
├── src/
│   ├── frameworks/     # MAD framework implementations
│   │   ├── som.py      # Society of Mind
│   │   ├── procon.py   # Pro/Con Debate
│   │   └── hybrid.py   # Hybrid SoM + Pro/Con
│   ├── agents/         # Agent implementations
│   │   ├── base.py     # Base agent class
│   │   ├── challenger.py
│   │   ├── defender.py
│   │   └── moderator.py
│   └── evaluation/     # Evaluation metrics and benchmarks
├── experiments/        # Experiment configs and results
│   ├── benchmarks/     # Benchmark datasets
│   └── results/        # Experiment outputs
└── tests/              # Unit and integration tests
```

## Development Commands

```bash
# Run tests
pytest tests/ -v

# Run a benchmark experiment
python -m src.experiments.run --config experiments/configs/hybrid_gsm8k.yaml

# Evaluate results
python -m src.evaluation.analyze --results experiments/results/
```

## Key Papers

| Paper | Key Contribution |
|-------|-----------------|
| MACI (2024) | Dual-dial control for adversarial→collaborative transition |
| Diversity of Thought (2024) | Heterogeneous models beat GPT-4 on GSM8K |
| Sparse Topology (2024) | 40-50% cost reduction with neighbor-connected graphs |
| ACC-Debate (2024) | Learned actor-critic collaboration |
| MachineSoM (ACL 2024) | Social psychology view on LLM collaboration |

## Current Focus

Building a hybrid framework that:
1. Uses diverse models in Phase 1 (SoM exploration)
2. Gates adversarial challenge based on confidence
3. Structures Pro/Con with evidence requirements
4. Aggregates task-appropriately

## Notes for Claude

- Focus on **general reasoning tasks**, not just translation
- Prioritize **cost efficiency** (sparse topologies, difficulty-aware routing)
- Test on GSM8K, MATH, MMLU benchmarks
- Compare against self-consistency baseline (it's often competitive)
