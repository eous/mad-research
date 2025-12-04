# Research Progress Tracker

## Current Status: Core Implementation Complete, Ready for Experiments

---

## Completed Work

### Literature Review (Complete)

- [x] Read "Debating Agents for Machine Translation" (ACL submission)
- [x] Survey foundational MAD papers (Du et al., Liang et al.)
- [x] Research Society of Mind frameworks (MachineSoM)
- [x] Analyze failure modes (MAST taxonomy, DoT, identity bias)
- [x] Review practical implementations (AutoGen, LangGraph, CrewAI)
- [x] Study hybrid architectures (MACI, ACC-Debate, ReMA)

### Key Findings Documented

- [x] Model diversity matters more than debate depth
- [x] Sparse topology achieves 40-50% cost savings
- [x] 2-3 rounds optimal; more often hurts
- [x] Anonymization prevents sycophancy
- [x] Phased adversarial→collaborative transition most effective

### LLM Integration (Complete - 2024-12-04)

- [x] OpenAI agent (`src/agents/oai_cli/`)
  - Native structured outputs via `response_format`
  - Pydantic models for GenerationOutput, CritiqueOutput, RefinementOutput
- [x] Anthropic agent (`src/agents/ant_cli/`)
  - Tool-based structured outputs via `tool_choice`
  - Tool definitions for forced structured responses
- [x] Agent factory (`src/agents/factory.py`)
  - Auto-detection of provider from model name
  - Cost estimation per model

### Data Infrastructure (Complete - 2024-12-04)

- [x] Schema (`src/common/schema.py`)
  - MADDebateRecord with flattened fields for parquet
  - AgentOutput for per-agent results
  - JSON serialization for nested structures
- [x] Storage (`src/common/storage.py`)
  - Parquet read/write with metadata embedding
  - Checkpointing for crash recovery
  - Summary statistics computation

### Evaluation Infrastructure (Complete - 2024-12-04)

- [x] Benchmark loaders (`src/evaluation/benchmarks.py`)
  - GSM8K: Math reasoning (1,319 problems)
  - MMLU: Knowledge tasks (14,042 problems)
  - Answer extraction and verification per benchmark
- [x] Metrics (`src/evaluation/metrics.py`)
  - EvalResult aggregation
  - Method comparison tables
  - Accuracy by category analysis

### Experiment Infrastructure (Complete - 2024-12-04)

- [x] Baselines (`src/experiments/baselines.py`)
  - SingleCoT: Direct prompting
  - SelfConsistency: k=5 with majority voting
  - HomogeneousSoM: Same model for all agents
  - HeterogeneousSoM: Diverse models
  - HybridMAD: Full SoM + Pro/Con
- [x] Runner (`src/experiments/runner.py`)
  - YAML config loading
  - Checkpointing during runs
  - Comparison table output
- [x] Configs (`experiments/configs/`)
  - hybrid_gsm8k.yaml
  - mmlu_hybrid.yaml

### Tests (Complete - 2024-12-04)

- [x] test_agents.py: Factory, parsing, config tests
- [x] test_storage.py: Parquet roundtrip, checkpointing
- [x] test_benchmarks.py: Answer extraction, verification

---

## Ready to Run

### Run First Experiment

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...

# Run GSM8K experiment (500 samples)
python -m src.experiments.runner --config experiments/configs/hybrid_gsm8k.yaml

# Run MMLU experiment
python -m src.experiments.runner --config experiments/configs/mmlu_hybrid.yaml
```

---

## Next Steps

### Immediate
1. Run first GSM8K experiment with 500 samples
2. Analyze results and validate against literature baselines
3. Tune confidence threshold for gating

### Short-term
1. Full ablation studies (topology, rounds, anonymization)
2. Cost-accuracy Pareto frontier analysis
3. Failure mode investigation

---

## Experiment Log

| Date | Experiment | Config | Result | Notes |
|------|------------|--------|--------|-------|
| TBD | Baseline CoT | GPT-4 | - | Establish baseline |
| TBD | Self-consistency | GPT-4 k=5 | - | Compare to MAD |
| TBD | Homogeneous SoM | 3×GPT-4 | - | Test diversity hypothesis |
| TBD | Heterogeneous SoM | GPT-4+Claude+Llama | - | Expect improvement |
| TBD | Hybrid v1 | Full config | - | Main experiment |

---

## Open Questions

### Architecture
- [ ] Optimal confidence threshold for gating?
- [ ] How to detect "substantive" challenges?
- [ ] Best aggregation for mixed task types?

### Implementation
- [ ] Which local models work well as diverse agents?
- [ ] How to parallelize agent calls efficiently?
- [ ] Memory management for long debates?

### Evaluation
- [ ] How to measure "genuine debate" vs "ensemble effect"?
- [ ] Appropriate difficulty stratification?
- [ ] Human evaluation criteria?

---

## Resources

### APIs
- OpenAI: GPT-4, GPT-4o-mini
- Anthropic: Claude 3.5 Sonnet, Claude 3 Haiku
- Together: Llama 3.1, Mixtral
- Local: Ollama for cost-effective experiments

### Compute
- Local: Development and prototyping
- Cloud: Large-scale benchmark runs

### Budget Tracking
| Item | Spent | Budget | Notes |
|------|-------|--------|-------|
| OpenAI API | $0 | $100 | GSM8K experiments |
| Anthropic API | $0 | $50 | Diversity experiments |
| Together API | $0 | $30 | Llama experiments |

---

## Meeting Notes

### 2024-12-04: Project Kickoff
- Reviewed "Debating Agents for Machine Translation" paper
- Identified interest in hybrid SoM + Pro/Con framework
- Completed comprehensive literature review
- Key insight: Translation paper findings generalize to reasoning tasks
- Decision: Build general-purpose hybrid framework, not translation-specific
