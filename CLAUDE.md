# MAD Research: Multi-Agent Debate Frameworks for LLM Reasoning

## Project Overview

This repository explores **hybrid multi-agent debate architectures** for improving LLM reasoning capabilities. The focus is on combining the strengths of:

- **Society of Mind (SoM)**: Collaborative exploration through diverse agent perspectives
- **Pro/Con Debate**: Adversarial challenge to break "Degeneration-of-Thought" patterns
- **Specialized/Decoupled**: Dimension-specific evaluation and critique

## Tech Stack

- **Language**: Python 3.10+
- **LLM Providers**: OpenAI, Anthropic (via `openai`, `anthropic` SDKs)
- **Data**: PyArrow/Parquet for results storage, pandas for analysis
- **Testing**: pytest with pytest-asyncio
- **Async**: Native asyncio throughout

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
├── src/
│   ├── agents/              # Agent implementations
│   │   ├── base.py          # BaseAgent, Response, Context, Critique, Adjudication
│   │   ├── factory.py       # create_agent(), get_provider(), estimate_cost()
│   │   ├── retry.py         # retry_with_backoff() decorator
│   │   ├── oai_cli/         # OpenAI agent implementation
│   │   └── ant_cli/         # Anthropic agent implementation
│   ├── frameworks/          # MAD framework implementations
│   │   ├── som.py           # SoMFramework - collaborative exploration
│   │   ├── procon.py        # ProConFramework - adversarial challenge
│   │   └── hybrid.py        # HybridFramework - combined SoM + Pro/Con
│   ├── evaluation/          # Evaluation and benchmarks
│   │   ├── benchmarks.py    # GSM8K, MMLU loaders with verify()
│   │   ├── metrics.py       # compute_metrics(), EvalResult
│   │   └── report.py        # Report generation and visualization
│   ├── verifiers/           # Answer verification
│   │   ├── base.py          # Verifier ABC, timeout utilities
│   │   ├── extraction.py    # extract_number(), extract_boxed_content()
│   │   └── math_verifier.py # MathVerifier with symbolic/numeric checks
│   ├── common/              # Shared utilities
│   │   ├── schema.py        # MADDebateRecord, AgentOutput, ConversationTurn
│   │   └── storage.py       # Parquet I/O, checkpointing
│   └── experiments/         # Experiment infrastructure
│       ├── runner.py        # run_experiment(), ExperimentConfig
│       └── baselines.py     # SingleCoT, SelfConsistency, HomogeneousSoM, etc.
├── tests/                   # pytest tests (119 tests)
├── experiments/
│   ├── configs/             # YAML experiment configurations
│   ├── results/             # Parquet output files
│   └── reports/             # Generated HTML/Markdown reports
└── docs/
    ├── PLAN.md              # Implementation plan
    ├── PROGRESS.md          # Research progress tracking
    └── LITERATURE.md        # Paper summaries and citations
```

## Development Commands

```bash
# Install dependencies
uv pip install -e ".[dev]"

# Run all tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_integration.py -v

# Run with coverage
uv run pytest tests/ --cov=src --cov-report=html

# Run a benchmark experiment
uv run python -m src.experiments.runner --config experiments/configs/gsm8k_small.yaml

# Generate report from results
uv run python -m src.evaluation.report experiments/results/latest.parquet
```

## Key Classes and Functions

### Agents (`src/agents/`)
```python
# Creating agents
from src.agents import create_agent, AgentConfig, AgentRole, Context

config = AgentConfig(model="gpt-4", role=AgentRole.PROPOSER)
agent = create_agent("my_agent", config)

# Generate response
response = await agent.generate(Context(problem="...", round_num=0))
# Returns: Response(answer, reasoning, confidence, tokens_used, latency_ms, ...)

# Critique another response
critique = await agent.critique(response, context)
# Returns: Critique(critique_type, content, specific_spans, severity, ...)

# Adjudicate (moderators only)
adjudication = await agent.adjudicate(candidate, critique, defense, context)
# Returns: Adjudication(decision, challenger_score, defender_score, ...)
```

### Frameworks (`src/frameworks/`)
```python
# Society of Mind
from src.frameworks.som import SoMFramework, SoMConfig, TopologyType

som = SoMFramework(agents, SoMConfig(max_rounds=1, anonymize=True))
responses = await som.explore("problem text")
synthesis = som.synthesize(responses)

# Pro/Con Debate
from src.frameworks.procon import ProConFramework, ProConConfig

procon = ProConFramework(challenger, defender, moderator, config)
result = await procon.challenge(candidate_response, context)
# Returns: ChallengeResult(outcome, response, critique, defense, adjudication)

# Hybrid (recommended)
from src.frameworks.hybrid import HybridFramework, HybridConfig

framework = HybridFramework(HybridConfig(
    som_models=["gpt-4", "claude-3-sonnet"],
    challenger_model="gpt-4",
    defender_model="claude-3-sonnet",
    moderator_model="gpt-4",
))
result = await framework.solve("problem text")
```

### Evaluation (`src/evaluation/`)
```python
from src.evaluation import get_loader, compute_metrics

# Load benchmark
loader = get_loader("gsm8k")  # or "mmlu"
problems = loader.load(split="test", sample_size=100)

# Verify answer
is_correct = loader.verify(predicted="42", ground_truth="42")

# Compute metrics from records
eval_result = compute_metrics(records)
# Returns: EvalResult(accuracy, total_tokens, total_cost_usd, ...)
```

## Conventions

### Async Patterns
- All agent operations (`generate`, `critique`, `refine`, `adjudicate`) are async
- Use `asyncio.gather()` for parallel agent calls
- Frameworks use semaphores for rate limiting (`max_concurrency` in config)

### Data Storage
- Results stored as Parquet files with `MADDebateRecord` schema
- Nested data (agent_outputs, transcript) JSON-serialized in string fields
- Checkpointing via `write_checkpoint()` / `load_checkpoint()`

### Error Handling
- JSON parsing methods return empty containers on failure (graceful degradation)
- `logger.exception()` used for full tracebacks in error handlers
- `run_with_timeout()` for thread-safe timeout enforcement

### Testing
- Test files: `tests/test_*.py`
- Async tests use `@pytest.mark.asyncio` (auto mode enabled)
- Mock agents created via `create_mock_agent()` helper

## Key Papers

| Paper | Key Contribution |
|-------|-----------------|
| MACI (2024) | Dual-dial control for adversarial→collaborative transition |
| Diversity of Thought (2024) | Heterogeneous models beat GPT-4 on GSM8K |
| Sparse Topology (2024) | 40-50% cost reduction with neighbor-connected graphs |
| ACC-Debate (2024) | Learned actor-critic collaboration |
| MachineSoM (ACL 2024) | Social psychology view on LLM collaboration |

## Notes for Claude

- Focus on **general reasoning tasks**, not just translation
- Prioritize **cost efficiency** (sparse topologies, difficulty-aware routing)
- Test on GSM8K, MATH, MMLU benchmarks
- Compare against self-consistency baseline (it's often competitive)
- All code uses **async/await** - don't forget `await` on agent operations
- Use `uv run` for running commands (virtual env managed by uv)
- Loader caching is enabled via `@lru_cache` - loaders are assumed stateless
