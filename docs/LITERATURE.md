# Literature Review: Multi-Agent Debate for LLM Reasoning

## Essential Reading

### Foundational Papers

#### 1. Improving Factuality and Reasoning through Multiagent Debate (Du et al., 2023)
**[ICML 2024]** | [Paper](https://arxiv.org/abs/2305.14325) | [Code](https://github.com/composable-models/llm_multiagent_debate)

**Core Idea**: Multiple LLM instances propose, critique, and debate responses over multiple rounds to reach consensus.

**Key Findings**:
- Significant improvements on mathematical and strategic reasoning
- Reduces hallucinations and improves factual validity
- Performance improves with more agents AND more rounds
- Cross-model synergy: ChatGPT + Bard solved problems neither could alone

**Optimal Config**: 3 agents, 2 rounds (cost-effective baseline)

**Limitation**: Didn't investigate when debate hurts performance.

---

#### 2. Encouraging Divergent Thinking through Multi-Agent Debate (Liang et al., 2024)
**[EMNLP 2024]** | [Paper](https://aclanthology.org/2024.emnlp-main.992/) | [Code](https://github.com/Skytliang/Multi-Agents-Debate)

**Core Idea**: MAD framework with "tit for tat" argumentation and judge management to overcome Degeneration-of-Thought (DoT).

**Key Findings**:
- DoT Problem: Once confident, LLMs can't generate corrective reasoning even if wrong
- MAD breaks DoT through external perspectives
- Adaptive termination is critical (fixed rounds suboptimal)
- Moderate adversarial engagement best; too aggressive or passive hurts

**Critical Insight**: Use same model for judge as agents (different models → unfair judging).

---

#### 3. Multi-LLM Debate: Framework, Principals, and Interventions (NeurIPS 2024)
[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/32e07a110c6c6acf1afbf2bf82b614ad-Abstract-Conference.html)

**Core Idea**: Mathematical framework analyzing debate as stochastic process.

**Key Finding**:
> "Similar model capabilities result in static debate dynamics where procedure simply converges to majority opinion."

**Implication**: Model diversity is essential, not optional.

---

### Society of Mind

#### 4. MachineSoM: Exploring Collaboration Mechanisms for LLM Agents (Zhang et al., 2024)
**[ACL 2024]** | [Paper](https://aclanthology.org/2024.acl-long.782/) | [Code](https://github.com/zjunlp/MachineSoM)

**Core Idea**: Apply Minsky's Society of Mind framework with social psychology principles.

**Key Findings**:
- Agent traits (easy-going vs overconfident) have **minimal** influence
- Collaborative strategy has **significant** impact
- Debate > Reflection for performance
- More agents/rounds doesn't always help (diminishing returns)
- Human-like behaviors emerge: conformity, majority rule

**Tested on**: MMLU, MATH, Chess Move Validity across GPT, Llama, Qwen, Mixtral.

---

### Critical Analysis

#### 5. Should we be going MAD? (Smit et al., 2024)
**[ICML 2024]** | [Paper](https://arxiv.org/abs/2311.17371)

**Core Finding**:
> "Multi-agent debating systems do not reliably outperform other prompting strategies like self-consistency."

**Evidence**:
- MedQA: Medprompt (0.65) > SoM (0.64) > Self-Consistency (0.60) > Multi-Persona (0.58)
- Majority voting accounts for most gains
- MAD more sensitive to hyperparameters

**When MAD Helps**: Heterogeneous models, careful tuning, specific domains (alignment).

---

#### 6. Diversity of Thought Elicits Stronger Reasoning (Hegazy, 2024)
[Paper](https://arxiv.org/abs/2410.12853)

**Breakthrough Finding**:
| Configuration | GSM8K Accuracy |
|--------------|----------------|
| 3× Gemini-Pro (homogeneous) | 82% |
| Gemini-Pro + Mixtral + PaLM 2-M (diverse) | **91%** |
| GPT-4 (single agent) | 90% |

**Lesson**: Medium-capacity diverse models can beat GPT-4. Diversity > size.

---

#### 7. Can LLM Agents Really Debate? (2025)
[Paper](https://arxiv.org/abs/2511.07784)

**Key Question**: Is debate genuine deliberation or just ensembling?

**Finding**: Much of MAD's effectiveness is achievable through simpler majority voting.

---

### Failure Modes

#### 8. Why Do Multi-Agent LLM Systems Fail? (Cemri et al., 2025)
[Paper](https://arxiv.org/abs/2503.13657)

**MAST Taxonomy**: 14 failure modes across 3 categories:
1. **System Design (32%)**: Role violations, context loss
2. **Inter-Agent Misalignment (28%)**: Coordination failures
3. **Task Verification (24%)**: Hallucination, insufficient grounding

**MAD-Specific Failures**:
- Degeneration-of-Thought
- Premature consensus
- Tyranny of majority
- Persuasive falsehoods

---

#### 9. Identity Bias in Multi-Agent Debate (2025)
[Paper](https://arxiv.org/abs/2510.07517)

**Finding**: Agents exhibit identity-driven biases—sycophancy (defer to peers) or self-bias (ignore others).

**Solution**: Response anonymization forces content-based reasoning.

**Measurement**: Identity Bias Coefficient (IBC) quantifies bias.

---

### Hybrid Architectures

#### 10. MACI: Multi-Agent Collaborative Intelligence (2024)
[Paper](https://arxiv.org/abs/2510.04488)

**Innovation**: Dual-dial control combining adversarial and collaborative:
- **Information Dial**: Gates evidence by quality
- **Behavior Dial**: Schedules adversarial→collaborative transition
- **Moderator**: Halts when gains plateau

**Best for**: Tasks needing exploration then consensus.

---

#### 11. ACC-Debate: Actor-Critic Multi-Agent (2024)
[Paper](https://arxiv.org/abs/2411.00053)

**Innovation**: Treats collaboration as learned behavior:
- **Actor**: Proposes solutions
- **Critic**: Trained to provide substantive disagreement

**Advantage**: Trained critics challenge effectively (unlike sycophantic untrained critics).

**Limitation**: Requires training; 2-agent only.

---

#### 12. ReMA: Reinforced Meta-thinking Agents (2025)
[Paper](https://arxiv.org/abs/2503.09501)

**Innovation**: Hierarchical meta-cognitive system:
- High-level agent: Strategic planning
- Low-level agent: Tactical execution

**Results**: 20% improvement on AMC23 (Llama3-8B).

---

### Practical Optimizations

#### 13. Sparse Communication Topology (2024)
[Paper](https://arxiv.org/abs/2406.11776)

**Finding**: Neighbor-connected topologies (D=2/5) achieve:
- 40-50% token cost reduction
- Equal or better accuracy than full connectivity

**When Sparse Wins**: Difficult problems where most agents are wrong initially.

---

#### 14. Voting or Consensus? Decision-Making in MAD (2025)
[Paper](https://arxiv.org/abs/2502.19130)

| Protocol | Best For | Improvement |
|----------|----------|-------------|
| Voting | Reasoning tasks | +13.2% |
| Consensus | Knowledge tasks | +2.8% |

**Insight**: More discussion before voting **reduces** performance. Increase agents instead.

---

## Frameworks & Implementations

| Framework | Focus | Link |
|-----------|-------|------|
| AutoGen | Sparse debate, message routing | [GitHub](https://github.com/microsoft/autogen) |
| LangGraph | Graph-based state machines | [Docs](https://langchain-ai.github.io/langgraph/) |
| CrewAI | Role-based, beginner-friendly | [Docs](https://docs.crewai.com/) |
| MetaGPT | SOP-based software dev | [GitHub](https://github.com/FoundationAgents/MetaGPT) |
| DebateLLM | Benchmark testing | [GitHub](https://github.com/instadeepai/DebateLLM) |

---

## Summary Table

| Paper | Key Contribution | Relevance |
|-------|-----------------|-----------|
| Du et al. (2023) | Original MAD framework | Foundation |
| Liang et al. (2024) | DoT problem, adaptive termination | SoM design |
| Hegazy (2024) | Diversity breakthrough | Agent selection |
| Smit et al. (2024) | MAD skepticism | Baseline comparison |
| MACI (2024) | Hybrid adversarial+collaborative | Architecture |
| Sparse Topology (2024) | Cost optimization | Efficiency |
| Identity Bias (2025) | Anonymization fix | Implementation |
| Voting vs Consensus (2025) | Task-specific aggregation | Aggregation |

---

## Citation BibTeX

```bibtex
@inproceedings{du2024improving,
  title={Improving Factuality and Reasoning in Language Models through Multiagent Debate},
  author={Du, Yilun and Li, Shuang and Torralba, Antonio and Tenenbaum, Joshua B and Mordatch, Igor},
  booktitle={ICML},
  year={2024}
}

@inproceedings{liang2024encouraging,
  title={Encouraging Divergent Thinking in Large Language Models through Multi-Agent Debate},
  author={Liang, Tian and He, Zhiwei and Jiao, Wenxiang and others},
  booktitle={EMNLP},
  year={2024}
}

@inproceedings{zhang2024machinesom,
  title={Exploring Collaboration Mechanisms for LLM Agents: A Social Psychology View},
  author={Zhang, Jintian and others},
  booktitle={ACL},
  year={2024}
}
```
