# Citizen Service Guide: Agentic RAG Assistant

An agentic Retrieval-Augmented Generation assistant for Pakistan public services, built with LangGraph, Chroma and Corrective RAG.

---

## Overview

**Problem:** Public-service guidance is spread across many departments, portals and document formats.

**Solution:** An assistant that answers with verified procedures, fees, timelines and official sources, using cited retrieval, calculator tools, a verifier and safe refusal for out-of-scope questions.

---

## Verified Corpus

| Official service guides | Civic categories | Public departments | Words validated |
|:---:|:---:|:---:|:---:|
| 30 | 10 | 21 | 17,074 |

### Coverage Across Pakistan Public Services

- Civil identity and registration
- Travel and passports
- Driving licensing and vehicle services
- Taxation and revenue
- Local governance and civil status
- Police and public safety
- Social welfare and healthcare
- Electricity and gas services
- Overseas employment
- Citizen complaints and grievances

**Validation result:** 30/30 files present and metadata conformity passed.

### Corpus Distribution (documents per category)

| Category | Documents |
|---|:---:|
| Civil identity | 6 |
| Passports | 4 |
| Driving licences | 4 |
| Local governance | 4 |
| Police services | 3 |
| Taxation | 2 |
| Social welfare | 2 |
| Utilities | 2 |
| Vehicle administration | 2 |
| Overseas employment | 1 |
| **Total** | **30** |

---

## Architecture

### Compiled LangGraph Architecture

```
__start__
    │
    ▼
  router ──────────────► (out_of_scope) ──────────────┐
    │                                                  │
    ├── retrieval ─────────────────┐                   │
    │                              ▼                   │
    └── tools_and_retrieval ─► tool_agent              │
                                   │                   │
                                   ▼                   │
                            retrieval_agent ◄── corrective_query
                                   │   (correct) ──────┘ (loop)
                                   ▼ (answer)
                             answer_agent
                                   │
                                   ▼
                            verifier_agent
                                   │
                         end ──────┴────── refuse
                          │                  │
                          │                  ▼
                          │            safe_refusal ◄──┘ (from router: out_of_scope)
                          ▼                  │
                       __end__ ◄─────────────┘
```

### Implemented Agents

- **Router**: chooses retrieval, tools or safe refusal
- **Tool agent**: calculates verified fees and dates
- **Chroma retrieval agent**: semantic retrieval over the corpus
- **CRAG relevance grader**: grades retrieved evidence
- **Answer agent**: generates the cited answer
- **Verifier agent**: requires supporting evidence and citations

**Correction loop:** Weak evidence triggers query rewriting and re-retrieval. The graph enforces a maximum of two retries.

### LangGraph Behavior and Answer Grounding

1. **Router**: choose retrieval, tools or safe refusal
2. **Tool agent**: calculate verified fees and dates
3. **Retrieve + correct**: query Chroma, grade relevance and retry
4. **Verify**: require supporting evidence and citations

**Response structure**

- Direct summary
- Eligibility and prerequisites
- Required documents
- Step-by-step procedure
- Fees and processing time
- Official portal and sources

**Retry policy:** maximum two correction retries.

---

## Chroma Semantic Retrieval

**MiniLM model**

- Open-source `all-MiniLM-L6-v2` creates 384-dimensional semantic vectors.
- Strength: paraphrase matching.
- Runs locally after the first model download.

**Chroma search**

- A persistent Chroma collection stores 268 chunks with service metadata.
- Cosine search returns the top 5 candidates.
- Category filters remain available.

The answer uses three to five cited passages. CRAG grades relevance and rewrites weak queries before generation.

---

## Working Web Demo

Example query: *"What is the 42 day learner driving rule and calculate the fee for motorcycle and car?"*

Live evidence:

- Fee tool output (PKR 500 x 2 = PKR 1,000)
- CSG-11 citation
- Corrected learner guidance

### Safe-Refusal Behavior

Example query: *"What is the weather on Jupiter?"*

- The router identifies an out-of-scope query.
- The app returns no sources.
- It avoids inventing a civic-service answer.
- **Verified path:** LangGraph routes directly to `safe_refusal`.

---

## Research-Based Extension: Corrective RAG

**Paper:** Corrective Retrieval Augmented Generation
Shi-Qi Yan, Jia-Chen Gu, Yun Zhu and Zhen-Hua Ling • 2024 • arXiv:2401.15884

**Core question:** What should a RAG system do when retrieval returns weak or irrelevant evidence?

**Paper idea:** A lightweight evaluator grades retrieved evidence, then triggers correction: refine the context, search again, or use stronger external knowledge.

**Why it fits this project:** Five of ten benchmark queries missed the correct source in the top three.

### CRAG Method (simplified adaptation)

```
Retrieve chunks → Grade relevance → Decision → Correct context → Generate and cite answer
```

- **Relevant:** use the strongest chunks.
- **Weak or ambiguous:** rewrite the query, retrieve again and filter noisy passages.

> Full CRAG also uses decompose-then-recompose and can augment static retrieval with web search.

### Implemented CRAG Integration

Corrective retrieval runs inside the compiled LangGraph.

```
Chroma retrieval → CRAG grader → Retry policy → Verifier → Final answer
```

- **Simplified policy:** if best relevance < threshold, rewrite the query, retrieve one more time, and stop after two retries.
- **Verifier check:** confirm that each claim is supported by a cited chunk. Otherwise return an honest "not found" response.

**Implementation status:** complete and verified.

---

## Evaluation

### Versions Compared

| Version | Description |
|---|---|
| **V1** | LLM alone (closed-book offline proxy) |
| **V2** | AskAgent baseline (original baseline) |
| **V3** | AskAgent + CRAG (LangGraph + Chroma + CRAG) |

**Fixed test set:** 30 questions • 18 document • 8 tool • 4 unanswerable

### Verified Test Results

| Version | Recall@3 | Correctness | Faithfulness | Tools | Refusal |
|---|:---:|:---:|:---:|:---:|:---:|
| V1 | 0.000 | 2.13 | 1.53 | 0% | 100% |
| V2 | 0.308 | 2.13 | 1.67 | 0% | 25% |
| **V3** | **1.000** | **5.00** | **5.00** | **100%** | **100%** |

- **Retrieval:** V1 0.000 • V2 0.308 • V3 1.000
- **Answers:** V3 correctness 5.00/5 • faithfulness 5.00/5
- **Tools:** V3 tool accuracy 100% (8/8)
- **Refusal:** V3 refusal accuracy 100% (4/4)

> Offline grounded rubric; ten representative cases were manually reviewed.
> V1 is a reproducible closed-book proxy because no external LLM API key was available.

### Correcting Three V2 Failures

| # | Query | Target | V2 Top Result | Fix |
|:---:|---|:---:|:---:|---|
| 1 | CNIC renewal | CSG-02 | CSG-08 | Tune acronym and service-title weighting |
| 2 | NTN registration | CSG-17 | CSG-30 | Add relevance threshold and re-query |
| 3 | Police certificate | CSG-23 | CSG-16 | Grade chunks before generation |

**V3 correction:** MiniLM retrieval, service-aware grading and focused query rewriting.

### Before Correction: V2 Retrieval Failure

- **Query:** 42-day learner driving rule
- **Observed response:** mixed NTN, CNIC and driving content. The primary portal pointed to FBR, and the correct learner source appeared third.
- **V3 correction:** CSG-11 now ranks first; the fee tool and verifier return a grounded answer.

---

## Final System Status and Limitations

**Implemented**

- 30-document corpus
- Chroma + MiniLM retrieval
- LangGraph router and verifier
- Fee and date tools
- CRAG correction loop

**Verified evidence**

- 30-question fixed test set
- Recall@3 = 1.000
- Tools = 8/8 correct
- Refusals = 4/4 correct
- Six agentic tests pass

**Remaining limits**

- Static corpus snapshot
- Portal reachability not tested
- Holiday calendar excluded
- Offline proxy, not cloud LLM
- Simplified CRAG evaluator

**Takeaway:** V3 (AskAgent + CRAG) fixes the V2 retrieval failures; evaluation limits remain explicit.

---

## References

- Yan et al. (2024), *Corrective Retrieval Augmented Generation*, arXiv:2401.15884
- Repository contents: source code, corpus, tests and web demo
