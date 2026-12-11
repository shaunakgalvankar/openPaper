<!-- Example input. The method and every number in this folder are made up. -->

## Experimental Setup

- Model: Llama 3.1 8B, served with vLLM on one NVIDIA A100 (80 GB).
- Cache budget: 20 GB of GPU memory unless stated otherwise.
- Workloads (10,000 requests each, Poisson arrivals at 8 requests/s):
  - Chat: ShareGPT conversations, shared system prompts of 200 to 2,000 tokens.
  - RAG: Natural Questions with 5 retrieved passages, prefixes of 1,000 to 6,000 tokens.
  - Agents: tool-use traces, shared prefixes of 2,000 to 12,000 tokens.
- Baselines: LRU, LFU, and Belady's offline optimum as an upper bound.
- Metrics: prefix hit rate (token-weighted) and TTFT. Mean of 5 runs.

## Raw Numeric Data

### Table 1: Main results

| Workload | Policy    | Hit rate (%) | Mean TTFT (ms) | P99 TTFT (ms) |
|----------|-----------|--------------|----------------|---------------|
| Chat     | LRU       | 61.2         | 142            | 610           |
| Chat     | LFU       | 59.8         | 148            | 655           |
| Chat     | CostCache | 63.0         | 137            | 571           |
| Chat     | Belady    | 70.4         | 121            | 498           |
| RAG      | LRU       | 44.7         | 318            | 1240          |
| RAG      | LFU       | 47.1         | 305            | 1195          |
| RAG      | CostCache | 55.9         | 254            | 968           |
| RAG      | Belady    | 63.5         | 221            | 840           |
| Agents   | LRU       | 38.5         | 521            | 2310          |
| Agents   | LFU       | 41.3         | 498            | 2205          |
| Agents   | CostCache | 54.2         | 377            | 1590          |
| Agents   | Belady    | 60.8         | 332            | 1405          |

### Table 2: Cache budget (Agents workload, mean TTFT in ms)

| Budget (GB) | LRU | CostCache |
|-------------|-----|-----------|
| 10          | 688 | 541       |
| 20          | 521 | 377       |
| 40          | 342 | 289       |
| 60          | 255 | 248       |

### Table 3: Ablation (Agents workload)

| Variant                     | Hit rate (%) | Mean TTFT (ms) |
|-----------------------------|--------------|----------------|
| CostCache                   | 54.2         | 377            |
| Without request rate r_i    | 43.9         | 472            |
| Without prefill time T(L_i) | 46.0         | 451            |
| T fitted offline            | 54.6         | 374            |

Eviction overhead: 0.08 ms per eviction at 5,000 cached prefixes.

## Observations

- The gain grows with prefix length: 3.5% lower mean TTFT on Chat, 20.1% on RAG, 27.6% on Agents.
- With a 60 GB budget, almost everything fits and the policies are nearly equal (248 vs 255 ms).
- On Chat, prefixes are of similar length, so the cost term rarely changes the decision.
- Fitting T online costs almost nothing compared with an offline fit (377 vs 374 ms).
