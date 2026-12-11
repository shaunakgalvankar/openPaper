<!-- Example input. The method and every number in this folder are made up. -->

## Problem Statement

Servers that run large language models keep a key-value (KV) cache for each prompt. When many
requests share a prefix, such as a system prompt, reusing that cache saves most of the prefill
work. GPU memory holds only a few prefixes, so servers must decide which ones to evict. Least
recently used (LRU) eviction treats all prefixes alike, although recomputing a long prefix costs
far more than recomputing a short one.

## Core Hypothesis

Evicting the prefix whose loss costs the least recompute time per byte, weighted by how likely it
is to be used again, gives lower time to first token (TTFT) than LRU at the same memory budget.

## Proposed Method: CostCache

For each cached prefix i, CostCache keeps its length L_i (tokens), its size S_i (bytes) and an
exponentially decayed request rate r_i with a half-life of 60 seconds. Its score is

    score_i = r_i * T(L_i) / S_i

where T(L) = a + b * L is the prefill time, fitted online by least squares. When memory is full,
the prefix with the lowest score is evicted. A heap makes an eviction O(log n).

## Contributions

1. A cost model for prefix-cache eviction that is fitted online and needs no tuning.
2. CostCache, an eviction policy built on it.
3. An evaluation on three workloads against LRU, LFU and an offline optimum.
