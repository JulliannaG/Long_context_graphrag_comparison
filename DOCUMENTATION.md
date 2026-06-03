# RAG Benchmarking — Technical Documentation

## Overview

This project benchmarks four Retrieval-Augmented Generation (RAG) systems on long-document question-answering datasets. The research compares a naive vector baseline against hierarchical (RAPTOR), knowledge-graph-based (LightRAG), hierarchical+reranked (SiReRAG) and graph-based (GraphRAG) retrieval strategies.

> For quick-start instructions, CLI flags, project structure, and dataset overview see **README.md**.

**LLM backend:** LLaMA 3.3 via WCSS (Wrocław Centre for Networking and Supercomputing / Clarin-PL cluster)  
**Embedding model:** `BAAI/bge-m3` (1024-dim, multilingual, locally cached)  
**Language:** Python 3.12+

---

## RAG Systems

### Naive RAG (`02_run_naiverag.py`)

The baseline system. Documents are chunked with `SentenceSplitter`, embedded with BGE-M3, and stored in a ChromaDB persistent vector store. No LLM is used during indexing.

- **Index path:** `data/indexes/naive_rag_{dataset}_{split}_{chunk_size}_db/`
- **Default chunk size:** 1200 tokens / 100 overlap (CLI default); experiments used 600/60
- **Retrieval:** single collection, `similarity_top_k=50` as buffer, then token-budget truncation

### RAPTOR (`02_run_raptor.py`)

Hierarchical tree-based RAG. Documents are recursively clustered and summarized to form a tree of abstractions. A custom `WCSSLLM` wrapper handles the LLM calls with retry logic and a per-dataset MD5-keyed disk cache.

**Two modes:**
- **Isolated (default):** one tree per document, stored as `tree_{doc_id}` collections in ChromaDB. Supports resume — empty collections are detected and rebuilt.
- **Global tree (`--global_tree`):** all documents merged into a single `global_tree` collection. Intended for multi-hop datasets (2WikiMultiHopQA).

**Innovation:** Dynamic tree depth — the algorithm stops recursion when a document no longer benefits from deeper summarization, rather than using a fixed depth.

- **Index path:** `data/indexes/raptor_{dataset}_{split}_{chunk_size}_db/`
- **Cache path:** `data/cache/llm_cache_{dataset}_raptor_{chunk_size}_limitNone.json`
- **LLM:** LLaMA 3.3 via WCSS, temperature 0.1, async-safe with a global asyncio lock
- **Retrieval:** `similarity_top_k=30` per collection, nodes merged across all collections, sorted by score, then token-budget truncation

### LightRAG (`02_run_lightrag.py`)

Knowledge-graph plus vector hybrid RAG. Documents are first chunked by LlamaIndex `SentenceSplitter`, then fed to LightRAG which extracts entities and relationships to build a graph alongside a vector store.

**Optimizations applied:**
- `entity_extract_max_gleaning=0` — skips iterative entity re-extraction for speed
- `chunk_token_size=8192` — LightRAG treats each pre-chunked piece as a single unit
- 4 parallel LLM workers (semaphore-controlled)
- Batch processing in groups of 500 chunks with disk persistence after each batch

**Retrieval mode:** `hybrid` by default — splits the token budget equally across local context, global context, and raw text units (1/3 each).

- **Index path:** `data/indexes/lightrag_{dataset}_{split}_{chunk_size}_db/`

### SiReRAG (`02_run_sirerag.py`)

RAPTOR augmented with a re-ranking step. During indexing, each document generates both a RAPTOR tree (stored in the RAPTOR DB) and a set of SiReRAG proposition nodes (stored in a separate SiReRAG DB).

**Retrieval merge strategy:**
1. `similarity_top_k=30` from the RAPTOR store
2. `similarity_top_k=30` from the SiReRAG store
3. Deduplicate by `node_id`, keeping the copy with the higher score
4. Sort merged list by score descending
5. Token-budget truncation

- **Index paths:** `data/indexes/raptor_{dataset}_{split}_{chunk_size}_db/` and `data/indexes/sirerag_{dataset}_{split}_{chunk_size}_db/`
- **Default chunk size:** 600 tokens / 60 overlap

### GraphRAG (`02_run_graphrag.py`)

Microsoft's graph-based RAG. Documents are written to a workspace `input/` directory as plain text files, then indexed via `graphrag.index` which extracts entities and relationships and builds community reports. The workspace acts as the index.

- **LLM:** LLaMA 3.3 via WCSS (completions); **Embeddings:** OpenAI `text-embedding-3-small` (WCSS does not expose an `/embeddings` endpoint)
- **Index path:** `data/indexes/graphrag_{dataset}_{split}_{chunk_size}_workspace/`
- **Query methods:** `local` (entity-centric) and `global` (community map-reduce), selected at retrieval time via `--graphrag_method`

---

## Pipeline Stages

### Stage 1: Data Preparation (`01_download_data.py`, `00_*.py`)

Downloads datasets via HuggingFace loaders and writes standardized JSONL files:

- `documents.jsonl` — `DocumentRecord`: `{id, contents, metadata}`
- `queries.jsonl` — `QueryRecord`: `{id, contents, relevant, metadata}`

Special variants:
- 2WikiMultiHopQA: `corpus_400_filtered.json` (400 filtered articles)
- LiteraryQA: `corpus_51docs_stratified.jsonl` (51 stratified books)

### Stage 2: Indexing (`02_run_*.py`)

Builds the vector/graph index for a given system, dataset, split, and chunk configuration. Each script writes an `index_info.json` with build parameters and timing.

### Stage 3: Retrieval and Generation (`03_retrieve_generate.py`)

For each query in `queries.jsonl`:
1. Retrieves context from the appropriate index
2. Applies `enforce_token_limit()` to respect `--max_tokens`
3. Calls the WCSS LLaMA 3.3 API to generate an answer
4. Extracts the golden answer from query metadata (tries multiple field names)
5. Saves all results to `results/generation/{dataset}/{system}_answers_*.json`

**Output fields per query:** `query_id`, `query_text`, `golden_answer`, `predicted_answer`, `retrieved_tokens`, `retrieved_contexts`

**Token counting:** `tiktoken` with `cl100k_base` encoding (approximation for LLaMA tokenizer).

### Stage 4: Automated Metrics (`04_evaluate_qa.py`)

Loads generation results and computes:

| Metric | Description |
|--------|-------------|
| `bertscore_raw` P/R/F1 | BERTScore without baseline rescaling |
| `bertscore_scaled` P/R/F1 | BERTScore rescaled against language baseline |
| `semantic_similarity_cosine` | Max cosine similarity between predicted answer embedding and all gold answer embeddings |

Multi-reference handling: when a query has multiple gold answers (pipe-separated), BERTScore and semantic similarity each use the best-matching reference.

SQuALITY exclusions: 80 summary-type queries (hardcoded `EXCLUDED_SQUALITY_IDS`) are skipped.

Outputs:
- `results/metrics/{dataset}/{system}_metrics_*.json` — per-query metrics
- `results/metrics/{dataset}/averages/{system}_summary_*.json` — mean and std dev

### Stage 5: LLM-as-a-Judge (`05_llm_judge.py`)

Uses an LLM to evaluate each answer across four criteria:

| Criterion | Scale | Description |
|-----------|-------|-------------|
| `binary_correctness` | 0 / 1 | Core fact correct |
| `correctness_score` | 1–5 | Nuance and completeness |
| `conciseness` | 0 / 1 | Free of irrelevant filler |
| `faithfulness_score` | 0.0–1.0 | Fraction of claims supported by retrieved context |

**APIs supported:** WCSS (LLaMA 3.3, `temperature=0.0`) and OpenAI (`gpt-4o-mini`, JSON mode enforced).

**Concurrency:** `ThreadPoolExecutor` with configurable `--workers`.

**Resume logic:** On restart, already-evaluated query IDs from the output file are skipped. Progress is checkpointed every 10 results.

**Shortcut:** Queries where the generated answer contains "I do not know" and no context was retrieved are assigned predefined scores without calling the judge API.

---

## Configuration

### WCSS API

- **URL:** `https://services.clarin-pl.eu/api/v1/oapi`
- **Model:** `llama3.3`
- **Context window:** 131,000 tokens, max output 4,096 tokens
- **Temperature:** 0.1 for indexing/generation, 0.0 for evaluation

---

## Data Loader Architecture (`src/data_loader/`)

Each dataset has a loader registered via the `@dataset("name")` decorator in `src/data_loader/core/registry.py`. All loaders return `Tuple[List[DocumentRecord], List[QueryRecord]]`.

**Core schemas** (`src/data_loader/core/schemas.py`):
- `DocumentRecord`: `doc_id`, `contents`, `metadata`
- `QueryRecord`: `query_id`, `contents`, `relevant` (list of doc IDs), `metadata`
- `ChunkRecord`, `PassageRecord`

**Answer normalization utilities** (`src/data_loader/datasets/_answer_utils.py`):
- `normalize_yes_no_answers()`
- `normalize_unanswerable_answers()`
- `split_text_answers()`
- `build_unified_answer_metadata()`

---

## Output File Naming Convention

All output files follow a consistent naming pattern:

```
{system}_{stage}_{dataset}_{split}_{chunk_size}_tokens{max_tokens}[_limit{N}].json
```

Examples:
- `naive_answers_qasper_test_600_tokens12000.json`
- `raptor_metrics_squality_test_600_tokens12000.json`
- `lightrag_judged_wcss_narrativeqa_test_600_tokens30000.json`

---

## Library Versions (MT virtual environment)

| Library | Version | Role |
|---|---|---|
| `lightrag-hku` | 1.0.0 | LightRAG system |
| `llama-index-core` / `llama-index` | 0.14.15 | NaiveRAG, RAPTOR, SiReRAG |
| `chromadb` | 1.5.5 | Vector store for Naive/RAPTOR/SiReRAG |
| `sentence-transformers` | 5.2.3 | LightRAG embedding |
| `torch` | 2.10.0 | Embedding model backend |
| `transformers` | 5.3.0 | Embedding model backend |
| `numpy` | 1.26.4 | General numerics |
| `faiss-cpu` | 1.13.2 | RAPTOR vector search |
| `umap-learn` | 0.5.11 | RAPTOR dimensionality reduction |
| `scikit-learn` | 1.8.0 | RAPTOR GMM clustering |
| `tiktoken` | 0.7.0 | Token counting (`cl100k_base`) |
| `httpx` | 0.28.1 | Async WCSS calls (LightRAG) |
| `requests` | 2.32.5 | Sync WCSS calls |
| `openai` | 1.109.1 | RAPTOR LLM calls |
| `tenacity` | 9.1.4 | Retry logic |
| `graphrag` | 0.3.3 | Microsoft GraphRAG |

---

## System Parameters Reference

### Naive RAG

**Indexing** (`02_run_naiverag.py`):

| Parameter | Default | What it controls |
|---|---|---|
| `chunk_size` | 1200 | Tokens per chunk (experiments used 600) |
| `overlap` | 100 | Overlap between adjacent chunks (experiments used 60) |
| `embed_model` | `BAAI/bge-m3` | Embedding model (fixed) |

**Retrieval** (`03_retrieve_generate.py`):

| Parameter | Value | What it controls |
|---|---|---|
| `similarity_top_k` | 50 | Candidates retrieved before token-budget truncation |
| `max_tokens` | CLI flag | Hard token budget; top candidates are kept until budget is exhausted |

---

### RAPTOR

**Indexing-time** (`RaptorRetriever.__init__`):

| Parameter | Default | What it controls |
|---|---|---|
| `tree_depth` | 5 | Max levels of summarization (stopped early by dynamic depth) |
| `similarity_top_k` | 20 | Nodes retrieved per level (collapsed) or per traversal step |
| `mode` | `"collapsed"` | Default retrieval mode |
| `summary_prompt` | `"Summarize the provided text…"` | Prompt for cluster summarization LLM calls |
| `num_workers` | 16 | Concurrent LLM calls during summarization |

**Clustering** (hardcoded in `raptor_pack/llama_index/packs/raptor/clustering.py`):

| Parameter | Default | What it controls |
|---|---|---|
| `reduction_dimension` | 10 | UMAP target dimension before GMM |
| `threshold` | 0.1 | GMM soft-assignment cutoff (chunks can belong to multiple clusters) |
| `max_length_in_cluster` | 10 000 tokens | Clusters exceeding this are recursively split |

**Query-time** (can be overridden per call):

| Parameter | Values | What it controls |
|---|---|---|
| `mode` | `"collapsed"` / `"tree_traversal"` | **collapsed**: all levels pooled into one vector search; **tree_traversal**: top-down parent→child traversal |
| `similarity_top_k` | 30 | Candidates per collection before merging and token-budget truncation |

---

### LightRAG (`lightrag-hku` 1.0.0) — `QueryParam`

| Parameter | Default | What it controls |
|---|---|---|
| `mode` | `"mix"` | `"local"` / `"global"` / `"hybrid"` / `"naive"` / `"mix"` / `"bypass"` |
| `top_k` | 40 | Entities (local) or relationships (global) retrieved from the KG |
| `chunk_top_k` | 20 | Raw text chunks retrieved from vector search |
| `max_entity_tokens` | 6 000 | Token budget for entity context |
| `max_relation_tokens` | 8 000 | Token budget for relationship context |
| `max_total_tokens` | 30 000 | Hard cap over all context (entities + relations + chunks + prompt) |
| `only_need_context` | `False` | Return retrieved context only, skip LLM generation |
| `enable_rerank` | `True` | Rerank retrieved chunks (warns if no reranker model configured) |
| `response_type` | `"Multiple Paragraphs"` | Hint to LLM about output format |
| `hl_keywords` / `ll_keywords` | `[]` | Manually inject high/low-level keywords to bias retrieval |
| `conversation_history` | `[]` | Multi-turn history sent to LLM |

The **ratio knobs** are `max_entity_tokens`, `max_relation_tokens`, and `max_total_tokens` — shifting the balance between graph knowledge (entities/relations) and raw text chunks.

---

### SiReRAG

**Indexing** (`02_run_sirerag.py`):

| Parameter | Default | What it controls |
|---|---|---|
| `chunk_size` | 600 | Tokens per chunk for both RAPTOR and SiReRAG stores |
| `overlap` | 60 | Overlap between adjacent chunks |
| `embed_model` | `BAAI/bge-m3` | Embedding model (fixed) |

**Retrieval** (`03_retrieve_generate.py`):

| Parameter | Value | What it controls |
|---|---|---|
| `similarity_top_k` | 30 | Candidates retrieved from each store (RAPTOR + SiReRAG) independently |
| Deduplication | by `node_id` | When the same node appears in both stores, the copy with the higher score is kept |
| Merge sort | by score descending | Final ranked list before token-budget truncation |

---

### GraphRAG (Microsoft, `graphrag` 0.3.3)

**Local vs global is a query-time choice** — one index is built, then queried in any mode.

There are four search modes:

| Mode | What it does |
|---|---|
| **local** | Entity-centric: finds relevant entities via embedding, expands to neighbors + community reports. Best for specific factual questions. |
| **global** | Community-summary map-reduce over the full graph. Best for broad/thematic questions. |
| **DRIFT** | Iterative local search: starts local, generates follow-up sub-questions, explores further. |
| **basic** | Plain vector search over text chunks — essentially naive RAG. |

**Local search config** (`LocalSearchConfig`):

| Parameter | Default | What it controls |
|---|---|---|
| `text_unit_prop` | 0.5 | Share of token budget for raw text chunks |
| `community_prop` | 0.15 | Share for community reports; remainder → entities + relations |
| `top_k_entities` | 10 | Entities retrieved via embedding similarity |
| `top_k_relationships` | 10 | Relationships expanded from those entities |
| `max_context_tokens` | 12 000 | Total token budget for context |
| `conversation_history_max_turns` | 5 | Multi-turn history passed to LLM |

**Global search config** (`GlobalSearchConfig`):

| Parameter | Default | What it controls |
|---|---|---|
| `max_context_tokens` | 12 000 | Token budget per map call |
| `data_max_tokens` | 12 000 | Total community report tokens to process |
| `map_max_length` | 1 000 words | Max length of each map-step LLM response |
| `reduce_max_length` | 2 000 words | Max length of final reduced answer |
| `dynamic_search_threshold` | 1 | Min relevance rating to include a community report |
| `dynamic_search_max_level` | 2 | Depth in community hierarchy to search |
| `dynamic_search_keep_parent` | `False` | Keep parent community if any child is relevant |

**Basic search config** (`BasicSearchConfig`):

| Parameter | Default | What it controls |
|---|---|---|
| `k` | 10 | Number of text chunks to retrieve |
| `max_context_tokens` | 12 000 | Token budget |
