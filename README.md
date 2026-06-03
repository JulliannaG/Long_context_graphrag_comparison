# RAG Systems Benchmark — Master's Thesis

Benchmarking four RAG (Retrieval-Augmented Generation) systems on long-document QA datasets.

**LLM backbone:** `llama3.3` via WCSS API (Clarin-PL HPC)  
**Embedding model:** `BAAI/bge-m3` (HuggingFace, loaded locally)  
**Evaluated systems:** Naive RAG · RAPTOR · LightRAG · GraphRAG

---

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv venv && source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set API credentials
cp .env.example .env   # fill in WCSS_API_TOKEN and OPENAI_API_KEY

# 4. Download a dataset
python 01_download_data.py --dataset qasper --split test

# 5. Build an index
python 02_run_naiverag.py --dataset qasper --split test --chunk_size 600 --overlap 60

# 6. Generate answers
python 03_retrieve_generate.py --system naive --dataset qasper --split test --chunk_size 600 --max_tokens 12000

# 7. Evaluate
python 04_evaluate_qa.py   --system naive --dataset qasper --split test --chunk_size 600 --max_tokens 12000
python 05_llm_judge.py     --system naive --dataset qasper --split test --chunk_size 600 --max_tokens 12000 --api wcss --workers 10

# 8. Compute averages
python calculate_averages.py --file results/llm_judge/qasper/naive_judged_wcss_qasper_test_600_tokens12000.json
```

---

## Pipeline Overview

Run scripts **in order** for each dataset × system combination:

| Step | Script | Description |
|------|--------|-------------|
| 0 | `00_*.py` | One-time data preparation utilities (filtering, sampling, analysis) |
| 1 | `01_download_data.py` | Download dataset and save to `data/processed/` |
| 2 | `02_run_<system>.py` | Build the index for a given RAG system |
| 3 | `03_retrieve_generate.py` | Retrieve context + generate answers |
| 4 | `04_evaluate_qa.py` | Automated metrics: BERTScore + cosine similarity |
| 5 | `05_llm_judge.py` | LLM-as-judge evaluation (binary correctness, 1–5 correctness, faithfulness, conciseness) |

---

## Scripts

### Indexing (Step 2)

```bash
python 02_run_naiverag.py  --dataset qasper --split test --chunk_size 600 --overlap 60
python 02_run_raptor.py    --dataset qasper --split test --chunk_size 600 --overlap 60
python 02_run_lightrag.py  --dataset qasper --split test --chunk_size 600 --overlap 60
python 02_run_sirerag.py   --dataset qasper --split test --chunk_size 600 --overlap 60
python 02_run_graphrag.py  --dataset qasper --split test --chunk_size 600 --overlap 60
```

Key flags:
- `--global_tree` (RAPTOR only) — builds a single cross-document tree instead of per-document trees
- `--corpus_file` (LightRAG only) — override the default corpus filename
- `--index_suffix` (LightRAG only) — append a suffix to the index directory (e.g. `_v2`)

### Generation (Step 3)

```bash
# Naive / RAPTOR / LightRAG / SireRAG
python 03_retrieve_generate.py --system naive --dataset qasper --split test \
    --chunk_size 600 --max_tokens 12000

# LightRAG — mode selection (hybrid | local | global | naive | mix)
python 03_retrieve_generate.py --system lightrag --dataset literaryqa --split test \
    --chunk_size 600 --max_tokens 30000 --lightrag_mode mix --lightrag_top_k 20

# GraphRAG — method selection (local | global)
python 03_retrieve_generate.py --system graphrag --dataset qasper --split test \
    --chunk_size 600 --max_tokens 12000 --graphrag_method local
```

Key flags:
- `--max_tokens` — token budget for retrieved context (default 12 000; use 30 000 for literary datasets)
- `--queries_file` — override the default queries filename
- `--index_suffix` — use an index built with a matching suffix

### Evaluation (Steps 4–5)

```bash
python 04_evaluate_qa.py --system naive --dataset qasper --split test \
    --chunk_size 600 --max_tokens 12000

python 05_llm_judge.py --system naive --dataset qasper --split test \
    --chunk_size 600 --max_tokens 12000 --api wcss --workers 10
```

GraphRAG/LightRAG require the same mode/method flag used during generation:
```bash
python 04_evaluate_qa.py --system graphrag --dataset qasper --split test \
    --chunk_size 600 --max_tokens 12000 --graphrag_method local

python 05_llm_judge.py --system lightrag --dataset literaryqa --split test \
    --chunk_size 600 --max_tokens 30000 --lightrag_mode mix --api wcss --workers 10
```

### Utility Scripts

| Script | Purpose |
|--------|---------|
| `calculate_averages.py` | Compute averages from a (possibly incomplete) LLM judge file |
| `calculate_averages_by_category.py` | Break down LLM judge scores per question category |
| `compare_judge_scores.py` | Find queries where system A scored low and system B scored high |
| `collect_averages.py` | Gather all scattered average files into `results/averages/` |

### Data Preparation Scripts (`00_*.py`)

| Script | Purpose |
|--------|---------|
| `00_download_data.py` | (if present) Download raw datasets |
| `00_filter_documents.py` | Filter documents by length/quality |
| `00_stratified_sampling.py` | Stratified query sampling by category |
| `00_double_stratified_sampling.py` | Stratified document sampling by length + query sampling |
| `00_categorize_queries_literaryqa.py` | LLM-based query categorization for LiteraryQA |
| `00_analyze_corpus_length.py` | Corpus length statistics |
| `00_sample_v2_2wiki.py` | 2WikiMultihopQA v2 sampling |

---

## RAG Systems

| System | Key Idea | Index type |
|--------|----------|------------|
| `naive` | Chunk → embed → retrieve top-k | ChromaDB vector store (LlamaIndex) |
| `raptor` | Recursive summarization tree + vector search | ChromaDB per-document trees |
| `lightrag` | Knowledge graph + vector retrieval | LightRAG working directory |
| `graphrag` | Community-based knowledge graph (Microsoft) | GraphRAG workspace |
| `sirerag` | RAPTOR trees + re-ranked vector retrieval | RAPTOR + SireRAG index dirs |

**RAPTOR innovation:** dynamic tree depth — stops recursion when clustering no longer yields compression, instead of building to a fixed depth.

**LightRAG query modes:**
- `hybrid` — local + global graph retrieval, equal token budget split (33/33/33)
- `mix` — KG + vector retrieval, text-heavy split (50% chunks, 25% entities, 25% relations)
- `local` — entity-focused retrieval
- `global` — community/summary-based retrieval
- `naive` — plain vector search

---

## Datasets

| Dataset | Domain | Query type | Default `--max_tokens` |
|---------|--------|-----------|----------------------|
| `qasper` | Scientific papers | Factual QA | 12 000 |
| `2wiki` | Wikipedia multi-hop | Compositional / comparison | 6 000 |
| `squality` | Long documents | Factual QA | 12 000 |
| `literaryqa` | Literary novels | Thematic / factual | 30 000 |

Loaders are registered via `src/data_loader/core/registry.py`. Each outputs:
- `data/processed/{dataset}/{split}/documents.jsonl`
- `data/processed/{dataset}/{split}/queries.jsonl`

---

## Project Structure

```
.
├── 00_*.py                        # Data preparation utilities
├── 01_download_data.py            # Dataset downloader
├── 02_run_<system>.py             # Indexing scripts (naive, raptor, lightrag, graphrag, sirerag)
├── 03_retrieve_generate.py        # Retrieval + answer generation
├── 04_evaluate_qa.py              # Automated metrics (BERTScore, cosine similarity)
├── 05_llm_judge.py                # LLM-as-judge evaluation
├── calculate_averages.py          # Aggregate averages from judge output
├── calculate_averages_by_category.py
├── compare_judge_scores.py        # Cross-system score comparison
├── collect_averages.py            # Gather all avg files to results/averages/
├── requirements.txt
├── .env                           # API credentials (not in repo)
│
├── src/
│   └── data_loader/
│       ├── core/registry.py       # Dataset loader registry
│       └── datasets/              # Per-dataset loaders
│
├── data/
│   ├── raw/{dataset}/             # Original downloaded files
│   ├── processed/{dataset}/{split}/
│   │   ├── documents.jsonl
│   │   └── queries.jsonl
│   ├── indexes/                   # Built vector stores / graph workspaces
│   │   ├── naive_rag_{dataset}_{split}_{chunk_size}_db/
│   │   ├── raptor_{dataset}_{split}_{chunk_size}_db/
│   │   ├── lightrag_{dataset}_{split}_{chunk_size}_db/
│   │   └── graphrag_{dataset}_{split}_{chunk_size}_workspace/
│   └── cache/llm_cache.json       # RAPTOR LLM response cache
│
├── results/
│   ├── generation/{dataset}/      # Generated answers (.json)
│   ├── metrics/{dataset}/         # BERTScore + cosine similarity per query
│   │   └── averages/              # Aggregate metric summaries
│   ├── llm_judge/{dataset}/       # LLM judge detailed results
│   │   └── averages/              # Aggregate judge summaries
│   └── averages/                  # Consolidated averages (all datasets)
│
└── external_systems/              # Git submodules
    ├── lightrag/
    ├── raptor/
    ├── graphrag/
    └── sirerag/
```

---

## Environment Setup

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

Create a `.env` file in the project root:
```
WCSS_API_TOKEN=your_wcss_token_here
OPENAI_API_KEY=your_openai_key_here
```

**RAPTOR** requires a local path install. The pack lives at `raptor_pack/llama_index/packs/raptor/` and is loaded via a `sys.path` hack in `02_run_raptor.py`.

---

## Chunk Sizes Tested

| `--chunk_size` | `--overlap` | Notes |
|---------------|------------|-------|
| 300 | 30 | Short |
| 600 | 60 | Default / main experiments |
| 1200 | 120 | Long |

---

## Results

Aggregated average files are stored in `results/averages/`. Run `collect_averages.py` to sync all scattered per-dataset averages into this directory:

```bash
python collect_averages.py
```
