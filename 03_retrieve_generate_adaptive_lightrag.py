"""
Adaptive LightRAG — wybiera parametry QueryParam na podstawie kategorii pytania.

Klasyfikator LLM (1 call) → wybór konfiguracji → LightRAG (keyword extraction + generation)

Użycie:
  python 03_retrieve_generate_adaptive_lightrag.py \
      --dataset combined_v3 --split test --chunk_size 600 \
      --max_tokens 30000 \
      --queries_file queries.jsonl
"""

import os
import sys
import json
import time
import asyncio
import argparse
import re
import numpy as np
import httpx
import requests
import tiktoken
from pathlib import Path
from tqdm import tqdm

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

WCSS_TOKEN = os.getenv("WCSS_API_TOKEN")
WCSS_URL   = "https://services.clarin-pl.eu/api/v1/oapi/chat/completions"
MODEL_NAME = "llama3.3"

tokenizer = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text))

CATEGORY_CONFIGS = {
    # --- 2wiki ---
    "comparison": {
        "mode":        "local",
        "top_k":       20,
        "max_tokens":  12_000,
        "text_frac":   0.50,
        "local_frac":  0.50,
        "global_frac": 0.00,
    },
    "bridge_comparison": {
        "mode":        "local",
        "top_k":       20,
        "max_tokens":  15_000,
        "text_frac":   0.50,
        "local_frac":  0.50,
        "global_frac": 0.00,
    },
    "compositional": {
        "mode":        "local",
        "top_k":       35,
        "max_tokens":  15_000,
        "text_frac":   0.40,
        "local_frac":  0.60,
        "global_frac": 0.00,
    },
    "inference": {
        "mode":        "hybrid",
        "top_k":       15,
        "max_tokens":  20_000,
        "text_frac":   0.60,
        "local_frac":  0.20,
        "global_frac": 0.20,
    },
    # --- literaryqa ---
    "Factual": {
        "mode":        "hybrid",
        "top_k":       20,
        "max_tokens":  20_000,
        "text_frac":   0.50,
        "local_frac":  0.25,
        "global_frac": 0.25,
    },
    "Procedural": {
        "mode":        "hybrid",
        "top_k":       20,
        "max_tokens":  25_000,
        "text_frac":   0.50,
        "local_frac":  0.25,
        "global_frac": 0.25,
    },
    "Causal": {
        "mode":        "hybrid",
        "top_k":       15,
        "max_tokens":  25_000,
        "text_frac":   0.50,
        "local_frac":  0.25,
        "global_frac": 0.25,
    },
    "Thematic": {
        "mode":        "hybrid",
        "top_k":       10,
        "max_tokens":  30_000,
        "text_frac":   0.65,
        "local_frac":  0.175,
        "global_frac": 0.175,
    },
}

FALLBACK_CONFIG = {
    "mode":        "hybrid",
    "top_k":       20,
    "max_tokens":  20_000,
    "text_frac":   0.50,
    "local_frac":  0.25,
    "global_frac": 0.25,
}

VALID_CATEGORIES = set(CATEGORY_CONFIGS.keys())

# ─── Klasyfikator LLM ─────────────────────────────────────────────────────────

CLASSIFIER_SYSTEM = (
    "You are a query classifier for a Retrieval-Augmented Generation system. "
    "Respond ONLY with valid JSON."
)

CLASSIFIER_PROMPT = """Classify the query into exactly one of the following 8 categories.

CATEGORIES:
- Comparison: Directly compares two entities on a shared attribute. ("Which is older, X or Y?")
- Bridge_comparison: Compares entities found by first resolving intermediate facts. ("Are the directors of X and Y from the same country?")
- Compositional: Multi-hop fact chain — answer requires finding an intermediate entity first. ("What is the nationality of the director of X?")
- Inference: Requires implicit reasoning or drawing a conclusion from multiple facts. ("Would person X have agreed with person Y's decision?")
- Factual: Single, concrete fact about a literary work or character. ("Who wrote X?", "Where does Y live?")
- Procedural: Sequence of events or actions within a narrative. ("How does character X achieve Y?")
- Causal: Cause-and-effect relationships in a narrative. ("Why did X happen?", "What caused Y to do Z?")
- Thematic: Abstract themes, motifs, or symbolic meaning. ("What does X symbolize?", "What is the central theme of?")

Respond ONLY with valid JSON:
{{"category": "<category_name>"}}

Query: {query}"""


def classify_query(query: str) -> str:
    """Klasyfikuje zapytanie do jednej z 8 kategorii. Przy błędzie zwraca None."""
    headers = {
        "Authorization": f"Bearer {WCSS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": CLASSIFIER_SYSTEM},
            {"role": "user", "content": CLASSIFIER_PROMPT.format(query=query)},
        ],
        "temperature": 0.0,
    }

    for attempt in range(3):
        try:
            resp = requests.post(WCSS_URL, headers=headers, json=payload, timeout=60.0)
            if resp.status_code == 429:
                time.sleep(5.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()

            # wyciągnij JSON nawet jeśli model dodał tekst wokół
            match = re.search(r'\{[^}]+\}', content)
            if match:
                parsed = json.loads(match.group())
                cat = parsed.get("category", "").strip()
                if cat in VALID_CATEGORIES:
                    return cat
            # fallback: szukaj samej nazwy kategorii w odpowiedzi
            for cat in VALID_CATEGORIES:
                if cat.lower() in content.lower():
                    return cat
        except Exception as e:
            print(f"\n  [CLASSIFIER] Attempt {attempt + 1} failed: {e}")
            time.sleep(3.0)

    return None


# ─── LightRAG setup ───────────────────────────────────────────────────────────

_EMBEDDER = SentenceTransformer("BAAI/bge-m3")

async def _embedding_func(texts: list[str]) -> np.ndarray:
    return _EMBEDDER.encode(texts, show_progress_bar=False)

async def _llm_func(prompt: str, system_prompt: str = None,
                    history_messages: list = [], **kwargs) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    headers = {
        "Authorization": f"Bearer {WCSS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"model": MODEL_NAME, "messages": messages, "temperature": 0.1}

    async with httpx.AsyncClient(timeout=180.0) as client:
        for attempt in range(3):
            try:
                resp = await client.post(WCSS_URL, headers=headers, json=payload)
                if resp.status_code == 429:
                    await asyncio.sleep(5.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                await asyncio.sleep(3.0)
    return ""


_rag_instance: LightRAG | None = None
_rag_working_dir: str | None = None


def get_rag(working_dir: str) -> LightRAG:
    global _rag_instance, _rag_working_dir
    if _rag_instance is None or _rag_working_dir != working_dir:
        embedding_func = EmbeddingFunc(
            embedding_dim=1024,
            max_token_size=8192,
            func=_embedding_func,
        )
        _rag_instance = LightRAG(
            working_dir=working_dir,
            llm_model_func=_llm_func,
            llm_model_name=MODEL_NAME,
            embedding_func=embedding_func,
        )
        _rag_working_dir = working_dir
    return _rag_instance


def build_query_param(config: dict) -> QueryParam:
    max_tokens    = config["max_tokens"]
    text_budget   = int(max_tokens * config["text_frac"])
    local_budget  = int(max_tokens * config["local_frac"])
    global_budget = int(max_tokens * config["global_frac"])
    return QueryParam(
        mode=config["mode"],
        only_need_context=True,
        top_k=config["top_k"],
        max_token_for_text_unit=text_budget,
        max_token_for_local_context=local_budget,
        max_token_for_global_context=global_budget,
    )


def get_adaptive_lightrag_contexts(
    query: str,
    category: str,
    working_dir: str,
) -> tuple[list[str], str]:
    """Zwraca (contexts, detected_category)."""
    config = CATEGORY_CONFIGS.get(category, FALLBACK_CONFIG)
    rag    = get_rag(working_dir)
    param  = build_query_param(config)

    try:
        context_str = rag.query(query, param=param)
        contexts = [context_str] if context_str and context_str.strip() else []
    except Exception as e:
        print(f"\n  [LIGHTRAG] Query error: {e}")
        contexts = []

    return contexts, category


# ─── Answer generation ────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an expert Question-Answering system. "
    "Answer the user's question based EXCLUSIVELY on the provided context. "
    "If the answer cannot be found in the context, state 'I do not know'."
)


def generate_answer(system_prompt: str, user_prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {WCSS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
    }
    for attempt in range(4):
        try:
            resp = requests.post(WCSS_URL, headers=headers, json=payload, timeout=300.0)
            if resp.status_code == 429:
                time.sleep(5.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"\n  [GENERATOR] Attempt {attempt + 1} failed: {e}")
            time.sleep(4.0)
    return "ERROR_GENERATING_ANSWER"


# ─── Golden answer extraction (reused from 03_retrieve_generate.py) ──────────

def extract_golden_answer(q: dict) -> str:
    meta = q.get("metadata", {})
    if "reference_answers" in meta:
        refs = meta["reference_answers"]
        ans_list = [r.get("response_text") for r in refs if r.get("response_text")]
        if ans_list:
            return " | ".join(ans_list)
    for key in ["extractive_span_text_answer", "free_text_answer", "answer",
                "gold_answer", "expected_answer"]:
        if meta.get(key):
            val = meta[key]
            return str(val) if not isinstance(val, list) else " | ".join(map(str, val))
    if "answers" in q:
        q_ans_list = []
        for a in q["answers"]:
            ans_data = a.get("answer", {})
            if ans_data.get("unanswerable"):
                q_ans_list.append("Unanswerable")
            elif ans_data.get("yes_no") is not None:
                q_ans_list.append("Yes" if ans_data["yes_no"] else "No")
            elif ans_data.get("free_form_answer"):
                q_ans_list.append(ans_data["free_form_answer"])
            elif ans_data.get("extractive_spans"):
                q_ans_list.append(", ".join(ans_data["extractive_spans"]))
        q_ans_list = list(dict.fromkeys(x for x in q_ans_list if x))
        if q_ans_list:
            return " | ".join(q_ans_list)
    return "NOT_FOUND"


# ─── CLI ──────────────────────────────────────────────────────────────────────

def setup_argparse():
    parser = argparse.ArgumentParser(
        description="Adaptive LightRAG — per-category QueryParam selection"
    )
    parser.add_argument("--dataset",      type=str, required=True)
    parser.add_argument("--split",        type=str, required=True)
    parser.add_argument("--chunk_size",   type=int, required=True)
    parser.add_argument("--max_tokens",   type=int, default=None,
                        help="Ignorowany — budżet tokenów określany per kategoria z CATEGORY_CONFIGS")
    parser.add_argument("--limit",        type=int, default=None)
    parser.add_argument("--queries_file", type=str, default=None,
                        help="Override queries filename, relative to data/processed/{dataset}/{split}/")
    parser.add_argument("--index_suffix", type=str, default="",
                        help="Suffix for index dir, e.g. '_v3'")
    return parser.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = setup_argparse()

    print("\n" + "=" * 60)
    print("  ADAPTIVE LIGHTRAG — per-category parameter selection")
    print(f"  Dataset:    {args.dataset} / {args.split}")
    print(f"  Chunk size: {args.chunk_size}")
    print(f"  Max tokens: {args.max_tokens}")
    print("=" * 60)
    print("\n⏳ Ładowanie modelu embeddingu BGE-M3...")

    # Paths
    if args.queries_file:
        queries_path = Path(f"data/processed/{args.dataset}/{args.split}/{args.queries_file}")
    else:
        queries_path = Path(f"data/processed/{args.dataset}/{args.split}/queries.jsonl")

    working_dir = (
        f"./data/indexes/lightrag_{args.dataset}_{args.split}"
        f"_{args.chunk_size}_db{args.index_suffix}"
    )

    output_dir = Path(f"results/generation/{args.dataset}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # token label = max budżet w konfiguracji (używany do dopasowania pliku w 04/05)
    TOKENS_LABEL = max(c["max_tokens"] for c in CATEGORY_CONFIGS.values())
    limit_suffix = f"_limit{args.limit}" if args.limit else ""
    output_path = (
        output_dir
        / f"adaptive_lightrag_answers_{args.dataset}_{args.split}"
          f"_{args.chunk_size}_tokens{TOKENS_LABEL}{limit_suffix}{args.index_suffix}.json"
    )
    checkpoint_path = output_path.with_suffix(".checkpoint.jsonl")

    if not os.path.exists(working_dir):
        print(f"\n[CRITICAL ERROR] Indeks nie istnieje: {working_dir}")
        return

    with open(queries_path, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        queries = queries[: args.limit]

    # Resume from checkpoint
    results = []
    processed_ids: set[str] = set()
    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    entry = json.loads(line)
                    results.append(entry)
                    processed_ids.add(entry["query_id"])
        print(f"[RESUME] Wczytano {len(processed_ids)} wyników z checkpointu.")

    # Statystyki klasyfikacji
    category_counts: dict[str, int] = {}
    fallback_count = 0

    checkpoint_file = open(checkpoint_path, "a", encoding="utf-8")

    print(f"\n✅ Indeks: {working_dir}")
    print(f"   Pytania: {len(queries)} | Plik wyjściowy: {output_path}\n")

    for q in tqdm(queries, desc="Adaptive LightRAG"):
        q_id   = q.get("_id", str(q.get("id", "unknown")))
        q_text = q.get("contents") or q.get("question") or q.get("query") or "NOT_FOUND"

        if q_text == "NOT_FOUND" or q_id in processed_ids:
            continue

        # 1. Klasyfikuj kategorię (zawsze przez LLM — ground truth służy do ewaluacji)
        ground_truth_cat = q.get("metadata", {}).get("category")  # może być None
        detected_cat = classify_query(q_text)

        if detected_cat is None:
            # fallback: użyj ground truth jeśli dostępne, inaczej hybrid
            detected_cat = ground_truth_cat if ground_truth_cat in VALID_CATEGORIES else "FALLBACK"
            fallback_count += 1
        category_counts[detected_cat] = category_counts.get(detected_cat, 0) + 1

        # 2. Retrieve z adaptacyjnymi parametrami
        try:
            contexts, _ = get_adaptive_lightrag_contexts(
                query=q_text,
                category=detected_cat,
                working_dir=working_dir,
            )
        except Exception as e:
            print(f"\n[ERROR] Retrieval failed for {q_id}: {e}")
            contexts = []

        # 3. Generuj odpowiedź
        if not contexts:
            answer      = "I do not know. (No context retrieved)"
            tokens_used = 0
        else:
            joined_context = "\n\n---\n\n".join(contexts)
            user_prompt    = f"Context:\n{joined_context}\n\nQuestion: {q_text}\nAnswer:"
            answer         = generate_answer(SYSTEM_PROMPT, user_prompt)
            tokens_used    = count_tokens(joined_context)

        golden_answer = extract_golden_answer(q)

        entry = {
            "query_id":           q_id,
            "query_text":         q_text,
            "golden_answer":      golden_answer,
            "predicted_answer":   answer,
            "retrieved_tokens":   tokens_used,
            "retrieved_contexts": contexts,
            "detected_category":  detected_cat,
            "ground_truth_category": ground_truth_cat,
        }
        results.append(entry)
        checkpoint_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        checkpoint_file.flush()

    checkpoint_file.close()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    checkpoint_path.unlink(missing_ok=True)

    print(f"\n[SUCCESS] Zapisano {len(results)} wyników → {output_path}")
    print(f"\nRozkład wykrytych kategorii:")
    for cat, n in sorted(category_counts.items()):
        cfg = CATEGORY_CONFIGS.get(cat, FALLBACK_CONFIG)
        print(f"  {cat:<20} {n:>4}x  |  mode={cfg['mode']}, top_k={cfg['top_k']}")
    if fallback_count:
        print(f"  FALLBACK (błąd klasyfikatora): {fallback_count}x")


if __name__ == "__main__":
    main()
