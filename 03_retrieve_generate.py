import os
import json
import argparse
import asyncio
import requests
import httpx
import chromadb
import numpy as np
import tiktoken
from pathlib import Path
from tqdm import tqdm

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# LightRAG imports
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ==========================================
# GLOBAL CONFIGURATION
# ==========================================
WCSS_TOKEN = os.getenv("WCSS_API_TOKEN")
WCSS_URL = "https://services.clarin-pl.eu/api/v1/oapi/chat/completions"
MODEL_NAME = "llama3.3"

# Inicjalizacja tokenizera (bardzo zbliżony do Llama 3)
tokenizer = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    """Zwraca dokładną liczbę tokenów w tekście."""
    return len(tokenizer.encode(text))

def enforce_token_limit(nodes: list, max_tokens: int) -> list[str]:
    """
    Pakuje fragmenty do promptu, dopóki nie zostanie osiągnięty limit max_tokens.
    """
    selected_texts = []
    current_tokens = 0
    
    for node in nodes:
        text = node.text if hasattr(node, 'text') else str(node)
        t_count = count_tokens(text)
        
        # Jeśli dodanie tego fragmentu nie przekroczy budżetu
        if current_tokens + t_count <= max_tokens:
            selected_texts.append(text)
            current_tokens += t_count
        else:
            break
            
    return selected_texts

# ==========================================
# WCSS API GENERATOR (For Final Answer)
# ==========================================
class WCSSGenerator:
    def __init__(self):
        pass 

    def generate_answer(self, system_prompt: str, user_prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {WCSS_TOKEN}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1,
        }

        import time as _time
        for attempt in range(4):
            try:
                response = requests.post(WCSS_URL, headers=headers, json=payload, timeout=300.0)
                if response.status_code == 429:
                    _time.sleep(5.0 * (attempt + 1))
                    continue
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:
                print(f"\n[ERROR] WCSS API Generation failed (attempt {attempt + 1}/4): {e}")
                _time.sleep(4.0)
        return "ERROR_GENERATING_ANSWER"

# ==========================================
# RETRIEVAL HANDLERS
# ==========================================
def get_naive_contexts(query: str, max_tokens: int, db_path: str, embed_model) -> list[str]:
    db_client = chromadb.PersistentClient(path=db_path)
    collections = db_client.list_collections()
    
    if not collections:
        print(f"\n[CRITICAL ERROR] The Naive database at {db_path} is EMPTY (Ghost DB).")
        return []
        
    collection_name = collections[0].name
    chroma_collection = db_client.get_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
    
    retriever = index.as_retriever(similarity_top_k=50) # Bufor do liczenia tokenów
    nodes = retriever.retrieve(query)
    return enforce_token_limit(nodes, max_tokens)

def get_raptor_forest_contexts(query: str, max_tokens: int, base_db_path: str, embed_model) -> list[str]:
    all_nodes = []
    
    if not os.path.exists(base_db_path):
        return []

    try:
        db_client = chromadb.PersistentClient(path=base_db_path)
        collections = db_client.list_collections()
        
        if not collections:
            return []

        for col in collections:
            chroma_collection = db_client.get_collection(col.name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
            
            retriever = index.as_retriever(similarity_top_k=30)
            nodes = retriever.retrieve(query)
            all_nodes.extend(nodes)
            
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Failed to read RAPTOR database: {e}")
        return []
        
    if not all_nodes:
        return []
        
    all_nodes.sort(key=lambda x: x.score if x.score else 0.0, reverse=True)
    return enforce_token_limit(all_nodes, max_tokens)

_LIGHTRAG_EMBEDDER = SentenceTransformer("BAAI/bge-m3")

async def huggingface_embedding_func(texts: list[str]) -> np.ndarray:
    return _LIGHTRAG_EMBEDDER.encode(texts, show_progress_bar=False)

async def lightrag_wcss_llm_func(prompt: str, system_prompt: str = None, history_messages: list = [], **kwargs) -> str:
    messages = []
    if system_prompt: messages.append({"role": "system", "content": system_prompt})
    if history_messages: messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    headers = {"Authorization": f"Bearer {WCSS_TOKEN}", "Content-Type": "application/json"}
    payload = {"model": MODEL_NAME, "messages": messages, "temperature": 0.1}
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        for attempt in range(3):
            try:
                response = await client.post(WCSS_URL, headers=headers, json=payload)
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                await asyncio.sleep(2)
    return ""

def get_lightrag_contexts(
    query: str,
    max_tokens: int,
    working_dir: str,
    mode: str = "hybrid",
    top_k: int = 60,
) -> list[str]:
    if not os.path.exists(working_dir):
        return []

    embedding_function = EmbeddingFunc(
        embedding_dim=1024, max_token_size=8192, func=huggingface_embedding_func
    )
    rag = LightRAG(
        working_dir=working_dir,
        llm_model_func=lightrag_wcss_llm_func,
        llm_model_name=MODEL_NAME,
        embedding_func=embedding_function,
    )

    # local mode has no global context — redistribute that budget to local+text
    if mode == "local":
        local_budget = max_tokens // 2
        global_budget = 0
        text_budget = max_tokens // 2
    elif mode == "global":
        local_budget = 0
        global_budget = max_tokens // 2
        text_budget = max_tokens // 2
    else:  # hybrid (and mix alias): 50% raw text, 25% entities, 25% relations
        text_budget = max_tokens // 2
        local_budget = max_tokens // 4
        global_budget = max_tokens // 4

    # lightrag-hku==1.0.0 does not support "mix" — use "hybrid" with mix budget
    query_mode = "hybrid" if mode == "mix" else mode
    param = QueryParam(
        mode=query_mode,
        only_need_context=True,
        top_k=top_k,
        max_token_for_text_unit=text_budget,
        max_token_for_global_context=global_budget,
        max_token_for_local_context=local_budget,
    )
    context_str = rag.query(query, param=param)
    return [context_str] if context_str and context_str.strip() else []

def get_graphrag_answer(query: str, workspace_dir: str, method: str = "local", max_tokens: int = 12000) -> tuple[str, list[str]]:
    """Run GraphRAG search. Returns (answer, [raw_output_as_context]).

    Writes max_tokens into the workspace settings.yaml under local_search / global_search
    before querying so the token budget matches --max_tokens from the CLI.
    """
    import subprocess
    import sys
    import yaml
    if not os.path.exists(workspace_dir):
        return "I do not know. (GraphRAG workspace not found)", []

    settings_path = os.path.join(workspace_dir, "settings.yaml")
    if os.path.exists(settings_path):
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = yaml.safe_load(f)
        search_key = "local_search" if method == "local" else "global_search"
        settings.setdefault(search_key, {})["max_tokens"] = max_tokens
        with open(settings_path, "w", encoding="utf-8") as f:
            yaml.dump(settings, f, default_flow_style=False, allow_unicode=True)

    try:
        result = subprocess.run(
            [sys.executable, "-m", "graphrag.query", "--root", workspace_dir, "--method", method, query],
            capture_output=True, text=True, timeout=300
        )
        raw_output = result.stdout.strip()
        answer = raw_output
        for prefix in ["SUCCESS: Local Search Response:", "SUCCESS: Global Search Response:"]:
            if prefix in raw_output:
                answer = raw_output[raw_output.index(prefix) + len(prefix):].strip()
                break
        if not answer:
            return "I do not know. (Empty GraphRAG response)", []
        return answer, [raw_output]
    except subprocess.TimeoutExpired:
        return "I do not know. (GraphRAG query timed out)", []
    except Exception as e:
        return f"I do not know. (GraphRAG error: {e})", []

def get_sirerag_contexts(query: str, max_tokens: int, raptor_db_path: str, sirerag_db_path: str, embed_model) -> list[str]:
    all_nodes = []

    if os.path.exists(raptor_db_path):
        db_client_si = chromadb.PersistentClient(path=raptor_db_path)
        for col in db_client_si.list_collections():
            chroma_collection = db_client_si.get_collection(col.name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
            nodes = index.as_retriever(similarity_top_k=30).retrieve(query)
            all_nodes.extend(nodes)

    if os.path.exists(sirerag_db_path):
        db_client_re = chromadb.PersistentClient(path=sirerag_db_path)
        for col in db_client_re.list_collections():
            chroma_collection = db_client_re.get_collection(col.name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
            nodes = index.as_retriever(similarity_top_k=30).retrieve(query)
            all_nodes.extend(nodes)

    if not all_nodes:
        return []

    unique_nodes = {}
    for node in all_nodes:
        if node.node_id not in unique_nodes:
            unique_nodes[node.node_id] = node
        else:
            if node.score and unique_nodes[node.node_id].score and node.score > unique_nodes[node.node_id].score:
                unique_nodes[node.node_id] = node

    sorted_nodes = sorted(list(unique_nodes.values()), key=lambda x: x.score if x.score else 0.0, reverse=True)
    return enforce_token_limit(sorted_nodes, max_tokens)

# ==========================================
# MAIN EXECUTION
# ==========================================
def setup_argparse():
    parser = argparse.ArgumentParser(description="Universal QA Evaluation Script (Token Budgeted)")
    parser.add_argument("--system", type=str, choices=["naive", "raptor", "lightrag", "sirerag", "graphrag"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--chunk_size", type=int, required=True)
    parser.add_argument("--max_tokens", type=int, default=12000, help="Strict token budget for retrieval context.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--index_limit", type=int, default=None)
    parser.add_argument("--graphrag_method", type=str, choices=["local", "global"], default="local",
                        help="GraphRAG query method (only used when --system graphrag)")
    parser.add_argument("--lightrag_mode", type=str, choices=["hybrid", "local", "global", "naive", "mix"], default="hybrid",
                        help="LightRAG retrieval mode (only used when --system lightrag)")
    parser.add_argument("--lightrag_top_k", type=int, default=40,
                        help="Number of entities/relations retrieved by LightRAG (top_k in QueryParam)")
    parser.add_argument("--queries_file", type=str, default=None,
                        help="Override queries filename (relative to data/processed/{dataset}/{split}/)")
    parser.add_argument("--index_suffix", type=str, default=None,
                        help="Suffix appended to the index directory name, e.g. '_v2'")
    return parser.parse_args()

def main():
    args = setup_argparse()
    
    # ------------------------------------------------------------------
    # WCZESNE PRINTY - Dają znać, że skrypt ruszył, zanim załaduje modele!
    # ------------------------------------------------------------------
    print("\n" + "="*60)
    print(f"🚀 URUCHAMIAM SKRYPT EWALUACJI RAG")
    print(f"System:       {args.system.upper()}")
    print(f"Zbiór:        {args.dataset} ({args.split})")
    print(f"Chunk size:   {args.chunk_size}")
    print(f"Limit tok:    {args.max_tokens}")
    print(f"Zapytania:    {'Wszystkie' if args.limit is None else args.limit}")
    print("="*60)
    print("\n⏳ Inicjalizacja bibliotek i ładowanie modelu embeddingu BGE-M3...")
    print("   (Jeśli uruchamiasz to po raz pierwszy w tej sesji, może to zająć kilkadziesiąt sekund. Proszę czekać...)\n")
    # ------------------------------------------------------------------

    if args.queries_file:
        queries_path = Path(f"data/processed/{args.dataset}/{args.split}/{args.queries_file}")
    elif args.dataset == "literaryqa":
        queries_path = Path(f"data/processed/{args.dataset}/{args.split}/queries_1391natural_stratified.jsonl")
    elif args.dataset == "2wiki":
        queries_path = Path(f"data/processed/{args.dataset}/{args.split}/queries_400_stratified.jsonl")
    else:
        queries_path = Path(f"data/processed/{args.dataset}/{args.split}/queries.jsonl")
    idx_limit_str = f"_limit{args.index_limit}" if args.index_limit else ""
    idx_suffix = args.index_suffix or ""

    if args.system == "naive":
        db_path = f"./data/indexes/naive_rag_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db{idx_suffix}"
    elif args.system == "raptor":
        db_path = f"./data/indexes/raptor_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db{idx_suffix}"
    elif args.system == "lightrag":
        db_path = f"./data/indexes/lightrag_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db{idx_suffix}"
    elif args.system == "sirerag":
        db_path = f"./data/indexes/sirerag_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db{idx_suffix}"
    elif args.system == "graphrag":
        db_path = f"./data/indexes/graphrag_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_workspace{idx_suffix}"

    output_dir = Path(f"results/generation/{args.dataset}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    limit_suffix = f"_limit{args.limit}" if args.limit else ""
    if args.system == "graphrag":
        method_suffix = f"_{args.graphrag_method}"
    elif args.system == "lightrag" and args.lightrag_mode != "hybrid":
        method_suffix = f"_{args.lightrag_mode}"
    else:
        method_suffix = ""
    output_filepath = output_dir / f"{args.system}{method_suffix}_answers_{args.dataset}_{args.split}_{args.chunk_size}_tokens{args.max_tokens}{limit_suffix}{idx_suffix}.json"

    with open(queries_path, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        queries = queries[:args.limit]

    # TO TUTAJ PYTHON CZEKA:
    embed_model = None
    if args.system in ["naive", "raptor", "sirerag"]:
        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    generator = WCSSGenerator()

    system_prompt = (
        "You are an expert Question-Answering system. "
        "Your task is to answer the user's question based EXCLUSIVELY on the provided context fragments. "
        "If the answer cannot be found in the context, state 'I do not know'."
    )

    results = []
    print(f"✅ Baza załadowana. Szukam indeksów w: {db_path}")

    if not os.path.exists(db_path):
        print(f"\n[CRITICAL ERROR] Katalog z bazą {db_path} NIE ISTNIEJE!")
        return

    checkpoint_path = output_dir / f"{args.system}{method_suffix}_answers_{args.dataset}_{args.split}_{args.chunk_size}_tokens{args.max_tokens}{limit_suffix}{idx_suffix}_checkpoint.jsonl"
    processed_ids = set()
    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    entry = json.loads(line)
                    results.append(entry)
                    processed_ids.add(entry["query_id"])
        print(f"[RESUME] Wczytano {len(processed_ids)} wyników z checkpointu: {checkpoint_path}")

    checkpoint_file = open(checkpoint_path, "a", encoding="utf-8")

    for q in tqdm(queries, desc="Przetwarzanie pytań"):
        q_id = q.get("_id", str(q.get("id", "unknown_id")))
        q_text = q.get("contents") or q.get("question") or q.get("query") or "NOT_FOUND"

        if q_text == "NOT_FOUND":
            continue

        if q_id in processed_ids:
            continue

        if args.system == "graphrag":
            try:
                answer, contexts = get_graphrag_answer(q_text, db_path, method=args.graphrag_method, max_tokens=args.max_tokens)
            except Exception as e:
                print(f"\n[ERROR] GraphRAG query failed for {q_id}: {e}")
                answer = "I do not know. (GraphRAG error)"
                contexts = []
            tokens_used = args.max_tokens  # context budget set in settings.yaml
        else:
            try:
                if args.system == "naive":
                    contexts = get_naive_contexts(q_text, args.max_tokens, db_path, embed_model)
                elif args.system == "raptor":
                    contexts = get_raptor_forest_contexts(q_text, args.max_tokens, db_path, embed_model)
                elif args.system == "lightrag":
                    contexts = get_lightrag_contexts(q_text, args.max_tokens, db_path,
                                                     mode=args.lightrag_mode,
                                                     top_k=args.lightrag_top_k)
                elif args.system == "sirerag":
                    raptor_db_path = f"./data/indexes/raptor_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db"
                    contexts = get_sirerag_contexts(q_text, args.max_tokens, raptor_db_path, db_path, embed_model)
            except Exception as e:
                print(f"\n[ERROR] Błąd wyszukiwania dla {q_id}: {e}")
                contexts = []

            if not contexts:
                answer = "I do not know. (No context retrieved)"
                tokens_used = 0
            else:
                joined_context = "\n\n---\n\n".join(contexts)
                user_prompt = f"Context:\n{joined_context}\n\nQuestion: {q_text}\nAnswer:"
                answer = generator.generate_answer(system_prompt, user_prompt)
                tokens_used = count_tokens(joined_context)

        # --- EXTRACT GOLDEN ANSWER ---
        golden_answer = "NOT_FOUND"
        meta = q.get("metadata", {})

        if "reference_answers" in meta:
            refs = meta["reference_answers"]
            ans_list = [r.get("response_text") for r in refs if r.get("response_text")]
            if ans_list:
                golden_answer = " | ".join(ans_list)

        if golden_answer == "NOT_FOUND":
            for key in ["extractive_span_text_answer", "free_text_answer", "answer", "gold_answer", "expected_answer"]:
                if meta.get(key):
                    val = meta[key]
                    golden_answer = str(val) if not isinstance(val, list) else " | ".join(map(str, val))
                    break

        if golden_answer == "NOT_FOUND" and "answers" in q:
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
                golden_answer = " | ".join(q_ans_list)

        entry = {
            "query_id": q_id,
            "query_text": q_text,
            "golden_answer": golden_answer,
            "predicted_answer": answer,
            "retrieved_tokens": tokens_used,
            "retrieved_contexts": contexts
        }
        results.append(entry)
        checkpoint_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        checkpoint_file.flush()

    checkpoint_file.close()

    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    checkpoint_path.unlink(missing_ok=True)
    print(f"\n[SUCCESS] Wyniki zapisano pomyślnie do: {output_filepath}")

if __name__ == "__main__":
    main()