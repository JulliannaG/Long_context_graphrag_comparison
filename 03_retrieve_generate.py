import os
import json
import argparse
import asyncio
import requests
import httpx
import chromadb
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# LightRAG imports
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer

# ==========================================
# GLOBAL CONFIGURATION
# ==========================================
WCSS_TOKEN = os.getenv("WCSS_API_TOKEN")
WCSS_URL = "https://services.clarin-pl.eu/api/v1/oapi/chat/completions"
MODEL_NAME = "llama3.3"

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
        
        try:
            response = requests.post(WCSS_URL, headers=headers, json=payload, timeout=300.0)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"\n[ERROR] WCSS API Generation failed: {e}")
            return "ERROR_GENERATING_ANSWER"

# ==========================================
# RETRIEVAL HANDLERS
# ==========================================
def get_naive_contexts(query: str, top_k: int, db_path: str, embed_model) -> list[str]:
    db_client = chromadb.PersistentClient(path=db_path)
    collections = db_client.list_collections()
    
    if not collections:
        print(f"\n[CRITICAL ERROR] The Naive database at {db_path} is EMPTY (Ghost DB).")
        return []
        
    collection_name = collections[0].name
    chroma_collection = db_client.get_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
    
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)
    return [node.text for node in nodes]

def get_raptor_forest_contexts(query: str, top_k: int, base_db_path: str, embed_model) -> list[str]:
    """Federated Search: Retrieves from multiple collections inside a single RAPTOR DB."""
    all_nodes = []
    
    if not os.path.exists(base_db_path):
        print(f"\n[CRITICAL ERROR] RAPTOR DB path does not exist: {base_db_path}")
        return []

    try:
        db_client = chromadb.PersistentClient(path=base_db_path)
        collections = db_client.list_collections()
        
        if not collections:
            print(f"\n[CRITICAL ERROR] No collections found inside RAPTOR DB: {base_db_path}")
            return []

        for col in collections:
            chroma_collection = db_client.get_collection(col.name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
            
            retriever = index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(query)
            all_nodes.extend(nodes)
            
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Failed to read RAPTOR database: {e}")
        return []
        
    if not all_nodes:
        return []
        
    all_nodes.sort(key=lambda x: x.score if x.score else 0.0, reverse=True)
    global_top_nodes = all_nodes[:top_k]
    return [node.text for node in global_top_nodes]

async def huggingface_embedding_func(texts: list[str]) -> np.ndarray:
    embedder = SentenceTransformer("BAAI/bge-m3")
    return embedder.encode(texts, show_progress_bar=False)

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

def get_lightrag_contexts(query: str, working_dir: str) -> list[str]:
    if not os.path.exists(working_dir):
        print(f"\n[CRITICAL ERROR] LightRAG folder does not exist: {working_dir}")
        return []
        
    embedding_function = EmbeddingFunc(
        embedding_dim=1024, max_token_size=8192, func=huggingface_embedding_func
    )
    rag = LightRAG(
        working_dir=working_dir,
        llm_model_func=lightrag_wcss_llm_func, 
        llm_model_name=MODEL_NAME,
        embedding_func=embedding_function
    )
    
    context_str = rag.query(query, param=QueryParam(mode="hybrid", only_need_context=True))
    return [context_str] if context_str and context_str.strip() else []

def get_sirerag_contexts(query: str, top_k: int, raptor_db_path: str, sirerag_db_path: str, embed_model) -> list[str]:
    """Dual-Tree Retrieval: Pobiera kontekst z bazy Similarity (RAPTOR) oraz Relatedness (SiReRAG)."""
    all_nodes = []

    if os.path.exists(raptor_db_path):
        db_client_si = chromadb.PersistentClient(path=raptor_db_path)
        for col in db_client_si.list_collections():
            chroma_collection = db_client_si.get_collection(col.name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
            nodes = index.as_retriever(similarity_top_k=top_k).retrieve(query)
            all_nodes.extend(nodes)
    else:
        print(f"\n[WARNING] Raptor DB (Si) not found: {raptor_db_path}")

    if os.path.exists(sirerag_db_path):
        db_client_re = chromadb.PersistentClient(path=sirerag_db_path)
        for col in db_client_re.list_collections():
            chroma_collection = db_client_re.get_collection(col.name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
            nodes = index.as_retriever(similarity_top_k=top_k).retrieve(query)
            all_nodes.extend(nodes)
    else:
        print(f"\n[WARNING] SiReRAG DB (Re) not found: {sirerag_db_path}")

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
    global_top_nodes = sorted_nodes[:top_k]
    
    return [node.text for node in global_top_nodes]

# ==========================================
# MAIN EXECUTION
# ==========================================
def setup_argparse():
    parser = argparse.ArgumentParser(description="Universal QA Evaluation Script")
    parser.add_argument("--system", type=str, choices=["naive", "raptor", "lightrag", "sirerag"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--chunk_size", type=int, required=True)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--index_limit", type=int, default=None)
    return parser.parse_args()

def main():
    args = setup_argparse()
    
    queries_path = Path(f"data/processed/{args.dataset}/{args.split}/queries.jsonl")
    idx_limit_str = f"_limit{args.index_limit}" if args.index_limit else ""
    
    if args.system == "naive":
        db_path = f"./data/indexes/naive_rag_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db"
    elif args.system == "raptor":
        db_path = f"./data/indexes/raptor_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db"
    elif args.system == "lightrag":
        db_path = f"./data/indexes/lightrag_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db"
    elif args.system == "sirerag":
        db_path = f"./data/indexes/sirerag_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db"
    
    output_dir = Path(f"results/generation/{args.dataset}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    limit_suffix = f"_limit{args.limit}" if args.limit else ""
    output_filepath = output_dir / f"{args.system}_answers_{args.dataset}_{args.split}_{args.chunk_size}_top{args.top_k}{limit_suffix}.json"

    with open(queries_path, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        queries = queries[:args.limit]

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
    print(f"\n[EVALUATION] System: {args.system.upper()} | Dataset: {args.dataset} | Chunk: {args.chunk_size}")
    print(f"             Looking for DB at: {db_path}")
    
    if not os.path.exists(db_path):
        print(f"\n[CRITICAL ERROR] The directory {db_path} DOES NOT EXIST!")
        print("Please make sure you generated the database with the exact same --chunk_size and --limit parameters.")
    
    for q in tqdm(queries, desc="Processing Queries"):
        q_id = q.get("_id", str(q.get("id", "unknown_id")))
        
        # === CZYSTE ZAPYTANIE (BEZ KOTWIC) ===
        q_text = q.get("contents") or q.get("question") or q.get("query") or "NOT_FOUND"
        
        if q_text == "NOT_FOUND": 
            continue
        # ====================================

        try:
            if args.system == "naive":
                contexts = get_naive_contexts(q_text, args.top_k, db_path, embed_model)
            elif args.system == "raptor":
                contexts = get_raptor_forest_contexts(q_text, args.top_k, db_path, embed_model)
            elif args.system == "lightrag":
                contexts = get_lightrag_contexts(q_text, db_path)
            elif args.system == "sirerag":
                raptor_db_path = f"./data/indexes/raptor_{args.dataset}_{args.split}_{args.chunk_size}{idx_limit_str}_db"
                contexts = get_sirerag_contexts(q_text, args.top_k, raptor_db_path, db_path, embed_model)
        except Exception as e:
            print(f"\n[ERROR] Retrieval failed for {q_id}: {e}")
            contexts = []

        if not contexts:
            answer = "I do not know. (No context retrieved)"
        else:
            joined_context = "\n\n---\n\n".join(contexts)
            user_prompt = f"Context:\n{joined_context}\n\nQuestion: {q_text}\nAnswer:"
            answer = generator.generate_answer(system_prompt, user_prompt)

        # --- EXTRACT GOLDEN ANSWER ---
        golden_answer = "NOT_FOUND"
        meta = q.get("metadata", {})

        # 1. Logic for SQuALITY (list of reference answers)
        if "reference_answers" in meta:
            refs = meta["reference_answers"]
            ans_list = [r.get("response_text") for r in refs if r.get("response_text")]
            if ans_list:
                golden_answer = " | ".join(ans_list)

        # 2. Logic for standard pre-processed formats
        if golden_answer == "NOT_FOUND":
            for key in ["extractive_span_text_answer", "free_text_answer", "answer", "gold_answer", "expected_answer"]:
                if meta.get(key):
                    val = meta[key]
                    golden_answer = str(val) if not isinstance(val, list) else " | ".join(map(str, val))
                    break

        # 3. Logic for native QASPER format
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
            
            q_ans_list = list(set([x for x in q_ans_list if x]))
            if q_ans_list:
                golden_answer = " | ".join(q_ans_list)

        results.append({
            "query_id": q_id,
            "query_text": q_text,
            "golden_answer": golden_answer,
            "predicted_answer": answer,
            "retrieved_contexts": contexts 
        })

    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n[SUCCESS] Saved results to: {output_filepath}")

if __name__ == "__main__":
    main()