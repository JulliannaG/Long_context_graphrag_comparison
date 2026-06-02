import os
import json
import argparse
import asyncio
import numpy as np
import httpx
import time
from pathlib import Path
from typing import Optional

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ==========================================
# WCSS LLM WRAPPER FOR LIGHTRAG (PARALLEL)
# ==========================================
WCSS_TOKEN = os.getenv("WCSS_API_TOKEN")
WCSS_URL = "https://services.clarin-pl.eu/api/v1/oapi/chat/completions"
MODEL_NAME = "llama3.3"

# Concurrency Control: Allow 4 parallel requests to WCSS
MAX_PARALLEL_REQUESTS = 4
GLOBAL_ASYNC_STATE = {
    "wcss_semaphore": asyncio.Semaphore(MAX_PARALLEL_REQUESTS)
}

async def wcss_llm_model_func(prompt: str, system_prompt: str = None, history_messages: list = [], **kwargs) -> str:
    """Parallelized WCSS API wrapper using Semaphores."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    headers = {
        "Authorization": f"Bearer {WCSS_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME, 
        "messages": messages,
        "temperature": 0.1,
    }
    
    # Enter the semaphore slot
    async with GLOBAL_ASYNC_STATE["wcss_semaphore"]:
        # Small delay to avoid identical start times for parallel tasks (burst protection)
        await asyncio.sleep(0.5) 
        
        for attempt in range(50):
            try:
                # Using a 300s timeout per request in parallel mode
                async with httpx.AsyncClient(timeout=300.0) as client:
                    response = await client.post(WCSS_URL, headers=headers, json=payload)
                    
                    if response.status_code == 429:
                        print(f"      [⏳ HTTP 429] Rate limit hit. Backing off for 15s...")
                        await asyncio.sleep(15.0)
                        continue
                        
                    response.raise_for_status()
                    
                    try:
                        json_data = response.json()
                    except json.JSONDecodeError:
                        json_data = None
                        
                    if json_data and "choices" in json_data and json_data["choices"]:
                        return json_data["choices"][0]["message"]["content"].strip()
            
            except Exception as e:
                print(f"      [⚠️ WCSS Retry] Connection issue (attempt {attempt+1}/16): {e}")
                await asyncio.sleep(5.0)
                
        print("\n[ERROR] WCSS API failed after maximum retries.")
        return ""

# ==========================================
# EMBEDDING WRAPPER FOR LIGHTRAG
# ==========================================
# Initialize local model (BGE-M3)
embedder = SentenceTransformer("BAAI/bge-m3")

async def huggingface_embedding_func(texts: list[str]) -> np.ndarray:
    """Local embedding generation using HuggingFace BGE-M3."""
    return embedder.encode(texts, show_progress_bar=False)

# ==========================================
# DATA LOADING & CLI
# ==========================================
def setup_argparse():
    parser = argparse.ArgumentParser(description="Universal LightRAG Indexer (High-Speed Mode)")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)
    # CHANGED DEFAULTS BASED ON LIGHTRAG PAPER (Sec 4.1)
    parser.add_argument("--chunk_size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--corpus_file", type=str, default=None,
                        help="Override corpus filename (relative to data/processed/{dataset}/{split}/)")
    parser.add_argument("--index_suffix", type=str, default="",
                        help="Suffix appended to the index directory name, e.g. '_v2'")
    return parser.parse_args()

def load_processed_texts(filepath: Path, limit: Optional[int], chunk_size: int, overlap: int) -> list[str]:
    """Loads text from processed JSONL files and chunks it using LlamaIndex SentenceSplitter."""
    raw_documents = []
    
    with open(filepath, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            data = json.loads(line)
            text_content = data.get("contents", data.get("text", ""))
            
            if text_content.strip():
                raw_documents.append(Document(text=text_content))
                
    if not raw_documents:
        return []

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    
    print(f"      [Chunking] Applying SentenceSplitter (chunk_size={chunk_size}, overlap={overlap})...")
    nodes = splitter.get_nodes_from_documents(raw_documents)
    
    chunked_texts = [node.get_content() for node in nodes]
    print(f"      [Chunking] Result: {len(raw_documents)} docs split into {len(chunked_texts)} intelligent chunks.")
    
    return chunked_texts

# ==========================================
# MAIN EXECUTION
# ==========================================
def main():
    args = setup_argparse()
    
    if args.corpus_file:
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/{args.corpus_file}")
    elif args.dataset.lower() == "2wiki":
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/corpus_400_filtered.jsonl")
    elif args.dataset.lower() == "literaryqa":
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/corpus_51docs_stratified.jsonl")
    else:
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/documents.jsonl")

    limit_str = f"_limit{args.limit}" if args.limit else ""
    working_dir = f"./data/indexes/lightrag_{args.dataset}_{args.split}_{args.chunk_size}{limit_str}_db{args.index_suffix}"
    
    if not docs_path.exists():
        print(f"[ERROR] Source file not found: {docs_path}")
        return

    print(f"[1/4] Loading {args.dataset.upper()} documents...")
    # UPDATED: Passing chunk_size and overlap to the loader
    texts = load_processed_texts(docs_path, args.limit, args.chunk_size, args.overlap)
    print(f"      Loaded {len(texts)} chunks for LightRAG processing.")

    print(f"[2/4] Initializing LightRAG (Speed Optimized: Chunk={args.chunk_size}, Gleaning=0, Workers={MAX_PARALLEL_REQUESTS})...")
    
    embedding_function = EmbeddingFunc(
        embedding_dim=1024,
        max_token_size=8192,
        func=huggingface_embedding_func
    )

    os.makedirs(working_dir, exist_ok=True)
    rag = LightRAG(
        working_dir=working_dir,
        llm_model_func=wcss_llm_model_func,
        llm_model_name=MODEL_NAME,
        llm_model_max_async=MAX_PARALLEL_REQUESTS, # Synchronized with semaphore
        llm_model_max_token_size=8192,
        # We pass 8192 here because the text is ALREADY chunked properly by LlamaIndex. 
        # LightRAG won't split it further if it's under this limit.
        chunk_token_size=8192, 
        chunk_overlap_token_size=0, 
        embedding_func=embedding_function,
        # --- ENGINEERING OPTIMIZATION ---
        # Disables iterative checking to massively speed up graph building
        entity_extract_max_gleaning=0 
    )

    print(f"[3/4] Building Knowledge Graph (Parallel Extraction) in: {working_dir}...")
    start_time = time.perf_counter()
    
    # INŻYNIERSKI BATCHING: Zapis na dysk co 500 chunków
    BATCH_SIZE = 500
    total_chunks = len(texts)
    
    for i in range(0, total_chunks, BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        current_batch_num = (i // BATCH_SIZE) + 1
        total_batches = (total_chunks + BATCH_SIZE - 1) // BATCH_SIZE
        
        print(f"\n      >>> [BATCH {current_batch_num}/{total_batches}] Processing chunks {i} to {min(i+BATCH_SIZE, total_chunks)}...")
        
        try:
            rag.insert(batch)
            print(f"      <<< [SAVE] Batch {current_batch_num} completed. Progress saved safely to disk!")
        except Exception as e:
            print(f"\n      [ERROR] Pipeline failure at batch {current_batch_num}: {e}")
            print(f"      [INFO] Previous batches are saved. Skipping this batch and continuing...")
            continue
        
    end_time = time.perf_counter()
    duration = end_time - start_time
    print(f"\n[4/4] Completed! Total Build Time: {duration:.2f} seconds.")
    
    # Save indexing metadata
    metadata = {
        "dataset": args.dataset,
        "split": args.split,
        "limit": args.limit,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "parallel_workers": MAX_PARALLEL_REQUESTS,
        "gleaning": 0,
        "build_time_seconds": duration,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(os.path.join(working_dir, "index_info.json"), "w") as f:
        json.dump(metadata, f, indent=4)

if __name__ == "__main__":
    import asyncio
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()