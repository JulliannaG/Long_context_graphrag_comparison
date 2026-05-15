import sys
import os
import json
import argparse
import chromadb
import requests
import time
import hashlib
from pathlib import Path
from typing import Optional, Any
import asyncio
import httpx
from tqdm import tqdm
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- LLAMA INDEX IMPORTS ---
from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback

# --- HARD LOCAL HACK ---
sys.path.insert(0, os.path.abspath("raptor_pack"))

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from raptor_pack.llama_index.packs.raptor.base import RaptorPack
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# ==========================================
# CUSTOM WCSS WRAPPER (ASYNC SAFE)
# ==========================================
GLOBAL_ASYNC_STATE = {"wcss_lock": None}

class WCSSLLM(CustomLLM):
    api_url: str
    api_token: str
    model_name: str
    cache_path: str = "data/cache/llm_cache.json"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=131000, num_output=4096, model_name=self.model_name)

    def _get_cache(self):
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_to_cache(self, prompt, response):
        cache = self._get_cache()
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        cache[prompt_hash] = response
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)

    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        cache = self._get_cache()
        if prompt_hash in cache:
            return CompletionResponse(text=cache[prompt_hash])

        url = f"{self.api_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
        payload = {"model": self.model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1}
        
        for attempt in range(4):
            try:
                time.sleep(0.1) 
                response = requests.post(url, headers=headers, json=payload, timeout=600.0)
                if response.status_code == 429:
                    time.sleep(4.0)
                    continue
                response.raise_for_status()
                json_data = response.json()
                if json_data and "choices" in json_data and json_data["choices"]:
                    result_text = json_data["choices"][0]["message"]["content"].strip()
                    if result_text: 
                        self._save_to_cache(prompt, result_text)
                        return CompletionResponse(text=result_text)
            except Exception:
                time.sleep(4.0)
        return CompletionResponse(text=prompt)

    @llm_completion_callback()
    async def acomplete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        cache = self._get_cache()
        if prompt_hash in cache:
            return CompletionResponse(text=cache[prompt_hash])

        url = f"{self.api_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
        payload = {"model": self.model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1}
        
        if GLOBAL_ASYNC_STATE["wcss_lock"] is None:
            GLOBAL_ASYNC_STATE["wcss_lock"] = asyncio.Lock()

        async with GLOBAL_ASYNC_STATE["wcss_lock"]:
            await asyncio.sleep(2.0) 
            for attempt in range(4):
                try:
                    async with httpx.AsyncClient(timeout=600.0) as client:
                        response = await client.post(url, headers=headers, json=payload)
                        if response.status_code == 429:
                            await asyncio.sleep(5.0)
                            continue 
                        response.raise_for_status()
                        json_data = response.json() if response.text else None
                        if json_data and "choices" in json_data and json_data["choices"]:
                            result_text = json_data["choices"][0]["message"]["content"].strip()
                            if result_text: 
                                self._save_to_cache(prompt, result_text)
                                return CompletionResponse(text=result_text)
                except Exception:
                    await asyncio.sleep(5.0)
            return CompletionResponse(text=prompt)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, **kwargs: Any):
        response = self.complete(prompt, **kwargs)
        yield CompletionResponse(text=response.text, delta=response.text)

    @llm_completion_callback()
    async def astream_complete(self, prompt: str, **kwargs: Any):
        response = await self.acomplete(prompt, **kwargs)
        yield CompletionResponse(text=response.text, delta=response.text)

# ==========================================
# MAIN LOGIC
# ==========================================
def setup_argparse():
    parser = argparse.ArgumentParser(description="Universal RAPTOR Indexer")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk_size", type=int, default=200)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--global_tree", action="store_true", help="Build one massive tree instead of isolating by document.")
    return parser.parse_args()

def load_processed_documents(filepath: Path, limit: Optional[int]):
    documents = []
    with open(filepath, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            data = json.loads(line)
            text_content = data.get("contents", data.get("text", data.get("content", "")))
            doc = Document(text=text_content, metadata={"doc_id": data.get("id", f"doc_{idx}")})
            documents.append(doc)
    return documents

def main():
    args = setup_argparse()
    
    if args.dataset.lower() == "2wiki":
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/corpus_400_filtered.jsonl")
    elif args.dataset.lower() == "literaryqa":
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/corpus_51docs_stratified.jsonl")
    else:
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/documents.jsonl")

    limit_str = f"_limit{args.limit}" if args.limit else ""
    db_path = f"./data/indexes/raptor_{args.dataset}_{args.split}_{args.chunk_size}{limit_str}_db"
    
    cache_file = f"data/cache/llm_cache_{args.dataset}_raptor_{args.chunk_size}_limit{args.limit}.json"
    
    if not docs_path.exists():
        print(f"[ERROR] Data not found: {docs_path}"); return

    docs = load_processed_documents(docs_path, args.limit)
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", 
                                       #device="cpu", 
                                       #embed_batch_size=2
                                       )
    
    wcss_url = "https://services.clarin-pl.eu/api/v1/oapi"
    wcss_token = os.getenv("WCSS_API_TOKEN")

    llm = WCSSLLM(api_url=wcss_url, api_token=wcss_token, model_name="llama3.3", cache_path=cache_file)
    db_client = chromadb.PersistentClient(path=db_path)
    chunker = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.overlap)
    
    start_time = time.perf_counter()
    global_docs = [] # Bucket for global mode

    for doc in tqdm(docs, desc="Processing Documents"):
        raw_doc_id = doc.metadata.get("doc_id", "unknown")
        safe_doc_id = "".join([c if c.isalnum() else "_" for c in raw_doc_id])
        
        if args.global_tree:
            global_docs.append(doc)
        else:
            # ==========================================
            # ISOLATED MODE Z NAPRAWIONYM "SMART CHECK"
            # ==========================================
            collection_name = f"tree_{safe_doc_id}"
            existing_collections = [c.name for c in db_client.list_collections()]
            
            if collection_name in existing_collections:
                # Sprawdzamy, czy kolekcja nie jest wydmuszką
                existing_col = db_client.get_collection(collection_name)
                if existing_col.count() > 0:
                    continue  # Pełen sukces, kolekcja ma wektory, bezpiecznie pomijamy!
                else:
                    # Kolekcja jest pusta (skrypt wywalił się po jej utworzeniu)
                    print(f"\n      [INFO] Wykryto pustą kolekcję {collection_name}. Usuwam i ponawiam...")
                    db_client.delete_collection(collection_name)
            
            # Tworzymy na nowo (lub po raz pierwszy)
            chroma_collection = db_client.create_collection(collection_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            try:
                RaptorPack([doc], llm=llm, embed_model=embed_model, vector_store=vector_store, transformations=[chunker])
            except Exception as e:
                print(f"\n      [ERROR] RAPTOR failure for {raw_doc_id}: {e}")

    # ==========================================
    # GLOBAL MODE Z LOGIKĄ WZNAWIANIA PRACY
    # ==========================================
    if args.global_tree and global_docs:
        print(f"\n[RAPTOR] Building/Updating ONE massive global tree...")
        collection_name = "global_tree"
        
        chroma_collection = db_client.get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        existing_data = chroma_collection.get(include=["metadatas"])
        processed_doc_ids = set()
        if existing_data and existing_data["metadatas"]:
            for meta in existing_data["metadatas"]:
                if meta and "doc_id" in meta:
                    processed_doc_ids.add(meta["doc_id"])
                    
        docs_to_process = [d for d in global_docs if d.metadata.get("doc_id") not in processed_doc_ids]
        
        print(f"Total docs: {len(global_docs)} | Already processed: {len(processed_doc_ids)} | Left to process: {len(docs_to_process)}")
        
        if len(docs_to_process) == 0:
            print("[INFO] All documents are already in the global_tree. Skipping.")
        else:
            try:
                if len(processed_doc_ids) == 0:
                    RaptorPack(docs_to_process, llm=llm, embed_model=embed_model, vector_store=vector_store, transformations=[chunker])
                else:
                    pack = RaptorPack([], llm=llm, embed_model=embed_model, vector_store=vector_store, transformations=[chunker])
                    for doc in tqdm(docs_to_process, desc="Inserting remaining docs to global tree"):
                        pack.insert(doc)
            except Exception as e:
                print(f"      [ERROR] Global RAPTOR failure: {e}")

    build_duration = time.perf_counter() - start_time
    
    # --- SAVE METADATA (index_info.json) ---
    metadata = {
        "dataset": args.dataset,
        "split": args.split,
        "limit": args.limit,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "global_tree": args.global_tree,
        "build_time_seconds": build_duration,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    os.makedirs(db_path, exist_ok=True)
    log_file = Path(db_path) / "index_info.json"
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\n[INFO] Index statistics saved to: {log_file}")
    print(f"[SUCCESS] Completed in {build_duration:.2f} seconds!")

if __name__ == "__main__":
    main()