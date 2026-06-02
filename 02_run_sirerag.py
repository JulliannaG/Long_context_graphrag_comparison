import sys
import os
import json
import argparse
import chromadb
import requests
import time
import hashlib
import asyncio
import httpx
from pathlib import Path
from typing import Optional, Any
from tqdm import tqdm

from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.abspath("raptor_pack"))
from raptor_pack.llama_index.packs.raptor.base import RaptorPack

# --- CONFIGURATION ---
WCSS_TOKEN = os.getenv("WCSS_API_TOKEN")
WCSS_URL = "https://services.clarin-pl.eu/api/v1/oapi"
MODEL_NAME = "llama3.3"

# --- IN-MEMORY LLM CACHE ---
# Loaded once at first use, flushed to disk every _FLUSH_EVERY writes and at end of run.
_CACHE_PATH = "data/cache/llm_cache_sirerag.json"
_FLUSH_EVERY = 10
_cache: dict = {}
_cache_loaded: bool = False
_cache_dirty: int = 0


def _ensure_cache_loaded() -> None:
    global _cache, _cache_loaded
    if not _cache_loaded:
        if os.path.exists(_CACHE_PATH):
            try:
                with open(_CACHE_PATH, "r", encoding="utf-8") as f:
                    _cache = json.load(f)
            except Exception:
                _cache = {}
        _cache_loaded = True


def _cache_get(prompt_hash: str) -> Optional[str]:
    _ensure_cache_loaded()
    return _cache.get(prompt_hash)


def _cache_set(prompt_hash: str, response: str) -> None:
    global _cache_dirty
    _cache[prompt_hash] = response
    _cache_dirty += 1
    if _cache_dirty >= _FLUSH_EVERY:
        _flush_cache()


def _flush_cache() -> None:
    global _cache_dirty
    if _cache_dirty == 0:
        return
    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
    with open(_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False, indent=2)
    _cache_dirty = 0


# --- SHARED ASYNC PRIMITIVES ---
_wcss_lock: Optional[asyncio.Lock] = None
_http_client: Optional[httpx.AsyncClient] = None


def _get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(timeout=600.0)
    return _http_client


class WCSSLLM(CustomLLM):
    api_url: str = WCSS_URL
    api_token: str = WCSS_TOKEN
    model_name: str = MODEL_NAME

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=131000, num_output=4096, model_name=self.model_name)

    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        cached = _cache_get(prompt_hash)
        if cached:
            return CompletionResponse(text=cached)

        headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
        payload = {"model": self.model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1}

        for attempt in range(4):
            try:
                response = requests.post(
                    f"{self.api_url.rstrip('/')}/chat/completions",
                    headers=headers, json=payload, timeout=600.0,
                )
                if response.status_code == 429:
                    time.sleep(4.0)
                    continue
                response.raise_for_status()
                json_data = response.json()
                if json_data and "choices" in json_data and json_data["choices"]:
                    res = json_data["choices"][0]["message"]["content"].strip()
                    if res:
                        _cache_set(prompt_hash, res)
                        return CompletionResponse(text=res)
            except Exception:
                time.sleep(4.0)
        return CompletionResponse(text=prompt)

    @llm_completion_callback()
    async def acomplete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        global _wcss_lock
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        cached = _cache_get(prompt_hash)
        if cached:
            return CompletionResponse(text=cached)

        headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
        payload = {"model": self.model_name, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1}

        if _wcss_lock is None:
            _wcss_lock = asyncio.Lock()

        async with _wcss_lock:
            for attempt in range(4):
                try:
                    response = await _get_http_client().post(
                        f"{self.api_url.rstrip('/')}/chat/completions",
                        headers=headers, json=payload,
                    )
                    if response.status_code == 429:
                        await asyncio.sleep(5.0)
                        continue
                    response.raise_for_status()
                    json_data = response.json() if response.text else None
                    if json_data and "choices" in json_data and json_data["choices"]:
                        res = json_data["choices"][0]["message"]["content"].strip()
                        if res:
                            _cache_set(prompt_hash, res)
                            return CompletionResponse(text=res)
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


# --- HELPER FUNCTIONS ---
def extract_json_from_text(text: str) -> dict:
    try:
        start = text.find('{'); end = text.rfind('}') + 1
        if start != -1 and end != 0:
            return json.loads(text[start:end])
    except Exception:
        pass
    return {}


def call_wcss_sync(prompt: str) -> str:
    prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
    cached = _cache_get(prompt_hash)
    if cached:
        return cached

    headers = {"Authorization": f"Bearer {WCSS_TOKEN}", "Content-Type": "application/json"}
    payload = {"model": MODEL_NAME, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1}
    for attempt in range(16):
        try:
            response = requests.post(
                f"{WCSS_URL}/chat/completions", headers=headers, json=payload, timeout=120.0
            )
            if response.status_code == 429:
                time.sleep(4.0)
                continue
            response.raise_for_status()
            result = response.json()["choices"][0]["message"]["content"].strip()
            _cache_set(prompt_hash, result)
            return result
        except Exception:
            time.sleep(2.0)
    return ""


def process_document_true_sirerag(doc_text: str, chunk_size: int, overlap: int) -> dict:
    chunker = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    nodes = chunker.get_nodes_from_documents([Document(text=doc_text)])
    chunks = [node.get_content() for node in nodes]

    global_propositions = {}
    prev_chunk_text = ""

    for i, current_chunk in enumerate(chunks):
        print(f"        -> Chunk {i+1}/{len(chunks)}")

        prev_text_str = prev_chunk_text if prev_chunk_text else "None."
        prompt_1 = f"Rewrite paragraph by resolving coreferences. Previous: {prev_text_str}\nParagraph: {current_chunk}"
        rewritten_chunk = call_wcss_sync(prompt_1) or current_chunk

        prompt_2 = f"Extract named entities in JSON format from: {rewritten_chunk}"
        entities_json = extract_json_from_text(call_wcss_sync(prompt_2))

        entity_names = [v["name"] for v in entities_json.values() if isinstance(v, dict) and "name" in v]
        if not entity_names:
            prev_chunk_text = rewritten_chunk
            continue

        prompt_3 = f"Extract facts and triplets in JSON. Entities: {', '.join(entity_names)}\nDocument: {rewritten_chunk}"
        facts_json = extract_json_from_text(call_wcss_sync(prompt_3))

        for f_val in facts_json.values():
            if isinstance(f_val, dict) and "fact" in f_val:
                fact_str = f_val["fact"]
                triplets = f_val.get("triplets", [])

                associated_entities = set()
                for triplet in triplets:
                    if isinstance(triplet, list) and len(triplet) >= 3:
                        if triplet[0] in entity_names: associated_entities.add(triplet[0])
                        if triplet[2] in entity_names: associated_entities.add(triplet[2])

                for ent in associated_entities:
                    if ent not in global_propositions: global_propositions[ent] = []
                    if fact_str not in global_propositions[ent]: global_propositions[ent].append(fact_str)

        prev_chunk_text = rewritten_chunk
    return global_propositions


# --- MAIN EXECUTABLE ---
def setup_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk_size", type=int, default=600)
    parser.add_argument("--overlap", type=int, default=60)
    parser.add_argument("--global_tree", action="store_true", help="Build one massive tree for all entities.")
    return parser.parse_args()


def main():
    args = setup_argparse()
    limit_str = f"_limit{args.limit}" if args.limit else ""

    db_path = f"./data/indexes/sirerag_{args.dataset}_{args.split}_{args.chunk_size}{limit_str}_db"
    extraction_dir = Path(f"./data/extractions/{args.dataset}/{args.split}_{args.chunk_size}")
    extraction_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset.lower() == "2wiki":
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/corpus_400_filtered.jsonl")
    elif args.dataset.lower() == "literaryqa":
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/corpus_51docs_stratified.jsonl")
    else:
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/documents.jsonl")

    with open(docs_path, "r", encoding="utf-8") as f:
        docs_raw = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        docs_raw = docs_raw[:args.limit]

    llm = WCSSLLM()
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")
    db_client = chromadb.PersistentClient(path=db_path)
    chunker = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.overlap)

    # Build collection set once — avoids a DB call on every document in the loop.
    existing_collections = {c.name for c in db_client.list_collections()}

    global_aggregate_docs = []
    start_time = time.perf_counter()

    for data in tqdm(docs_raw, desc="Processing Documents"):
        doc_id = data.get("id", "unk")
        safe_id = "".join([ch if ch.isalnum() else "_" for ch in doc_id])
        extraction_file = extraction_dir / f"{safe_id}.json"

        if extraction_file.exists():
            with open(extraction_file, "r", encoding="utf-8") as f:
                propositions_dict = json.load(f)
        else:
            print(f"      [EXTRACTING] Calling WCSS for {doc_id}...")
            propositions_dict = process_document_true_sirerag(
                data.get("contents", ""), args.chunk_size, args.overlap
            )
            with open(extraction_file, "w", encoding="utf-8") as f:
                json.dump(propositions_dict, f, ensure_ascii=False, indent=2)

        aggregate_docs = []
        for entity, facts in propositions_dict.items():
            text = f"Entity: {entity}\nPropositions:\n- " + "\n- ".join(facts)
            aggregate_docs.append(Document(text=text, metadata={"doc_id": doc_id, "entity": entity}))

        if args.global_tree:
            global_aggregate_docs.extend(aggregate_docs)
        else:
            collection_name = f"tree_{safe_id}"
            if collection_name in existing_collections:
                continue
            if aggregate_docs:
                v_store = ChromaVectorStore(
                    chroma_collection=db_client.create_collection(collection_name)
                )
                try:
                    RaptorPack(
                        aggregate_docs, llm=llm, embed_model=embed_model,
                        vector_store=v_store, transformations=[chunker],
                    )
                    existing_collections.add(collection_name)
                except Exception as e:
                    print(f"      [ERROR] RAPTOR failure: {e}")

    if args.global_tree and global_aggregate_docs:
        print(f"\n[SIRERAG GLOBAL] Building ONE massive tree from {len(global_aggregate_docs)} entity aggregates...")
        collection_name = "global_tree"
        if collection_name not in existing_collections:
            v_store = ChromaVectorStore(
                chroma_collection=db_client.create_collection(collection_name)
            )
            try:
                RaptorPack(
                    global_aggregate_docs, llm=llm, embed_model=embed_model,
                    vector_store=v_store, transformations=[chunker],
                )
            except Exception as e:
                print(f"      [ERROR] Global RAPTOR failure: {e}")

    _flush_cache()

    # --- SAVE METADATA (index_info.json) ---
    build_duration = time.perf_counter() - start_time
    metadata = {
        "dataset": args.dataset,
        "split": args.split,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "mode": "global_tree" if args.global_tree else "isolated_trees",
        "build_time_seconds": build_duration,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    os.makedirs(db_path, exist_ok=True)
    log_file = Path(db_path) / "index_info.json"
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"\n[INFO] Index statistics and duration saved to: {log_file}")
    print(f"[SUCCESS] Completed in {build_duration:.2f} seconds!")


if __name__ == "__main__":
    main()
