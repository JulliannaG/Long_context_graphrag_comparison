import sys
import os
import json
import argparse
import subprocess
import time
import shutil
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION ---
WCSS_TOKEN = os.getenv("WCSS_API_TOKEN")
WCSS_URL = "https://services.clarin-pl.eu/api/v1/oapi"
MODEL_NAME = "llama3.3"

# WCSS only exposes /chat/completions, not /embeddings.
# Embeddings are routed to OpenAI (text-embedding-3-small).
OPENAI_TOKEN = os.getenv("OPENAI_API_KEY")
OPENAI_URL = "https://api.openai.com/v1"

def setup_argparse():
    parser = argparse.ArgumentParser(description="Universal MS GraphRAG Indexer")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument("--split", type=str, required=True, help="Dataset split")
    parser.add_argument("--limit", type=int, default=None, help="Limit documents")
    parser.add_argument("--chunk_size", type=int, default=600, help="GraphRAG chunk size")
    parser.add_argument("--overlap", type=int, default=60, help="GraphRAG chunk overlap")
    return parser.parse_args()

def generate_settings_yaml(workspace_dir: Path, chunk_size: int, overlap: int):
    """Generates GraphRAG settings.yaml for v0.3.x.

    LLM (completions) -> WCSS API (LLaMA 3.3, chat/completions only).
    Embeddings -> OpenAI API (text-embedding-3-small).
    WCSS does not expose an /embeddings endpoint, so using it for embeddings
    causes a connection error. OpenAI is used instead.
    Claim extraction disabled — not needed for the benchmark.
    """
    settings_content = f"""
encoding_model: cl100k_base
skip_workflows: []

llm:
  type: openai_chat
  model: {MODEL_NAME}
  api_key: {WCSS_TOKEN}
  api_base: {WCSS_URL}
  request_timeout: 600
  concurrent_requests: 1
  max_retries: 10
  max_retry_wait: 30
  tokens_per_minute: 0
  requests_per_minute: 0

parallelization:
  stagger: 0.3
  num_threads: 1

async_mode: threaded

embeddings:
  async_mode: threaded
  llm:
    type: openai_embedding
    model: text-embedding-3-small
    api_key: {OPENAI_TOKEN}
    api_base: {OPENAI_URL}
    concurrent_requests: 4

input:
  type: file
  file_type: text
  base_dir: "input"
  file_encoding: utf-8
  file_pattern: ".*\\\\.txt$"

chunks:
  size: {chunk_size}
  overlap: {overlap}
  group_by_columns: [id]

entity_extraction:
  max_gleanings: 0

claim_extraction:
  enabled: false
  max_gleanings: 0
"""
    with open(workspace_dir / "settings.yaml", "w", encoding="utf-8") as f:
        f.write(settings_content.strip())

def main():
    args = setup_argparse()
    limit_str = f"_limit{args.limit}" if args.limit else ""
    
    # Standardized workspace path simulating the DB path
    workspace_dir = Path(f"./data/indexes/graphrag_{args.dataset}_{args.split}_{args.chunk_size}{limit_str}_workspace")
    input_dir = workspace_dir / "input"
    
    if args.dataset.lower() == "2wiki":
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/corpus_400_filtered.jsonl")
    elif args.dataset.lower() == "literaryqa":
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/corpus_51docs_stratified.jsonl")
    else:
        docs_path = Path(f"data/processed/{args.dataset}/{args.split}/documents.jsonl")

    if not docs_path.exists():
        print(f"[ERROR] Data not found: {docs_path}")
        return

    # 1. Prepare Workspace
    print(f"\n[1/4] Preparing GraphRAG workspace at {workspace_dir}...")
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate configuration pointing to WCSS
    generate_settings_yaml(workspace_dir, args.chunk_size, args.overlap)

    # 2. Read Documents
    print(f"[2/4] Reading documents from {docs_path.name}...")
    documents = []
    with open(docs_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if args.limit is not None and idx >= args.limit:
                break
            documents.append(json.loads(line))

    # 3. Write TXT files for GraphRAG
    print(f"[3/4] Writing {len(documents)} TXT files to input directory...")
    for doc in tqdm(documents, desc="Formatting TXT"):
        raw_doc_id = doc.get("id", doc.get("doc_id", "unk"))
        safe_doc_id = "".join([c if c.isalnum() else "_" for c in raw_doc_id])
        content = doc.get("contents", doc.get("text", doc.get("content", "")))
        
        out_path = input_dir / f"{safe_doc_id}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)

    # 4. Trigger Microsoft GraphRAG Indexing
    print(f"\n[4/4] Triggering GraphRAG Indexing Process...")
    start_time = time.perf_counter()
    
    # We use subprocess to call the CLI tool natively
    cmd = ["python", "-m", "graphrag.index", "--root", str(workspace_dir)]
    
    try:
        subprocess.run(cmd, check=True)
        build_duration = time.perf_counter() - start_time
        
        # --- SAVE METADATA (index_info.json) ---
        metadata = {
            "dataset": args.dataset,
            "split": args.split,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "mode": "graphrag_native",
            "build_time_seconds": build_duration,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        log_file = workspace_dir / "index_info.json"
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)
            
        print(f"\n[INFO] Index statistics saved to: {log_file}")
        print(f"[SUCCESS] GraphRAG Indexing completed in {build_duration:.2f} seconds!")
        
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] GraphRAG pipeline failed with exit code {e.returncode}")
        print("Please check if the WCSS API supports the required endpoints (especially embeddings).")

if __name__ == "__main__":
    main()