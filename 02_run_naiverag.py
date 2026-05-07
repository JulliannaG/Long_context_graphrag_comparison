import os
import json
import argparse
import time
from pathlib import Path
from typing import Optional, List

import chromadb
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# ==========================================
# DATA LOADING & PROVENANCE TRACKING
# ==========================================
def load_processed_documents(filepath: Path, limit: Optional[int]) -> List[Document]:
    """
    Loads text from JSONL files and attaches tracking metadata (Provenance).
    """
    documents = []
    
    with open(filepath, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            
            data = json.loads(line)
            text_content = data.get("contents", data.get("text", ""))
            
            # Extract Document ID to track where the chunks come from!
            doc_id = data.get("id", data.get("paper_id", f"doc_{idx}"))
            
            if text_content.strip():
                # Attach the ID to the metadata dictionary
                doc = Document(
                    text=text_content,
                    metadata={"document_id": doc_id}
                )
                documents.append(doc)
                
    return documents

# ==========================================
# CLI SETUP
# ==========================================
def setup_argparse():
    parser = argparse.ArgumentParser(description="Naive RAG Indexer (Vector Only)")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk_size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=100)
    return parser.parse_args()

# ==========================================
# MAIN EXECUTION
# ==========================================
def main():
    args = setup_argparse()
    
    docs_path = Path(f"data/processed/{args.dataset}/{args.split}/documents.jsonl")
    limit_str = f"_limit{args.limit}" if args.limit else ""
    working_dir = f"./data/indexes/naive_rag_{args.dataset}_{args.split}_{args.chunk_size}{limit_str}_db"
    
    if not docs_path.exists():
        print(f"[ERROR] Source file not found: {docs_path}")
        return

    print(f"[1/4] Loading {args.dataset.upper()} documents with tracking metadata...")
    documents = load_processed_documents(docs_path, args.limit)
    print(f"      Loaded {len(documents)} documents.")

    print(f"[2/4] Initializing Embedding Model (BAAI/bge-m3)...")
    # Native LlamaIndex wrapper for local HuggingFace embeddings
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    print(f"[3/4] Initializing ChromaDB and VectorStoreIndex...")
    os.makedirs(working_dir, exist_ok=True)
    
    # Setup ChromaDB backend
    db = chromadb.PersistentClient(path=working_dir)
    collection_name = f"naive_rag_{args.dataset}"
    
    # Clear existing collection if it exists to avoid duplication during testing
    # Clear existing collection if it exists to avoid duplication during testing
    try:
        db.delete_collection(name=collection_name)
    except Exception:
        pass # Collection didn't exist, which is fine
        
    chroma_collection = db.create_collection(name=collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Initialize the same smart splitter used in LightRAG and RAPTOR
    splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.overlap)

    print(f"[4/4] Building Vector Index (Applying Chunking & Embedding)...")
    start_time = time.perf_counter()
    
    # This automatically splits documents into nodes, embeds them, and saves to Chroma
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[splitter],
        show_progress=True
    )
    
    end_time = time.perf_counter()
    duration = end_time - start_time
    print(f"\n[SUCCESS] Naive RAG Index built in {duration:.2f} seconds!")
    
    # Save indexing metadata for fairness comparison
    metadata = {
        "dataset": args.dataset,
        "split": args.split,
        "limit": args.limit,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "build_time_seconds": duration,
        "model": "Vector-Only (No LLM)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(os.path.join(working_dir, "index_info.json"), "w") as f:
        json.dump(metadata, f, indent=4)

if __name__ == "__main__":
    main()