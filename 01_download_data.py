# Robustly set repo root and import path
from pathlib import Path
import sys

ROOT = Path.cwd().resolve()
for cand in [ROOT, *ROOT.parents]:
    if (cand / "src").exists():
        ROOT = cand
        break
else:
    raise RuntimeError("Could not locate repo root containing src/.")

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
print(f"Repo root: {ROOT}\n")

from src.data_loader import get_dataset_loader
from src.data_loader.core.schemas import save_document_records_jsonl, save_query_records_jsonl

# ==========================================
# DATASETS CONFIGURATION
# ==========================================
DATASETS_CONFIG = {
    #"qasper": {"split": "test", "limit": None},
    #"2wiki": {"split": "dev", "limit": None},
    #"squality": {"split": "test", "limit": None},
    #"novelqa": {"split": "test", "limit": None},
    #"narrativeqa": {"split": "test", "limit": None},
    "literaryqa": {"split": "test", "limit": None},
}

for dataset_name, config in DATASETS_CONFIG.items():
    print(f"--- Processing dataset: {dataset_name.upper()} ---")
    
    split = config["split"]
    limit = config["limit"]
    
    # Dynamic output path (e.g., data/processed/musique/dev/)
    output_dir = ROOT / "data" / "processed" / dataset_name / split
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # [INŻYNIERSKA POPRAWKA] - Wymuszamy dynamiczną ścieżkę do pliku
    # Zakładamy rozszerzenie .jsonl (zgodnie z wcześniejszą konwersją)
    dynamic_filepath = str(ROOT / "data" / "raw" / dataset_name / f"{split}.jsonl")
    
    # Clean parameters (removed PoQUAD specific kwargs like revision)
    # Zostawiamy tu tylko te parametry, które są uniwersalne dla WSZYSTKICH zbiorów
    loader_kwargs = {
        "split": split,
        "cache_dir": str(ROOT / "data" / "hf_cache"),
        "limit": limit
    }

    # --- POPRAWKA DLA LITERARYQA ---
    if dataset_name == "literaryqa":
        # Loader LiteraryQA NIE potrzebuje "filepath", bo pobiera dane z Hugging Face
        # Jeśli Pani loader w load_literaryqa() akceptuje te kwargs, to jest ok.
        pass 

    elif dataset_name == "2wiki":
        # 2wiki nadal potrzebuje lokalnego pliku
        dynamic_filepath = str(ROOT / "data" / "raw" / dataset_name / f"{split}.jsonl")
        loader_kwargs["filepath"] = dynamic_filepath

    elif dataset_name == "novelqa":
        loader_kwargs["repo_path"] = str(ROOT / "data" / "raw" / "novelqa")
        loader_kwargs["download_if_missing"] = False
    
    try:
        loader = get_dataset_loader(dataset_name)
        documents, queries = loader(**loader_kwargs)
        
        print(f"  Loaded {len(documents)} documents and {len(queries)} queries.")
        
        documents_path = output_dir / "documents.jsonl"
        queries_path = output_dir / "queries.jsonl"

        save_document_records_jsonl(documents, documents_path)
        save_query_records_jsonl(queries, queries_path)
        
        print(f"  Saved -> {documents_path}")
        print(f"  Saved -> {queries_path}\n")
        
    except Exception as e:
        print(f"  [ERROR] Failed to process {dataset_name}: {e}\n")

print("Finished downloading and transforming all datasets!")