import json
import argparse
from pathlib import Path

def setup_argparse():
    parser = argparse.ArgumentParser(description="Filter corpus based on sampled queries.")
    parser.add_argument("--dataset", type=str, required=True, choices=["2wiki", "literaryqa"], help="Name of the dataset")
    parser.add_argument("--split", type=str, required=True, choices=["dev", "test"], help="Dataset split (dev or test)")
    parser.add_argument("--sample_size", type=int, default=400, help="Number of sampled queries to construct the filename")
    return parser.parse_args()

def extract_required_doc_ids(queries, dataset_name):
    """
    Wyciąga unikalne identyfikatory/tytuły dokumentów na podstawie zapytań.
    """
    required_ids = set()
    for query in queries:
        if dataset_name == "2wiki":
            if "relevant" in query and isinstance(query["relevant"], list):
                for doc_id in query["relevant"]:
                    required_ids.add(str(doc_id))
            if "metadata" in query and "supporting_articles" in query["metadata"]:
                for article_title in query["metadata"]["supporting_articles"]:
                     required_ids.add(str(article_title))
        elif dataset_name == "literaryqa":
             if "relevant" in query:
                 for doc_id in query.get("relevant", []):
                     required_ids.add(str(doc_id))
    return required_ids

def main():
    args = setup_argparse()
    
    # 1. Dokładne ścieżki z użyciem sample_size
    base_dir = Path(f"data/processed/{args.dataset}/{args.split}")
    
    queries_filename = f"queries_{args.sample_size}_stratified.jsonl"
    queries_path = base_dir / queries_filename
    
    raw_corpus_path = base_dir / "documents.jsonl"
    output_filename = f"corpus_{args.sample_size}_filtered.jsonl"
    output_path = base_dir / output_filename
    
    if not queries_path.exists():
        print(f"\n[ERROR] Nie znaleziono pliku z zapytaniami: {queries_path}")
        return
        
    if not raw_corpus_path.exists():
        print(f"\n[ERROR] Bazowy plik dokumentów nie istnieje: {raw_corpus_path}")
        return

    # 2. Wczytanie wylosowanych zapytań
    print(f"\n[INFO] Wczytywanie zapytań z {queries_path.name}...")
    queries = []
    with open(queries_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))

    # 3. Wyciągnięcie potrzebnych ID dokumentów
    required_ids = extract_required_doc_ids(queries, args.dataset)
    print(f"[INFO] Liczba unikalnych dokumentów wymaganych do odpowiedzi: {len(required_ids)}")

    # 4. Filtrowanie korpusu w locie (linijka po linijce)
    print(f"\n[INFO] Filtrowanie dokumentów z pliku {raw_corpus_path.name}...")
    filtered_corpus = []
    
    with open(raw_corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                doc = json.loads(line)
                
                # Zabezpieczenie: LiteraryQA używa doc_id (lub id), 2wiki często bazowało na title
                if args.dataset == "2wiki":
                    doc_id = str(doc.get("title", doc.get("id", "")))
                else: # literaryqa
                    doc_id = str(doc.get("doc_id", doc.get("id", "")))
                
                if doc_id in required_ids:
                    filtered_corpus.append(doc)

    print(f"[INFO] Wielkość przefiltrowanego korpusu: {len(filtered_corpus)} dokumentów.")

    # 5. Zapisanie przefiltrowanych dokumentów
    with open(output_path, 'w', encoding='utf-8') as f:
        for doc in filtered_corpus:
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')
            
    print(f"\n[SUCCESS] Przefiltrowany korpus zapisano w: {output_path}")

if __name__ == "__main__":
    main()