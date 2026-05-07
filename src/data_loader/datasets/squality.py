from datasets import load_dataset
from src.data_loader.core.schemas import DocumentRecord, QueryRecord
from src.data_loader.core.registry import dataset

@dataset("squality")
def load_squality(split: str, cache_dir: str, limit: int = None, **kwargs):
    dataset = load_dataset("pszemraj/SQuALITY-v1.3", split=split, cache_dir=cache_dir)
    
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    documents = []
    queries = []

    for idx, item in enumerate(dataset):
        # Pobieramy ID dokumentu
        meta = item.get("metadata", {})
        current_doc_id = meta.get("id", f"sq_doc_{idx}") 
        
        # POPRAWKA 1: doc_id oraz contents
        documents.append(
            DocumentRecord(
                doc_id=current_doc_id,
                contents=item["document"],
                metadata=meta
            )
        )
        
        # Pobieramy pytania
        for q_idx, q_data in enumerate(item.get("questions", [])):
            q_text = q_data.get("question_text", "")
            responses = q_data.get("responses", [])
            
            # Pakujemy odpowiedzi referencyjne do metadanych
            q_meta = {"reference_answers": responses}
            
            # POPRAWKA 2: query_id, contents oraz przeniesienie odpowiedzi do metadata
            queries.append(
                QueryRecord(
                    query_id=f"{current_doc_id}_q{q_idx}",
                    contents=q_text,
                    metadata=q_meta
                )
            )

    return documents, queries