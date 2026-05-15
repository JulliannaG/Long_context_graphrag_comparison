import json
import os
import ast
from typing import Any, Dict, List, Optional, Tuple

from src.data_loader.core.registry import dataset
from src.data_loader.core.schemas import DocumentRecord, QueryRecord

def _clean_text(value: Any) -> str:
    return str(value or "").strip()

def _load_json_file(filepath: str) -> List[Dict[str, Any]]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Nie znaleziono pliku 2Wiki: {filepath}")
    
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

# --- NOWA FUNKCJA ZABEZPIECZAJĄCA ---
def _safe_parse_list(field_data: Any) -> List:
    """Naprawia zepsute listy zagnieżdżone po konwersji z Parquet."""
    if isinstance(field_data, list):
        return field_data
    if isinstance(field_data, str):
        try:
            # Próba 1: Standardowy JSON
            return json.loads(field_data)
        except json.JSONDecodeError:
            try:
                # Próba 2: Struktura Pythonowa (jeśli pandas zapisało to jako literal)
                return ast.literal_eval(field_data)
            except (ValueError, SyntaxError):
                return []
    return []

@dataset("2wiki")
def load_two_wiki(
    split: str = "dev",
    filepath: str = "data/raw/2wiki/dev.json",
    limit: Optional[int] = None,
    **kwargs,
) -> Tuple[List[DocumentRecord], List[QueryRecord]]:
    
    raw_data = _load_json_file(filepath)
    if limit is not None:
        raw_data = raw_data[:limit]

    documents: List[DocumentRecord] = []
    queries: List[QueryRecord] = []

    for item in raw_data:
        item_id = _clean_text(item.get("_id"))
        question = _clean_text(item.get("question"))
        answer = _clean_text(item.get("answer"))
        
        # --- ZABEZPIECZAMY NASZE STRUKTURY ---
        context = _safe_parse_list(item.get("context", []))
        supporting_facts = _safe_parse_list(item.get("supporting_facts", []))

        if not item_id or not question:
            continue

        doc_parts = []
        for article in context:
            # Zabezpieczenie pętli (jeśli wpis jest błędny, omijamy go)
            if not isinstance(article, list) or len(article) < 2:
                continue
                
            title = _clean_text(article[0])
            sentences = article[1]
            
            if isinstance(sentences, list):
                paragraph = " ".join([_clean_text(s) for s in sentences])
            else:
                paragraph = _clean_text(sentences)
                
            doc_parts.append(f"Title: {title}\n{paragraph}")

        contents = "\n\n".join(doc_parts).strip()
        doc_id = f"doc-2wiki-{item_id}"

        documents.append(
            DocumentRecord(
                doc_id=doc_id,
                contents=contents,
                metadata={
                    "dataset": "2wiki",
                    "original_id": item_id,
                    "article_count": len(context)
                }
            )
        )

        required_articles = list(set([fact[0] for fact in supporting_facts if isinstance(fact, list) and len(fact) > 0]))

        queries.append(
            QueryRecord(
                query_id=f"q-2wiki-{item_id}",
                contents=question,
                relevant=[doc_id],
                metadata={
                    "dataset": "2wiki",
                    "expected_answer": answer,
                    "question_type": item.get("type", ""),
                    "supporting_articles": required_articles,
                    "exact_supporting_facts": supporting_facts
                }
            )
        )

    return documents, queries