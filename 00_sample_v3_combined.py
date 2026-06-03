"""
Tworzy v3 datasetu (zbalansowany, bez nakładki z v1/v2):
  - 2wiki:      4 kategorie × 30 pytań = 120
  - literaryqa: 4 kategorie × 30 pytań = 120
  - Razem:      240 pytań wymieszanych w jednym pliku, 8 kategorii × 30

Wyjście:
  data/processed/combined_v3/queries.jsonl  ← wszystkie 240 pytań (wymieszane)
  data/processed/combined_v3/corpus.jsonl   ← jeden wspólny korpus (2wiki + literaryqa)
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
N_PER_CATEGORY = 30

random.seed(SEED)


# ─── helpers ──────────────────────────────────────────────────────────────────

def load_ids(path):
    ids = set()
    with open(path) as f:
        for line in f:
            ids.add(json.loads(line)["id"])
    return ids


def load_orig_ids(path):
    ids = set()
    with open(path) as f:
        for line in f:
            ids.add(json.loads(line)["metadata"]["original_id"])
    return ids


def load_doc_ids(path, key="document_id"):
    ids = set()
    with open(path) as f:
        for line in f:
            ids.add(json.loads(line)["metadata"].get(key))
    return ids


def write_jsonl(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  zapisano {len(records)} rekordów → {path}")


def sample_per_category(pool_by_cat, n):
    result = {}
    for cat, items in sorted(pool_by_cat.items()):
        shuffled = list(items)
        random.shuffle(shuffled)
        selected = shuffled[:n]
        result[cat] = selected
        print(f"    {cat}: {len(selected)}/{len(items)} dostępnych")
    return result


# ─── 2wiki ────────────────────────────────────────────────────────────────────

print("=== 2wiki ===")

used_q_2wiki = (
    load_ids("data/processed/2wiki/dev/queries_400_stratified.jsonl")
    | load_ids("data/processed/2wiki/dev/queries_400_stratified_v2.jsonl")
)
used_docs_2wiki = (
    load_orig_ids("data/processed/2wiki/dev/corpus_400_filtered.jsonl")
    | load_orig_ids("data/processed/2wiki/dev/corpus_400_filtered_v2.jsonl")
)

pool_2wiki = defaultdict(list)
with open("data/processed/2wiki/dev/queries.jsonl") as f:
    for line in f:
        q = json.loads(line)
        if q["id"] in used_q_2wiki:
            continue
        orig_id = q["id"].replace("q-2wiki-", "")
        if orig_id in used_docs_2wiki:
            continue
        cat = q["metadata"].get("question_type", "MISSING")
        pool_2wiki[cat].append(q)

selected_2wiki = sample_per_category(pool_2wiki, N_PER_CATEGORY)

selected_orig_ids = {
    q["id"].replace("q-2wiki-", "")
    for qs in selected_2wiki.values()
    for q in qs
}

queries_2wiki = []
for cat, qs in selected_2wiki.items():
    for q in qs:
        q["metadata"]["category"] = cat          # ujednolicone pole
        q["metadata"]["source_dataset"] = "2wiki"
        queries_2wiki.append(q)

docs_2wiki = []
with open("data/processed/2wiki/dev/documents.jsonl") as f:
    for line in f:
        d = json.loads(line)
        if d["metadata"]["original_id"] in selected_orig_ids:
            docs_2wiki.append(d)

print(f"  pytania: {len(queries_2wiki)}, dokumenty: {len(docs_2wiki)}")


# ─── literaryqa ───────────────────────────────────────────────────────────────

print("\n=== literaryqa ===")

used_q_lit = (
    load_ids("data/processed/literaryqa/test/queries_1391natural_stratified.jsonl")
    | load_ids("data/processed/literaryqa/test/queries_1409natural_stratified_v2.jsonl")
)
used_docs_lit = (
    load_doc_ids("data/processed/literaryqa/test/corpus_51docs_stratified.jsonl")
    | load_doc_ids("data/processed/literaryqa/test/corpus_51docs_stratified_v2.jsonl")
)

cat_map = {}
with open("data/processed/literaryqa/test/queries_categorized.jsonl") as f:
    for line in f:
        d = json.loads(line)
        cat_map[d["id"]] = d["metadata"].get("reasoning_category", "MISSING")

pool_lit = defaultdict(list)
with open("data/processed/literaryqa/test/queries.jsonl") as f:
    for line in f:
        q = json.loads(line)
        if q["id"] in used_q_lit:
            continue
        doc_id = q["metadata"].get("document_id")
        if doc_id in used_docs_lit:
            continue
        cat = cat_map.get(q["id"], "MISSING")
        if cat in ("MISSING", "Error"):
            continue
        pool_lit[cat].append(q)

selected_lit = sample_per_category(pool_lit, N_PER_CATEGORY)

selected_doc_ids = {
    q["metadata"]["document_id"]
    for qs in selected_lit.values()
    for q in qs
}

queries_lit = []
for cat, qs in selected_lit.items():
    for q in qs:
        q["metadata"]["category"] = cat          # ujednolicone pole
        q["metadata"]["source_dataset"] = "literaryqa"
        queries_lit.append(q)

docs_lit = []
seen_doc_ids = set()
with open("data/processed/literaryqa/test/documents.jsonl") as f:
    for line in f:
        d = json.loads(line)
        doc_id = d["metadata"].get("document_id")
        if doc_id in selected_doc_ids and doc_id not in seen_doc_ids:
            docs_lit.append(d)
            seen_doc_ids.add(doc_id)

print(f"  pytania: {len(queries_lit)}, unikalne dokumenty: {len(docs_lit)}")


# ─── połączony dataset ────────────────────────────────────────────────────────

print("\n=== Połączony dataset ===")

all_queries = queries_2wiki + queries_lit
random.shuffle(all_queries)

all_docs = docs_2wiki + docs_lit

write_jsonl("data/processed/combined_v3/test/queries.jsonl", all_queries)
write_jsonl("data/processed/combined_v3/test/corpus.jsonl", all_docs)

cats = Counter(q["metadata"]["category"] for q in all_queries)
sources = Counter(q["metadata"]["source_dataset"] for q in all_queries)
print(f"  Rozkład kategorii: {dict(sorted(cats.items()))}")
print(f"  Rozkład źródła:    {dict(sources)}")
print(f"  Łącznie pytań:     {len(all_queries)}, dokumentów: {len(all_docs)}")
print("Gotowe.")
