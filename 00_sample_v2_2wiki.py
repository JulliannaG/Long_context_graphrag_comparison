"""
Sample a second non-overlapping stratified subset of 400 queries from 2wiki/dev.

Produces:
  data/processed/2wiki/dev/queries_400_stratified_v2.jsonl
  data/processed/2wiki/dev/corpus_400_filtered_v2.jsonl

Usage:
  python 00_sample_v2_2wiki.py
  python 00_sample_v2_2wiki.py --sample_size 400 --random_seed 42
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def setup_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=400)
    parser.add_argument("--random_seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = setup_argparse()
    random.seed(args.random_seed)

    base = Path("data/processed/2wiki/dev")
    existing_path = base / "queries_400_stratified.jsonl"
    queries_path = base / "queries.jsonl"
    documents_path = base / "documents.jsonl"
    out_queries = base / "queries_400_stratified_v2.jsonl"
    out_corpus = base / "corpus_400_filtered_v2.jsonl"

    # Load existing IDs to exclude
    existing_ids = set()
    with open(existing_path, encoding="utf-8") as f:
        for line in f:
            existing_ids.add(json.loads(line)["id"])
    print(f"Excluding {len(existing_ids)} existing queries.")

    # Load target category counts from existing sample (to match exactly)
    target_counts = defaultdict(int)
    with open(existing_path, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            target_counts[q["metadata"]["question_type"]] += 1
    print("Target category counts:", dict(target_counts))

    # Load all queries, split by category, exclude existing
    by_category = defaultdict(list)
    with open(queries_path, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["id"] not in existing_ids:
                by_category[q["metadata"]["question_type"]].append(q)

    print("Available per category after exclusion:")
    for cat, qs in sorted(by_category.items()):
        print(f"  {cat}: {len(qs)} available, need {target_counts[cat]}")
        if len(qs) < target_counts[cat]:
            print(f"  [WARNING] Not enough queries for category '{cat}'!")

    # Stratified sample
    sampled = []
    for cat, count in target_counts.items():
        pool = by_category[cat]
        random.shuffle(pool)
        sampled.extend(pool[:count])

    print(f"\nSampled {len(sampled)} queries total.")

    # Verify distribution
    final_counts = defaultdict(int)
    for q in sampled:
        final_counts[q["metadata"]["question_type"]] += 1
    print("Final distribution:", dict(final_counts))

    # Check no overlap
    sampled_ids = {q["id"] for q in sampled}
    assert not sampled_ids & existing_ids, "Overlap detected!"
    print("No overlap with existing sample. ✓")

    # Build document lookup
    print("\nLoading documents index...")
    doc_lookup = {}
    with open(documents_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_lookup[d["id"]] = d

    # Save queries
    with open(out_queries, "w", encoding="utf-8") as f:
        for q in sampled:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"Saved queries → {out_queries}")

    # Save corpus (one document per query via 'relevant' field)
    missing = 0
    with open(out_corpus, "w", encoding="utf-8") as f:
        for q in sampled:
            for doc_id in q["relevant"]:
                if doc_id in doc_lookup:
                    f.write(json.dumps(doc_lookup[doc_id], ensure_ascii=False) + "\n")
                else:
                    print(f"  [WARNING] Document {doc_id} not found for query {q['id']}")
                    missing += 1

    if missing:
        print(f"[WARNING] {missing} documents not found.")
    print(f"Saved corpus  → {out_corpus}")


if __name__ == "__main__":
    main()
