import pandas as pd
import json
import argparse
from pathlib import Path

def setup_argparse():
    parser = argparse.ArgumentParser(description="Analyze document lengths in the corpus")
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"], help="Dataset split (dev or test)")
    parser.add_argument("--dataset", type=str, default="literaryqa", help="Dataset name")
    return parser.parse_args()

def main():
    args = setup_argparse()
    
    # Setting path to processed documents
    base_dir = Path(f"data/processed/{args.dataset}/{args.split}")
    docs_path = base_dir / "documents.jsonl"
    
    if not docs_path.exists():
        print(f"\n[ERROR] File not found: {docs_path}")
        return

    print(f"\n[INFO] Loading documents from {docs_path}...")
    
    docs_data = []
    with open(docs_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                docs_data.append(json.loads(line))
                
    df_docs = pd.DataFrame(docs_data)
    
    # 1. Extract ID and count words (splitting by whitespace)
    df_docs['doc_id'] = df_docs.apply(lambda x: str(x.get('document_id', x.get('id', ''))), axis=1)
    df_docs['word_count'] = df_docs['contents'].apply(lambda x: len(str(x).split()))
    
    print(f"[INFO] Successfully processed {len(df_docs)} documents.\n")
    
    # 2. Generating statistics
    print("="*60)
    print(" STATISTICAL REPORT: DOCUMENT LENGTHS (Word Count)")
    print("="*60)
    
    # Basic measures
    print(f"Shortest document:     {df_docs['word_count'].min():,} words")
    print(f"Longest document:      {df_docs['word_count'].max():,} words")
    print(f"Average length:        {int(df_docs['word_count'].mean()):,} words")
    print(f"Median:                {int(df_docs['word_count'].median()):,} words")
    
    print("-" * 60)
    print(" PERCENTILE DISTRIBUTION (Quantiles):")
    print("-" * 60)
    
    # Detailed percentiles to see the distribution
    percentiles = [0.1, 0.25, 0.33, 0.5, 0.66, 0.75, 0.9]
    quantiles = df_docs['word_count'].quantile(percentiles)
    
    print(f"10% of books are below: {int(quantiles[0.1]):,} words")
    print(f"25% of books are below: {int(quantiles[0.25]):,} words (1st Quartile)")
    print(f"33% of books are below: {int(quantiles[0.33]):,} words ('Short' tier limit)")
    print(f"50% of books are below: {int(quantiles[0.5]):,} words (Median)")
    print(f"66% of books are below: {int(quantiles[0.66]):,} words ('Medium' tier limit)")
    print(f"75% of books are below: {int(quantiles[0.75]):,} words (3rd Quartile)")
    print(f"90% of books are below: {int(quantiles[0.9]):,} words (Thickest volumes)")
    print("="*60)

if __name__ == "__main__":
    main()