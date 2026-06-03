import pandas as pd
import json
import argparse
import random
from pathlib import Path

def setup_argparse():
    parser = argparse.ArgumentParser(description="Universal Natural Stratified Sampling for QA Datasets.")
    parser.add_argument("--dataset", type=str, required=True, help="Target dataset name (e.g., literaryqa, 2wiki)")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to process (e.g., test, dev)")
    parser.add_argument("--num_docs", type=int, default=51, help="Target number of books in the sampled corpus")
    parser.add_argument("--random_seed", type=int, default=4, help="Random seed for reproducibility")
    parser.add_argument("--output_suffix", type=str, default="", help="Optional suffix appended to output filenames (e.g. '_v2')")
    return parser.parse_args()

def main():
    args = setup_argparse()
    random.seed(args.random_seed)
    
    # ==========================================
    # DATASET SPECIFIC CONFIGURATION
    # ==========================================
    DATASET_CONFIGS = {
        "literaryqa": {"queries_file": "queries_categorized.jsonl", "category_key": "reasoning_category"},
        "2wiki": {"queries_file": "queries.jsonl", "category_key": "question_type"},
        # Default fallback for any other datasets you might add later
        "default": {"queries_file": "queries.jsonl", "category_key": "question_type"}
    }
    
    config = DATASET_CONFIGS.get(args.dataset, DATASET_CONFIGS["default"])
    category_key = config["category_key"]
    
    base_dir = Path(f"data/processed/{args.dataset}/{args.split}")
    docs_path = base_dir / "documents.jsonl"
    queries_path = base_dir / config["queries_file"]
    
    if not docs_path.exists() or not queries_path.exists():
        print(f"[ERROR] Input files not found in {base_dir}!")
        print(f"        Expected: {docs_path.name} and {queries_path.name}")
        return

    # ==========================================
    # STEP 1: EXTRACT ORIGINAL QUERY DISTRIBUTION
    # ==========================================
    queries_data = [json.loads(line) for line in open(queries_path, 'r', encoding='utf-8') if line.strip()]
    df_all_queries = pd.DataFrame(queries_data)
    
    # Dynamically fetch the correct category key based on the dataset
    df_all_queries['category'] = df_all_queries['metadata'].apply(
        lambda x: str(x.get(category_key, '')) if isinstance(x, dict) else ''
    )
    
    # Extract the exact match_id from the 'relevant' array
    df_all_queries['match_id'] = df_all_queries['relevant'].apply(
        lambda x: x[0] if isinstance(x, list) and len(x) > 0 else ''
    )
    
    # Remove errors to calculate the true distribution of the parent dataset
    df_clean_mother = df_all_queries[df_all_queries['category'] != 'Error']
    mother_distribution = df_clean_mother['category'].value_counts(normalize=True)

    # ==========================================
    # STEP 2: DOCUMENT STRATIFICATION (By Length)
    # ==========================================
    print(f"\n[INFO] Loading and analyzing document lengths for '{args.dataset.upper()}'...")
    docs_data = [json.loads(line) for line in open(docs_path, 'r', encoding='utf-8') if line.strip()]
    df_docs = pd.DataFrame(docs_data)
    
    # Match directly on the main 'id' field of the document
    df_docs['match_id'] = df_docs['id']
    df_docs['word_count'] = df_docs['contents'].apply(lambda x: len(str(x).split()))
    
    # Dynamic split into 3 equal-sized tiers (tertiles)
    df_docs['length_tier'] = pd.qcut(df_docs['word_count'], q=3, labels=['Short', 'Medium', 'Long'])
    
    # Smart allocation (distributes remainder fairly)
    tier_counts = [args.num_docs // 3] * 3
    for i in range(args.num_docs % 3): 
        tier_counts[i] += 1
    allocations = dict(zip(['Short', 'Medium', 'Long'], tier_counts))

    # Perform stratified sampling
    sampled_docs_list = [df_docs[df_docs['length_tier'] == tier].sample(n=n, random_state=args.random_seed) 
                         for tier, n in allocations.items()]
    sampled_docs_df = pd.concat(sampled_docs_list)
    sampled_match_ids = sampled_docs_df['match_id'].tolist()
    
    print(f"[SUCCESS] Sampled a total of {len(sampled_match_ids)} books:")
    for tier, n in allocations.items():
        tier_data = df_docs[df_docs['length_tier'] == tier]
        min_w = tier_data['word_count'].min()
        max_w = tier_data['word_count'].max()
        print(f"  - {tier} Tier: {n} documents (Range: {min_w:,} - {max_w:,} words)")

    # ==========================================
    # STEP 3: EXTRACT ALL ASSOCIATED QUERIES
    # ==========================================
    print(f"\n[INFO] Fetching all natural queries for the sampled corpus...")
    
    # Keep queries whose match_id is in the sampled documents' match_ids
    sampled_queries_df = df_all_queries[
        (df_all_queries['match_id'].isin(sampled_match_ids)) & 
        (df_all_queries['category'] != 'Error')
    ]
    
    print(f"[SUCCESS] Obtained a pool of {len(sampled_queries_df)} queries.")
    
    if len(sampled_queries_df) == 0:
        print("\n[WARNING] 0 queries matched! Please check the IDs in both files.")
        return

    # ==========================================
    # STEP 4: DISTRIBUTION COMPARISON REPORT
    # ==========================================
    print("\n" + "="*60)
    print(f" CATEGORY DISTRIBUTION COMPARISON ({category_key})")
    print("="*60)
    
    sample_distribution = sampled_queries_df['category'].value_counts(normalize=True)
    
    # Create a clean comparison table in the console
    compare_df = pd.DataFrame({
        'Original Dataset': mother_distribution,
        'Sampled Subset': sample_distribution
    }).fillna(0) * 100
    
    print(compare_df.map(lambda x: f"{x:.2f}%"))
    print("="*60)

    # ==========================================
    # STEP 5: EXPORT RESULTS
    # ==========================================
    out_docs = base_dir / f"corpus_{args.num_docs}docs_stratified{args.output_suffix}.jsonl"
    out_queries = base_dir / f"queries_{len(sampled_queries_df)}natural_stratified{args.output_suffix}.jsonl"
    
    # Drop helper columns before saving
    docs_to_save = sampled_docs_df.drop(columns=['length_tier', 'word_count', 'match_id']).to_dict(orient='records')
    queries_to_save = sampled_queries_df.drop(columns=['match_id', 'category']).to_dict(orient='records')
    
    with open(out_docs, 'w', encoding='utf-8') as f:
        for item in docs_to_save: 
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    with open(out_queries, 'w', encoding='utf-8') as f:
        for item in queries_to_save: 
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
    print(f"\n[SUCCESS] Final artifacts successfully saved to: {base_dir.name}/")

if __name__ == "__main__":
    main()