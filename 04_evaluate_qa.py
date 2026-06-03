import os
import json
import argparse
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer, util

# ==========================================
# EXCLUDED QUERIES (SQuALITY)
# ==========================================
EXCLUDED_SQUALITY_IDS = {
    "sq_doc_0_q0", "sq_doc_0_q1", "sq_doc_1_q0", "sq_doc_2_q0", "sq_doc_2_q4", 
    "sq_doc_3_q0", "sq_doc_4_q0", "sq_doc_5_q0", "sq_doc_6_q0", "sq_doc_6_q1", 
    "sq_doc_7_q0", "sq_doc_8_q0", "sq_doc_9_q0", "sq_doc_10_q0", "sq_doc_10_q4", 
    "sq_doc_11_q0", "sq_doc_11_q4", "sq_doc_12_q0", "sq_doc_13_q0", "sq_doc_14_q0", 
    "sq_doc_14_q2", "sq_doc_15_q0", "sq_doc_15_q1", "sq_doc_16_q0", "sq_doc_16_q4", 
    "sq_doc_17_q0", "sq_doc_17_q3", "sq_doc_19_q0", "sq_doc_19_q2", "sq_doc_20_q0", 
    "sq_doc_20_q3", "sq_doc_21_q0", "sq_doc_22_q0", "sq_doc_22_q3", "sq_doc_23_q0", 
    "sq_doc_23_q1", "sq_doc_24_q0", "sq_doc_24_q1", "sq_doc_25_q0", "sq_doc_25_q3", 
    "sq_doc_26_q0", "sq_doc_27_q0", "sq_doc_28_q0", "sq_doc_29_q0", "sq_doc_30_q0", 
    "sq_doc_30_q1", "sq_doc_31_q0", "sq_doc_32_q0", "sq_doc_32_q2", "sq_doc_33_q0", 
    "sq_doc_34_q0", "sq_doc_34_q4", "sq_doc_35_q0", "sq_doc_35_q1", "sq_doc_36_q0", 
    "sq_doc_36_q2", "sq_doc_37_q0", "sq_doc_38_q0", "sq_doc_39_q0", "sq_doc_39_q1", 
    "sq_doc_40_q0", "sq_doc_41_q0", "sq_doc_42_q0", "sq_doc_42_q3", "sq_doc_43_q0", 
    "sq_doc_43_q2", "sq_doc_44_q0", "sq_doc_44_q4", "sq_doc_45_q0", "sq_doc_45_q4", 
    "sq_doc_46_q0", "sq_doc_46_q1", "sq_doc_47_q0", "sq_doc_48_q0", "sq_doc_49_q0", 
    "sq_doc_49_q3", "sq_doc_50_q0", "sq_doc_50_q4", "sq_doc_51_q0", "sq_doc_51_q2"
}

# ==========================================
# MAIN EXECUTION
# ==========================================
def setup_argparse():
    parser = argparse.ArgumentParser(description="Automated Metrics Evaluation")
    parser.add_argument("--system", type=str, choices=["naive", "raptor", "lightrag", "sirerag", "graphrag", "adaptive_lightrag"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--chunk_size", type=int, required=True)
    parser.add_argument("--max_tokens", type=int, default=12000, help="Strict token budget used during generation")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of QUERIES evaluated")
    parser.add_argument("--graphrag_method", type=str, choices=["local", "global"], default="local",
                        help="GraphRAG query method used during generation (only used when --system graphrag)")
    parser.add_argument("--lightrag_mode", type=str, choices=["hybrid", "local", "global", "mix"], default="hybrid",
                        help="LightRAG retrieval mode used during generation (only used when --system lightrag)")
    parser.add_argument("--index_suffix", type=str, default=None,
                        help="Suffix used during generation, e.g. '_v2'")
    return parser.parse_args()

def main():
    args = setup_argparse()

    # Paths setup
    input_dir = Path(f"results/generation/{args.dataset}")
    limit_suffix = f"_limit{args.limit}" if args.limit else ""
    idx_suffix = args.index_suffix or ""
    if args.system == "graphrag":
        method_suffix = f"_{args.graphrag_method}"
    elif args.system == "lightrag" and args.lightrag_mode != "hybrid":
        method_suffix = f"_{args.lightrag_mode}"
    else:
        method_suffix = ""
    system_tag = f"{args.system}{method_suffix}"
    input_filename = f"{system_tag}_answers_{args.dataset}_{args.split}_{args.chunk_size}_tokens{args.max_tokens}{limit_suffix}{idx_suffix}.json"
    input_filepath = input_dir / input_filename

    # Output directories
    metrics_dir = Path(f"results/metrics/{args.dataset}")
    avg_dir = metrics_dir / "averages"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    avg_dir.mkdir(parents=True, exist_ok=True)

    output_filepath = metrics_dir / f"{system_tag}_metrics_{args.dataset}_{args.split}_{args.chunk_size}_tokens{args.max_tokens}{limit_suffix}{idx_suffix}.json"
    avg_filepath = avg_dir / f"{system_tag}_summary_{args.dataset}_{args.split}_{args.chunk_size}_tokens{args.max_tokens}{limit_suffix}{idx_suffix}.json"

    if not input_filepath.exists():
        print(f"\n[ERROR] Input file not found: {input_filepath}")
        print("Upewnij się, że plik został wygenerowany z odpowiednim budżetem tokenów (--max_tokens).")
        return

    print(f"\n[1/4] Loading generated answers from: {input_filepath}")
    with open(input_filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # --- DATA PREPARATION ---
    preds = []
    refs_list = []
    valid_items = []
    skipped_missing_gold = 0
    skipped_excluded = 0

    for item in data:
        query_id = str(item.get("query_id", ""))
        
        # Omijanie problematycznych zapytań dla zbioru squality
        if args.dataset == "squality" and query_id in EXCLUDED_SQUALITY_IDS:
            skipped_excluded += 1
            continue

        gold = item.get("golden_answer", "NOT_FOUND")
        if gold == "NOT_FOUND":
            skipped_missing_gold += 1
            continue
            
        pred = item.get("predicted_answer", "")
        golds = [g.strip() for g in gold.split(" | ") if g.strip()]
        
        if not golds:
            skipped_missing_gold += 1
            continue

        preds.append(pred)
        refs_list.append(golds)
        valid_items.append(item)

    print(f"      Valid items for evaluation: {len(valid_items)}")
    print(f"      Skipped (missing golden):   {skipped_missing_gold}")
    print(f"      Skipped (excluded IDs):     {skipped_excluded}")
    
    if not valid_items:
        print("[ERROR] No valid items to evaluate. Exiting.")
        return

    # --- BERTSCORE (RAW & SCALED) ---
    print("\n[2/4] Calculating BERTScore (RAW)...")
    P_raw, R_raw, F1_raw = bert_score(preds, refs_list, lang="en", rescale_with_baseline=False, verbose=False)

    print("[3/4] Calculating BERTScore (SCALED)...")
    P_scaled, R_scaled, F1_scaled = bert_score(preds, refs_list, lang="en", rescale_with_baseline=True, verbose=False)

    # --- SEMANTIC SIMILARITY ---
    print("\n[4/4] Calculating Semantic Similarity (BAAI/bge-m3)...")
    embed_model = SentenceTransformer("BAAI/bge-m3")
    semantic_scores = []
    
    for pred, golds in tqdm(zip(preds, refs_list), total=len(preds), desc="Scoring"):
        pred_emb = embed_model.encode(pred, convert_to_tensor=True)
        gold_embs = embed_model.encode(golds, convert_to_tensor=True)
        cos_scores = util.cos_sim(pred_emb, gold_embs)[0]
        max_score = torch.max(cos_scores).item()
        semantic_scores.append(max_score)

    # --- SAVE DETAILED RESULTS ---
    print("\n[SUCCESS] Saving detailed metrics...")
    for i, item in enumerate(valid_items):
        item["metrics"] = {
            "bertscore_raw": {
                "precision": float(P_raw[i].item()),
                "recall": float(R_raw[i].item()),
                "f1": float(F1_raw[i].item())
            },
            "bertscore_scaled": {
                "precision": float(P_scaled[i].item()),
                "recall": float(R_scaled[i].item()),
                "f1": float(F1_scaled[i].item())
            },
            "semantic_similarity_cosine": float(semantic_scores[i])
        }

    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(valid_items, f, indent=4, ensure_ascii=False)
        
    # --- CALCULATE & SAVE AVERAGES ---
    summary = {
        "system": system_tag,
        "dataset": args.dataset,
        "queries_count": len(valid_items),
        "skipped_excluded_count": skipped_excluded,
        "averages": {
            "bertscore_f1_raw": float(np.mean([item["metrics"]["bertscore_raw"]["f1"] for item in valid_items])),
            "bertscore_f1_scaled": float(np.mean([item["metrics"]["bertscore_scaled"]["f1"] for item in valid_items])),
            "semantic_similarity_cosine": float(np.mean([item["metrics"]["semantic_similarity_cosine"] for item in valid_items]))
        },
        "std_dev": {
            "bertscore_f1_raw": float(np.std([item["metrics"]["bertscore_raw"]["f1"] for item in valid_items])),
            "semantic_similarity_cosine": float(np.std([item["metrics"]["semantic_similarity_cosine"] for item in valid_items]))
        }
    }

    with open(avg_filepath, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    # --- FINAL REPORT ---
    print("\n==================================================")
    print(f"EVALUATION SUMMARY: {args.system.upper()}")
    print("==================================================")
    print(f"Avg BERTScore F1 (Raw)  : {summary['averages']['bertscore_f1_raw']:.4f}")
    print(f"Avg BERTScore F1 (Scale): {summary['averages']['bertscore_f1_scaled']:.4f}")
    print(f"Avg Semantic Similarity : {summary['averages']['semantic_similarity_cosine']:.4f}")
    print("==================================================")
    print(f"Summary saved to: {avg_filepath}")

if __name__ == "__main__":
    main()