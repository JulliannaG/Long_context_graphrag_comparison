import os
import json
import argparse
import requests
import time
import re
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load environment variables from .env file
load_dotenv()

# ==========================================
# GLOBAL CONFIGURATION API
# ==========================================
WCSS_TOKEN = os.getenv("WCSS_API_TOKEN")
WCSS_URL_DIRECT = "https://services.clarin-pl.eu/api/v1/oapi/chat/completions"

OPENAI_TOKEN = os.getenv("OPENAI_API_KEY")
OPENAI_URL_DIRECT = "https://api.openai.com/v1/chat/completions"

MODEL_NAME_LOCAL = "llama3.3"
#MODEL_NAME_LOCAL = "gpt-4o-mini"
MODEL_NAME_OPENAI = "gpt-4o-mini"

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
# LLM JUDGE FUNCTION (UNIFIED)
# ==========================================
def call_judge(prompt: str, model_name: str, is_openai: bool) -> dict:
    if is_openai:
        url = OPENAI_URL_DIRECT
        token = OPENAI_TOKEN
    else:
        url = WCSS_URL_DIRECT
        token = WCSS_TOKEN

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model_name, 
        "messages": [
            {"role": "system", "content": "You are a strict, impartial JSON-only evaluator. You must return only a valid JSON object."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,
    }
    
    if is_openai:
        payload["response_format"] = { "type": "json_object" }
    
    for attempt in range(4):
        try:
            time.sleep(0.5) 
            response = requests.post(url, headers=headers, json=payload, timeout=120.0)
            
            if response.status_code == 401:
                return {"reasoning": "Auth Error 401", "binary_correctness": None, "correctness_score": None, "conciseness": None, "faithfulness_score": None}
                
            if response.status_code == 429:
                time.sleep(5.0 * (attempt + 1))
                continue
                
            response.raise_for_status()
            raw_text = response.json()["choices"][0]["message"]["content"].strip()
            
            json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
            else:
                return json.loads(raw_text)
                
        except Exception as e:
            time.sleep(3.0)
            
    return {"reasoning": "API Error", "binary_correctness": None, "correctness_score": None, "conciseness": None, "faithfulness_score": None}

def process_single_query(item, args, is_openai_flag, model_to_use):
    """Funkcja wykonywana przez pojedynczy wątek (Worker)"""
    query_id = str(item.get("query_id", ""))
    
    if args.dataset == "squality" and query_id in EXCLUDED_SQUALITY_IDS:
        return {"status": "skipped", "data": None}

    question = item.get("query_text", "")
    golden = item.get("golden_answer", "")
    generated = item.get("predicted_answer", "")
    contexts = "\n---\n".join(item.get("retrieved_contexts", []))
    
    if "I do not know" in generated and not item.get("retrieved_contexts"):
        eval_result = {
            "reasoning": "Model correctly admitted lack of knowledge when no context was provided.",
            "binary_correctness": 0,
            "correctness_score": 1, 
            "conciseness": 1,
            "faithfulness_score": 1.0 
        }
    else:
        judge_prompt = f"""
You are an expert, impartial evaluator judging a Retrieval-Augmented Generation (RAG) system.
Evaluate the Generated Answer against four distinct criteria.

Data:
[QUESTION]: {question}
[GOLDEN ANSWER]: {golden}
[RETRIEVED CONTEXT]: {contexts}
[GENERATED ANSWER]: {generated}

IMPORTANT NOTE: 
The [GOLDEN ANSWER] can contain multiple valid reference summaries provided by different annotators. 
You MUST evaluate the [GENERATED ANSWER] against the SINGLE reference answer that is most similar to it. 
DO NOT penalize the Generated Answer in Task 1 and 2 for missing information that belongs to the other alternative reference answers.


Task 1: BINARY CORRECTNESS (0 or 1)
Does the Generated Answer contain the core correct information required by the Golden Answer?
1 - Yes, the core truth is present.
0 - No, it is entirely incorrect or missing the core fact.

Task 2: SCALED CORRECTNESS (1-5)
Compare the Generated Answer against the Golden Answer for nuance and completeness.
1 - Completely wrong.
2 - Mostly incorrect, but has a tiny fragment of truth.
3 - Partially correct. Misses details.
4 - Mostly correct. Captures the main point but misses minor nuances.
5 - Perfectly correct and complete.

Task 3: CONCISENESS (0 or 1)
Is the Generated Answer free of unnecessary rambling, repetitive text, or irrelevant information?
1 - Yes, it is concise and to the point.
0 - No, it is overly verbose, bloated, or includes irrelevant filler.

Task 4: PROPORTIONAL FAITHFULNESS (0.0 to 1.0)
Identify all independent claims/sentences in the Generated Answer. Check if EACH claim is fully supported by the [RETRIEVED CONTEXT].
Calculate the ratio of supported claims to the total number of claims.
Output a float between 0.0 (pure hallucination) and 1.0 (perfectly faithful).
Example: If 3 out of 4 sentences are supported by context, output 0.75.

Output Format:
You MUST return ONLY a valid JSON object, without any markdown formatting or extra text.
{{
  "reasoning": "Briefly explain the justification for the scores.",
  "binary_correctness": <int 0 or 1>,
  "correctness_score": <int 1-5>,
  "conciseness": <int 0 or 1>,
  "faithfulness_score": <float 0.0 to 1.0>
}}
"""
        eval_result = call_judge(judge_prompt, model_name=model_to_use, is_openai=is_openai_flag)

    evaluated_data = item.copy()
    evaluated_data["evaluation"] = eval_result
    return {"status": "success", "data": evaluated_data}


def setup_argparse():
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge Evaluation (Multithreaded with Resume)")
    parser.add_argument("--system", type=str, choices=["naive", "raptor", "lightrag", "sirerag", "graphrag", "adaptive_lightrag"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--chunk_size", type=int, required=True)
    parser.add_argument("--max_tokens", type=int, default=12000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--eval_limit", type=int, default=None)
    parser.add_argument("--api", type=str, choices=["wcss", "openai"], default="wcss")
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel requests to API")
    parser.add_argument("--graphrag_method", type=str, choices=["local", "global"], default="local",
                        help="GraphRAG query method used during generation (only used when --system graphrag)")
    parser.add_argument("--lightrag_mode", type=str, choices=["hybrid", "local", "global", "mix"], default="hybrid",
                        help="LightRAG retrieval mode used during generation (only used when --system lightrag)")
    parser.add_argument("--index_suffix", type=str, default=None,
                        help="Suffix used during generation, e.g. '_v2'")
    return parser.parse_args()

def main():
    args = setup_argparse()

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
    input_path = Path(f"results/generation/{args.dataset}") / input_filename

    output_dir = Path(f"results/llm_judge/{args.dataset}")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{system_tag}_judged_{args.api}_{args.dataset}_{args.split}_{args.chunk_size}_tokens{args.max_tokens}{limit_suffix}{idx_suffix}.json"

    averages_dir = Path(f"results/llm_judge/{args.dataset}/averages")
    averages_dir.mkdir(parents=True, exist_ok=True)
    averages_path = averages_dir / f"avg_{system_tag}_{args.api}_{args.dataset}_{args.split}_{args.chunk_size}_tokens{args.max_tokens}{limit_suffix}{idx_suffix}.json"

    if not input_path.exists():
        print(f"\n[ERROR] Input file not found: {input_path}")
        return

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if args.limit:
        data = data[:args.limit]
    if args.eval_limit:
        data = data[:args.eval_limit]

    # --- ZARZĄDZANIE WZNAWIANIEM (RESUME LOGIC) ---
    results = []
    skipped_queries_count = 0
    processed_ids = set()

    if output_path.exists():
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                saved_state = json.load(f)
                if "detailed_results" in saved_state:
                    results = saved_state["detailed_results"]
                    skipped_queries_count = saved_state.get("queries_skipped_due_to_filter", 0)
                    for r in results:
                        processed_ids.add(str(r.get("query_id")))
            print(f"\n[INFO] Znaleziono zapisany plik! Wznawianie od zapytania nr {len(results) + 1}...")
        except Exception as e:
            print(f"\n[WARNING] Nie udało się wczytać zapisanego pliku. Zaczynamy od nowa. Błąd: {e}")

    # Odfiltruj zapytania, które już mamy zrobione
    data_to_process = [item for item in data if str(item.get("query_id")) not in processed_ids]

    if not data_to_process:
        print("\n[INFO] Wszystkie zapytania w tym pliku zostały już ocenione! Można przejść do kolejnego systemu.")
        return

    print("\n" + "="*60)
    print(f"⚖️  LLM JUDGE EVALUATION STARTED (MULTITHREADED ⚡)")
    print(f"System:  {args.system.upper()}")
    print(f"Dataset: {args.dataset} ({args.split})")
    print(f"Workers: {args.workers} threads parallel processing")
    print(f"API:     {args.api.upper()} (Model: {MODEL_NAME_OPENAI if args.api == 'openai' else MODEL_NAME_LOCAL})")
    print(f"Queries: {len(data_to_process)} left to process (Already done: {len(results)})")
    print("="*60 + "\n")

    model_to_use = MODEL_NAME_OPENAI if args.api == "openai" else MODEL_NAME_LOCAL
    is_openai_flag = (args.api == "openai")

    # Uruchamiamy pulę wątków tylko dla NIEPRZETWORZONYCH danych
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_item = {executor.submit(process_single_query, item, args, is_openai_flag, model_to_use): item for item in data_to_process}
        
        for future in tqdm(as_completed(future_to_item), total=len(data_to_process), desc="Judging Responses"):
            res = future.result()
            
            if res["status"] == "skipped":
                skipped_queries_count += 1
            elif res["status"] == "success":
                results.append(res["data"])

                # Zapisujemy plik co 10 nowych wyników
                if len(results) % 10 == 0:
                    scores_bc = [r["evaluation"].get("binary_correctness") for r in results if isinstance(r["evaluation"].get("binary_correctness"), (int, float))]
                    scores_c = [r["evaluation"].get("correctness_score") for r in results if isinstance(r["evaluation"].get("correctness_score"), (int, float))]
                    scores_con = [r["evaluation"].get("conciseness") for r in results if isinstance(r["evaluation"].get("conciseness"), (int, float))]
                    scores_f = [r["evaluation"].get("faithfulness_score") for r in results if isinstance(r["evaluation"].get("faithfulness_score"), (int, float))]

                    temp_output = {
                        "status": "IN_PROGRESS",
                        "system": system_tag,
                        "api_used": args.api,
                        "queries_evaluated_so_far": len(results),
                        "queries_skipped_due_to_filter": skipped_queries_count,
                        "current_averages": {
                            "binary_correctness": sum(scores_bc)/len(scores_bc) if scores_bc else 0.0,
                            "correctness_1_to_5": sum(scores_c)/len(scores_c) if scores_c else 0.0,
                            "conciseness": sum(scores_con)/len(scores_con) if scores_con else 0.0,
                            "faithfulness_0_to_1": sum(scores_f)/len(scores_f) if scores_f else 0.0
                        },
                        "detailed_results": results
                    }
                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(temp_output, f, indent=4, ensure_ascii=False)


    # --- FINALNE WYLICZENIA ---
    scores_bc = [r["evaluation"].get("binary_correctness") for r in results if isinstance(r["evaluation"].get("binary_correctness"), (int, float))]
    scores_c = [r["evaluation"].get("correctness_score") for r in results if isinstance(r["evaluation"].get("correctness_score"), (int, float))]
    scores_con = [r["evaluation"].get("conciseness") for r in results if isinstance(r["evaluation"].get("conciseness"), (int, float))]
    scores_f = [r["evaluation"].get("faithfulness_score") for r in results if isinstance(r["evaluation"].get("faithfulness_score"), (int, float))]

    avg_bc = sum(scores_bc) / len(scores_bc) if scores_bc else 0.0
    avg_corr = sum(scores_c) / len(scores_c) if scores_c else 0.0
    avg_con = sum(scores_con) / len(scores_con) if scores_con else 0.0
    avg_faith = sum(scores_f) / len(scores_f) if scores_f else 0.0

    final_output = {
        "status": "COMPLETED",
        "system": system_tag,
        "dataset": args.dataset,
        "chunk_size": args.chunk_size,
        "api_used": args.api,
        "queries_evaluated": len(results),
        "queries_skipped_due_to_filter": skipped_queries_count,
        "averages": {
            "binary_correctness": avg_bc,
            "correctness_1_to_5": avg_corr,
            "conciseness": avg_con,
            "faithfulness_0_to_1": avg_faith
        },
        "detailed_results": results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_output, f, indent=4, ensure_ascii=False)
        
    avg_output = {
        "system": system_tag,
        "dataset": args.dataset,
        "chunk_size": args.chunk_size,
        "api_used": args.api,
        "queries_evaluated": len(results),
        "queries_skipped_due_to_filter": skipped_queries_count,
        "averages": {
            "binary_correctness": avg_bc,
            "correctness_1_to_5": avg_corr,
            "conciseness": avg_con,
            "faithfulness_0_to_1": avg_faith
        }
    }
    
    with open(averages_path, 'w', encoding='utf-8') as f:
        json.dump(avg_output, f, indent=4, ensure_ascii=False)

    print(f"\n[SUMMARY] Evaluated: {len(results)} queries using {args.api.upper()}")
    print(f"          Skipped:   {skipped_queries_count} missing-title queries")
    print(f"          Avg Binary Correctness: {avg_bc:.2f} / 1.0")
    print(f"          Avg Correctness (1-5):  {avg_corr:.2f} / 5.0")
    print(f"          Avg Conciseness:        {avg_con:.2f} / 1.0")
    print(f"          Avg Faithfulness:       {avg_faith:.2f} / 1.0")
    print(f"[SUCCESS] Full results saved to: {output_path}")

if __name__ == "__main__":
    main()