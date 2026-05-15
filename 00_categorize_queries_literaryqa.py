import json
import os
from collections import Counter
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ==========================================
# KONFIGURACJA
# ==========================================
INPUT_FILE = "data/processed/literaryqa/test/queries.jsonl"
OUTPUT_FILE = "data/processed/literaryqa/test/queries_categorized.jsonl"

WCSS_TOKEN = os.getenv("WCSS_API_TOKEN") 
# Uwaga inżynierska: w base_url podajemy ścieżkę do endpointu bazowego,
# klient OpenAI sam doda końcówkę /chat/completions pod spodem.
WCSS_URL = "https://services.clarin-pl.eu/api/v1/oapi" 
MODEL_NAME = "llama3.3"

# Inicjalizacja klienta skazująca na Twój własny serwer (WCSS)
client = OpenAI(
    api_key=WCSS_TOKEN,
    base_url=WCSS_URL
)

SYSTEM_PROMPT = """You are an expert literature researcher categorizing reading comprehension questions.
Read the provided question and classify it into EXACTLY ONE of the following four categories:

1. Factual: Questions about specific people, places, times, names, or objects.
2. Causal: Questions about why someone did something, motivations, or reasons behind events.
3. Thematic: Questions about the overall meaning, abstract concepts, or summarizing the narrative.
4. Procedural: Questions about how something happened, the manner of an action, or step-by-step events.

You must reply with ONLY the category name (Factual, Causal, Thematic, or Procedural). Do not add any punctuation, markdown, or explanation."""

def classify_question(question: str) -> str:
    """Wysyła zapytanie do lokalnego LLM i zwraca oczyszczoną kategorię."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question}"}
            ],
            temperature=0.0, # Zero gwarantuje deterministyczne, powtarzalne wyniki
            max_tokens=10
        )
        
        # Oczyszczanie odpowiedzi
        raw_category = response.choices[0].message.content.strip().replace(".", "")
        
        # Normalizacja do znanych kluczy
        if "Factual" in raw_category: return "Factual"
        if "Causal" in raw_category: return "Causal"
        if "Thematic" in raw_category: return "Thematic"
        if "Procedural" in raw_category: return "Procedural"
        
        return "Unclassified" # Fallback, jeśli model zachowa się nietypowo
        
    except Exception as e:
        print(f"\n[ERROR] Błąd API dla pytania: {question}. Błąd: {e}")
        return "Error"

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"[FATAL] Nie znaleziono pliku wejściowego: {INPUT_FILE}")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    stats = Counter()
    
    print(f"Rozpoczynam klasyfikację {len(lines)} zapytań modelem {MODEL_NAME} (przez API WCSS)...\n")

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as outfile:
        for line in tqdm(lines, desc="Kategoryzacja", unit="pytań"):
            if not line.strip():
                continue
                
            record = json.loads(line)
            question_text = record.get("contents", "")
            
            if not question_text:
                continue

            # Klasyfikacja za pomocą LLM
            category = classify_question(question_text)
            stats[category] += 1
            
            # Wstrzyknięcie nowej kategorii
            if "metadata" not in record:
                record["metadata"] = {}
            
            record["metadata"]["reasoning_category"] = category
            
            # Zapisanie zaktualizowanego rekordu
            outfile.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Wyświetlenie podsumowania
    print("\n" + "="*40)
    print(" PODSUMOWANIE KATEGORYZACJI (STATYSTYKI)")
    print("="*40)
    total_processed = sum(stats.values())
    
    for cat, count in stats.most_common():
        percentage = (count / total_processed) * 100 if total_processed > 0 else 0
        print(f" - {cat:<15}: {count:4d} ({percentage:.1f}%)")
        
    print("="*40)
    print(f"Zapisano zaktualizowane zapytania do: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()