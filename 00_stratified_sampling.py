import pandas as pd
import json
import argparse
from pathlib import Path

def setup_argparse():
    parser = argparse.ArgumentParser(description="Perform stratified sampling on QA datasets.")
    parser.add_argument("--dataset", type=str, required=True, choices=["2wiki", "literaryqa"], help="Name of the dataset")
    parser.add_argument("--split", type=str, required=True, choices=["dev", "test"], help="Dataset split (dev or test)")
    parser.add_argument("--sample_size", type=int, default=400, help="Total number of queries to sample")
    parser.add_argument("--random_seed", type=int, default=4, help="Random seed for reproducibility")
    return parser.parse_args()

def main():
    args = setup_argparse()
    
    # 1. Konfiguracja ścieżek i kluczy w zależności od zbioru danych
    base_dir = Path(f"data/processed/{args.dataset}/{args.split}")
    
    if args.dataset == "literaryqa":
        input_filename = "queries_categorized.jsonl"
        strata_key = "reasoning_category"
    elif args.dataset == "2wiki":
        input_filename = "queries.jsonl"
        strata_key = "question_type"
        
    input_path = base_dir / input_filename
    
    if not input_path.exists():
        print(f"\n[ERROR] Nie znaleziono pliku wejściowego: {input_path}")
        return

    # 2. Wczytanie danych z pliku JSONL
    print(f"\n[INFO] Wczytywanie danych z {input_path}...")
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    print(f"[INFO] Rozmiar oryginalnego zbioru: {len(df)} zapytań")

    # 3. Ekstrakcja typu pytania z metadanych
    if 'metadata' in df.columns:
        df['strata_col'] = df['metadata'].apply(lambda x: x.get(strata_key) if isinstance(x, dict) else 'unknown')
    else:
        print(f"[WARNING] Brak kolumny 'metadata'. Nie można wykonać stratyfikacji po kluczu '{strata_key}'.")
        return

    # 4. Czyszczenie danych (Usuwanie błędów API)
    if args.dataset == "literaryqa":
        errors_count = len(df[df['strata_col'] == 'Error'])
        if errors_count > 0:
            print(f"[INFO] Usuwanie {errors_count} zapytań oznaczonych jako 'Error'...")
            df = df[df['strata_col'] != 'Error']

    total_valid = len(df)
    print("\n[INFO] Oryginalny rozkład kategorii (po czyszczeniu):")
    print(df['strata_col'].value_counts(normalize=True).apply(lambda x: f"{x*100:.2f}%"))

    # 5. Stratyfikacja i losowanie (Stratified Sampling)
    print(f"\n[INFO] Wykonywanie losowania warstwowego (próba = {args.sample_size} zapytań)...")
    try:
        # Obliczamy dokładną liczbę próbek dla każdej warstwy
        sampled_df = df.groupby('strata_col', group_keys=False).apply(
            lambda x: x.sample(n=int(round(len(x) / total_valid * args.sample_size)), random_state=args.random_seed)
        )
    except ValueError as e:
         print(f"\n[ERROR] Błąd podczas stratyfikacji: {e}")
         return

    # Korekta ewentualnych braków po zaokrągleniach matematycznych
    current_size = len(sampled_df)
    if current_size < args.sample_size:
        needed = args.sample_size - current_size
        remaining_df = df.drop(sampled_df.index)
        extra_samples = remaining_df.sample(n=needed, random_state=args.random_seed)
        sampled_df = pd.concat([sampled_df, extra_samples])
    elif current_size > args.sample_size:
        excess = current_size - args.sample_size
        drop_indices = sampled_df.sample(n=excess, random_state=args.random_seed).index
        sampled_df = sampled_df.drop(drop_indices)

    print(f"[INFO] Rozmiar wygenerowanej próby: {len(sampled_df)} zapytań")
    print("\n[INFO] Rozkład kategorii w wygenerowanej próbie:")
    print(sampled_df['strata_col'].value_counts(normalize=True).apply(lambda x: f"{x*100:.2f}%"))

    # 6. Zapisanie do nowego pliku JSONL
    output_filename = f"queries_{args.sample_size}_stratified.jsonl"
    output_path = base_dir / output_filename
    
    # Usuwamy kolumnę pomocniczą przed zapisem
    sampled_data = sampled_df.drop(columns=['strata_col']).to_dict(orient='records')
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in sampled_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"\n[SUCCESS] Zapisano wylosowaną próbę do: {output_path}")

if __name__ == "__main__":
    main()