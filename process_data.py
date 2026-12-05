"""Executa o pré-processamento do dataset de consumo residencial."""

from src.preprocessing import process_dataset

INPUT_PATH = "data/raw/household_power_consumption.txt"
OUTPUT_PATH = "data/processed/consumo_diario.csv"


if __name__ == "__main__":
    daily = process_dataset(INPUT_PATH, OUTPUT_PATH)
    audit = daily.attrs.get("quality_audit", {})

    print("Processamento concluído!")
    print(f"Registros brutos: {audit.get('raw_records', 'N/D')}")
    print(f"Registros válidos: {audit.get('valid_records', 'N/D')}")
    print(f"Registros descartados: {audit.get('removed_records', 'N/D')}")
    print(
        "Registros com timestamp repetido: "
        f"{audit.get('duplicate_timestamp_records', 'N/D')}"
    )
    print(f"Dias processados: {len(daily)}")

    if not daily.empty:
        complete_days = int(daily["data_quality"].eq("complete").sum())
        partial_days = int(daily["data_quality"].eq("partial").sum())
        days_with_duplicates = int(daily["duplicate_measurements"].gt(0).sum())

        print(f"Dias completos: {complete_days}")
        print(f"Dias parciais ou ambíguos: {partial_days}")
        print(f"Dias com timestamps repetidos: {days_with_duplicates}")
        print(f"Arquivo gerado: {OUTPUT_PATH}")
        print("\nPrimeiros registros:")
        print(daily.head().to_string(index=False))
    else:
        print("Nenhum registro válido foi encontrado no arquivo de entrada.")
