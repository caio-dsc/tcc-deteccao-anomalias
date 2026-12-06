"""Avaliação repetida dos detectores com protocolo temporal comum.

Os primeiros 40% dos dias completos formam o período de calibração. Os dias
restantes formam o período de teste. As anomalias são injetadas somente no
período de teste. Z-score e média móvel usam a série original completa como
histórico temporal limpo; o IQR usa apenas o período de calibração para
calcular seus quartis. Assim, todos os métodos são avaliados nos mesmos dias.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.detectors import detect_iqr, detect_moving_average, detect_zscore_rolling
from src.injection import inject_anomalies
from src.metrics import (
    confusion_counts,
    false_positive_rate,
    f1_score,
    precision,
    recall,
)

DATA_PATH = Path("data/processed/consumo_diario.csv")
OUT_DIR = Path("results")
DETAIL_CSV = OUT_DIR / "resultados_por_execucao.csv"
SUMMARY_CSV = OUT_DIR / "resultados.csv"

METRIC_COLUMNS = ("precision", "recall", "f1", "fpr")


def _evaluate(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Calcula contagens e métricas sobre exatamente as mesmas observações."""
    counts = confusion_counts(y_true, y_pred)
    p = precision(counts["tp"], counts["fp"])
    r = recall(counts["tp"], counts["fn"])
    return {
        **counts,
        "precision": p,
        "recall": r,
        "f1": f1_score(p, r),
        "fpr": false_positive_rate(counts["fp"], counts["tn"]),
    }


def _prepare_splits(
    df: pd.DataFrame,
    calibration_fraction: float,
    max_window: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = {"date", "consumption_kwh", "data_quality"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Colunas ausentes no CSV processado: {', '.join(missing)}")

    complete = df.loc[df["data_quality"].eq("complete")].copy()
    complete["date"] = pd.to_datetime(complete["date"], errors="coerce")
    complete["consumption_kwh"] = pd.to_numeric(
        complete["consumption_kwh"], errors="coerce"
    )
    complete = complete.dropna(subset=["date", "consumption_kwh"])
    complete = complete.sort_values("date").reset_index(drop=True)

    if len(complete) <= max_window:
        raise ValueError(
            f"São necessários mais de {max_window} dias completos; "
            f"foram encontrados {len(complete)}."
        )

    calibration_size = max(
        max_window,
        int(np.ceil(len(complete) * calibration_fraction)),
    )
    if calibration_size >= len(complete):
        raise ValueError(
            "O período de calibração deixa poucos dias para teste. "
            "Reduza calibration_fraction ou use mais dados completos."
        )

    calibration = complete.iloc[:calibration_size].copy()
    evaluation = complete.iloc[calibration_size:].copy()
    return complete, calibration, evaluation


def run_experiments(
    data: pd.DataFrame,
    n_runs: int = 30,
    base_seed: int = 42,
    n_anomalies: int = 40,
    spike_ratio: float = 0.5,
    intensity: str = "moderate",
    calibration_fraction: float = 0.4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa múltiplas sementes e retorna resultados detalhados e resumo."""
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs < 2:
        raise ValueError("n_runs deve ser um inteiro igual ou maior que 2.")
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction deve estar entre 0 e 1.")
    if isinstance(n_anomalies, bool) or not isinstance(n_anomalies, int) or n_anomalies < 1:
        raise ValueError("n_anomalies deve ser um inteiro positivo.")
    if not 0 <= spike_ratio <= 1:
        raise ValueError("spike_ratio deve estar entre 0 e 1.")
    if intensity not in {"moderate", "strong"}:
        raise ValueError("intensity deve ser 'moderate' ou 'strong'.")

    clean_complete, calibration, evaluation_base = _prepare_splits(
        data,
        calibration_fraction=calibration_fraction,
        max_window=30,
    )
    if len(evaluation_base) < n_anomalies:
        raise ValueError(
            f"O período de teste possui {len(evaluation_base)} dias, "
            f"mas foram solicitadas {n_anomalies} anomalias."
        )

    detailed_rows: list[dict] = []
    configurations = [
        ("Z-score móvel", "zscore_rolling", {"window": 7, "threshold": 3.0}),
        ("Z-score móvel", "zscore_rolling", {"window": 30, "threshold": 3.0}),
        ("IQR", "iqr", {"k": 1.5}),
        ("Média móvel", "moving_average", {"window": 7, "rel_threshold": 0.3}),
        ("Média móvel", "moving_average", {"window": 30, "rel_threshold": 0.3}),
    ]

    for run_number in range(n_runs):
        seed = base_seed + run_number
        test = inject_anomalies(
            evaluation_base,
            n=n_anomalies,
            spike_ratio=spike_ratio,
            seed=seed,
            min_index=0,
            intensity=intensity,
        )
        y_true = test["label"].astype(bool)

        for display_name, method, params in configurations:
            if method == "zscore_rolling":
                output = detect_zscore_rolling(
                    test,
                    window=params["window"],
                    threshold=params["threshold"],
                    reference_df=clean_complete,
                )
                prediction = output["anomaly_zscore"]
            elif method == "iqr":
                output = detect_iqr(
                    test,
                    k=params["k"],
                    reference_df=calibration,
                )
                prediction = output["anomaly_iqr"]
            else:
                output = detect_moving_average(
                    test,
                    window=params["window"],
                    rel_threshold=params["rel_threshold"],
                    reference_df=clean_complete,
                )
                prediction = output["anomaly_ma"]

            metrics = _evaluate(y_true, prediction)
            detailed_rows.append(
                {
                    "run": run_number + 1,
                    "seed": seed,
                    "method": display_name,
                    "configuration": ", ".join(
                        f"{key}={value}" for key, value in params.items()
                    ),
                    "calibration_records": len(calibration),
                    "evaluation_records": len(test),
                    "injected_anomalies": int(y_true.sum()),
                    **metrics,
                }
            )

    detailed = pd.DataFrame(detailed_rows)
    summary_rows: list[dict] = []
    for (method, configuration), group in detailed.groupby(
        ["method", "configuration"], sort=False
    ):
        row = {
            "method": method,
            "configuration": configuration,
            "runs": int(group["run"].nunique()),
            "calibration_records": int(group["calibration_records"].iloc[0]),
            "evaluation_records": int(group["evaluation_records"].iloc[0]),
            "injected_anomalies_per_run": int(group["injected_anomalies"].iloc[0]),
        }
        for metric in METRIC_COLUMNS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).sort_values(
        ["f1_mean", "precision_mean", "recall_mean"],
        ascending=False,
    ).reset_index(drop=True)
    return detailed, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara detectores estatísticos em execuções com sementes diferentes."
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--anomalies", type=int, default=40)
    parser.add_argument("--spike-ratio", type=float, default=0.5)
    parser.add_argument(
        "--intensity", choices=("moderate", "strong"), default="moderate"
    )
    parser.add_argument("--calibration-fraction", type=float, default=0.4)
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {args.data}. Execute python process_data.py primeiro."
        )

    data = pd.read_csv(args.data)
    detailed, summary = run_experiments(
        data,
        n_runs=args.runs,
        base_seed=args.seed,
        n_anomalies=args.anomalies,
        spike_ratio=args.spike_ratio,
        intensity=args.intensity,
        calibration_fraction=args.calibration_fraction,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(DETAIL_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)

    print("\n=== AVALIAÇÃO REPETIDA DOS DETECTORES ===")
    print(f"Base: {args.data}")
    print(f"Execuções: {args.runs}")
    print(f"Calibração: {summary['calibration_records'].iloc[0]} dias completos")
    print(f"Teste: {summary['evaluation_records'].iloc[0]} dias completos")
    print(f"Resultados por execução: {DETAIL_CSV}")
    print(f"Resumo (média e desvio-padrão): {SUMMARY_CSV}\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
