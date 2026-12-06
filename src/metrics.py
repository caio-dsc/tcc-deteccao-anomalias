"""Métricas binárias para avaliação de detectores de anomalias."""

import numpy as np
import pandas as pd


def _to_binary(values, name: str) -> pd.Series:
    series = pd.Series(values).reset_index(drop=True)
    if series.isna().any():
        raise ValueError(f"{name} contém valores ausentes.")

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or not numeric.isin([0, 1]).all():
        raise ValueError(f"{name} deve conter apenas valores binários (0/1 ou bool).")
    return numeric.astype(bool)


def confusion_counts(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Calcula TP, FP, TN e FN e valida o alinhamento das entradas."""
    yt = _to_binary(y_true, "y_true")
    yp = _to_binary(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise ValueError(
            f"y_true e y_pred devem ter o mesmo tamanho ({len(yt)} != {len(yp)})."
        )

    tp = int((yt & yp).sum())
    fp = int((~yt & yp).sum())
    tn = int((~yt & ~yp).sum())
    fn = int((yt & ~yp).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def precision(tp: int, fp: int) -> float:
    denominator = tp + fp
    return 0.0 if denominator == 0 else tp / denominator


def recall(tp: int, fn: int) -> float:
    denominator = tp + fn
    return 0.0 if denominator == 0 else tp / denominator


def f1_score(p: float, r: float) -> float:
    denominator = p + r
    return 0.0 if denominator == 0 else 2 * p * r / denominator


def false_positive_rate(fp: int, tn: int) -> float:
    denominator = fp + tn
    return 0.0 if denominator == 0 else fp / denominator
