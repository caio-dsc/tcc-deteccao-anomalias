"""Detectores estatísticos de anomalias para séries temporais diárias.

As janelas móveis são calculadas sobre observações classificadas como
completas. Dias parciais não consomem posições da janela. Quando fornecido,
`reference_df` separa os dados usados como referência dos valores avaliados,
evitando que anomalias sintéticas contaminem o histórico de comparação.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"date", "consumption_kwh", "data_quality"}


def _prepare_frame(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Valida e ordena um DataFrame diário sem descartar observações."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} deve ser um pandas.DataFrame.")

    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(
            f"Colunas obrigatórias ausentes em {name}: {', '.join(missing)}"
        )

    result = df.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    if result["date"].isna().any():
        raise ValueError(f"{name} contém datas inválidas.")

    if result["date"].duplicated().any():
        raise ValueError(f"{name} contém mais de um registro para a mesma data.")

    result["consumption_kwh"] = pd.to_numeric(
        result["consumption_kwh"], errors="coerce"
    )
    return result.sort_values("date").reset_index(drop=True)


def _validate_positive_number(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} deve ser um número positivo.") from exc

    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} deve ser um número finito maior que zero.")
    return number


def _validate_window(window: int) -> int:
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise ValueError("window deve ser um número inteiro positivo.")
    if window < 1:
        raise ValueError("window deve ser um número inteiro positivo.")
    return int(window)


def _complete_mask(frame: pd.DataFrame) -> pd.Series:
    values = frame["consumption_kwh"].to_numpy(dtype=float)
    return frame["data_quality"].eq("complete") & np.isfinite(values)


def _rolling_reference(
    reference_df: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Calcula referências usando somente dias completos anteriores."""
    reference = _prepare_frame(reference_df, "reference_df")
    mask = _complete_mask(reference)
    complete = reference.loc[mask, ["date", "consumption_kwh"]].copy()

    values = complete["consumption_kwh"].astype(float)
    complete["rolling_mean"] = (
        values.shift(1).rolling(window=window, min_periods=window).mean()
    )
    complete["rolling_std"] = (
        values.shift(1).rolling(window=window, min_periods=window).std(ddof=1)
    )
    complete["ma_mean"] = complete["rolling_mean"]
    return complete.set_index("date")


def detect_zscore_rolling(
    df: pd.DataFrame,
    window: int = 7,
    threshold: float = 3.0,
    reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Sinaliza desvios em relação à média e ao desvio-padrão anteriores.

    Args:
        df: observações a avaliar.
        window: quantidade de observações completas anteriores.
        threshold: limite mínimo para o valor absoluto do Z-score.
        reference_df: série limpa usada para calcular o histórico. Se omitida,
            o próprio df é usado como referência.
    """
    window = _validate_window(window)
    threshold = _validate_positive_number(threshold, "threshold")
    result = _prepare_frame(df, "df")
    reference = _rolling_reference(
        reference_df if reference_df is not None else result,
        window,
    )

    result["rolling_mean"] = result["date"].map(reference["rolling_mean"])
    result["rolling_std"] = result["date"].map(reference["rolling_std"])
    result["zscore"] = (
        result["consumption_kwh"] - result["rolling_mean"]
    ) / result["rolling_std"]

    valid = (
        _complete_mask(result)
        & result["rolling_mean"].notna()
        & result["rolling_std"].notna()
        & result["rolling_std"].gt(0)
        & np.isfinite(result["zscore"].to_numpy(dtype=float))
        & result["zscore"].abs().ge(threshold)
    )
    result["anomaly_zscore"] = valid.astype(bool)
    return result


def detect_iqr(
    df: pd.DataFrame,
    k: float = 1.5,
    reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Sinaliza valores fora das cercas de Tukey.

    Os quartis são calculados nos dias completos de reference_df. Se omitido,
    usa-se df (comportamento retrospectivo para análise exploratória).
    """
    k = _validate_positive_number(k, "k")
    result = _prepare_frame(df, "df")
    reference = _prepare_frame(
        reference_df if reference_df is not None else result,
        "reference_df",
    )
    reference_mask = _complete_mask(reference)
    values = reference.loc[reference_mask, "consumption_kwh"].astype(float)

    result["iqr_q1"] = np.nan
    result["iqr_q3"] = np.nan
    result["iqr_value"] = np.nan
    result["iqr_lower"] = np.nan
    result["iqr_upper"] = np.nan
    result["anomaly_iqr"] = False

    if values.empty:
        return result

    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr

    result["iqr_q1"] = q1
    result["iqr_q3"] = q3
    result["iqr_value"] = iqr
    result["iqr_lower"] = lower
    result["iqr_upper"] = upper
    valid = _complete_mask(result)
    out_of_bounds = result["consumption_kwh"].lt(lower) | result[
        "consumption_kwh"
    ].gt(upper)
    result["anomaly_iqr"] = (valid & out_of_bounds).astype(bool)
    return result


def detect_moving_average(
    df: pd.DataFrame,
    window: int = 30,
    rel_threshold: float = 0.3,
    reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Sinaliza desvios relativos à média dos dias completos anteriores.

    Args:
        df: observações a avaliar.
        window: quantidade de observações completas anteriores.
        rel_threshold: limite relativo (por exemplo, 0.30 equivale a 30%).
        reference_df: série limpa usada para calcular o histórico. Se omitida,
            o próprio df é usado como referência.
    """
    window = _validate_window(window)
    rel_threshold = _validate_positive_number(rel_threshold, "rel_threshold")
    result = _prepare_frame(df, "df")
    reference = _rolling_reference(
        reference_df if reference_df is not None else result,
        window,
    )

    result["ma_mean"] = result["date"].map(reference["ma_mean"])
    denominator = result["ma_mean"].where(result["ma_mean"].gt(0))
    result["ma_rel_dev"] = (
        result["consumption_kwh"] - result["ma_mean"]
    ).abs() / denominator

    valid = (
        _complete_mask(result)
        & result["ma_mean"].notna()
        & result["ma_mean"].gt(0)
        & result["ma_rel_dev"].ge(rel_threshold)
    )
    result["anomaly_ma"] = valid.astype(bool)
    return result
