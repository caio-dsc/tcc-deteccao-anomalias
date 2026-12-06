"""Injeção reprodutível de anomalias sintéticas em séries diárias."""

import numpy as np
import pandas as pd


def _validate_factor(factor: float, *, is_drop: bool = False) -> float:
    try:
        value = float(factor)
    except (TypeError, ValueError) as exc:
        raise ValueError("factor deve ser um número finito positivo.") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError("factor deve ser um número finito positivo.")
    if is_drop and value >= 1:
        raise ValueError("O fator de uma queda deve estar entre 0 e 1.")
    return value


def _prepare_output(df: pd.DataFrame) -> pd.DataFrame:
    required = {"consumption_kwh"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(missing)}")
    out = df.copy()
    out["consumption_kwh"] = pd.to_numeric(
        out["consumption_kwh"], errors="coerce"
    )
    if out["consumption_kwh"].isna().any():
        raise ValueError("consumption_kwh contém valores ausentes ou inválidos.")
    if not np.isfinite(out["consumption_kwh"].to_numpy(dtype=float)).all():
        raise ValueError("consumption_kwh contém valores não finitos.")
    if (out["consumption_kwh"] < 0).any():
        raise ValueError("consumption_kwh não pode conter valores negativos.")
    # Picos e quedas podem gerar valores fracionários, mesmo quando a entrada
    # original foi carregada como inteiro.
    out["consumption_kwh"] = out["consumption_kwh"].astype(float)
    return out


def _validate_index(df: pd.DataFrame, idx: int) -> None:
    if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
        raise ValueError("idx deve ser um índice inteiro.")
    if idx not in df.index:
        raise IndexError(f"Índice {idx} não existe no DataFrame.")


def inject_spike(
    df: pd.DataFrame,
    idx: int,
    factor: float = 2.0,
    label_col: str = "label",
    type_col: str = "injected_type",
) -> pd.DataFrame:
    """Multiplica o consumo de uma observação e a rotula como pico."""
    out = _prepare_output(df)
    _validate_index(out, idx)
    factor = _validate_factor(factor)
    if label_col not in out.columns:
        out[label_col] = 0
    if type_col not in out.columns:
        out[type_col] = pd.NA

    out.loc[idx, "consumption_kwh"] *= factor
    out.loc[idx, label_col] = 1
    out.loc[idx, type_col] = "spike"
    return out


def inject_drop(
    df: pd.DataFrame,
    idx: int,
    factor: float = 0.25,
    label_col: str = "label",
    type_col: str = "injected_type",
) -> pd.DataFrame:
    """Multiplica o consumo de uma observação e a rotula como queda."""
    out = _prepare_output(df)
    _validate_index(out, idx)
    factor = _validate_factor(factor, is_drop=True)
    if label_col not in out.columns:
        out[label_col] = 0
    if type_col not in out.columns:
        out[type_col] = pd.NA

    out.loc[idx, "consumption_kwh"] *= factor
    out.loc[idx, label_col] = 1
    out.loc[idx, type_col] = "drop"
    return out


def inject_anomalies(
    df: pd.DataFrame,
    n: int = 20,
    spike_ratio: float = 0.5,
    seed: int = 42,
    min_index: int = 30,
    intensity: str = "moderate",
    label_col: str = "label",
    type_col: str = "injected_type",
) -> pd.DataFrame:
    """Insere picos e quedas em dias completos, sem reposição e com seed fixa.

    intensity='moderate': fatores 1.3 (pico) e 0.7 (queda).
    intensity='strong': fatores 2.0 (pico) e 0.25 (queda).
    """
    required = {"date", "consumption_kwh", "data_quality"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(missing)}")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n deve ser um inteiro não negativo.")
    if isinstance(min_index, bool) or not isinstance(
        min_index, (int, np.integer)
    ) or min_index < 0:
        raise ValueError("min_index deve ser um inteiro não negativo.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed deve ser um inteiro não negativo.")
    if not np.isfinite(spike_ratio) or not 0 <= spike_ratio <= 1:
        raise ValueError("spike_ratio deve estar entre 0 e 1.")
    if intensity not in ("moderate", "strong"):
        raise ValueError("intensity deve ser 'moderate' ou 'strong'.")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date"].isna().any():
        raise ValueError("date contém valores inválidos.")
    out = out.sort_values("date").reset_index(drop=True)
    out["consumption_kwh"] = pd.to_numeric(
        out["consumption_kwh"], errors="coerce"
    )
    if out["consumption_kwh"].isna().any() or not np.isfinite(
        out["consumption_kwh"].to_numpy(dtype=float)
    ).all():
        raise ValueError("consumption_kwh deve conter apenas números finitos.")
    if (out["consumption_kwh"] < 0).any():
        raise ValueError("consumption_kwh não pode conter valores negativos.")
    out["consumption_kwh"] = out["consumption_kwh"].astype(float)

    out[label_col] = 0
    out[type_col] = pd.NA

    if n == 0:
        return out

    spike_factor, drop_factor = (
        (1.3, 0.7) if intensity == "moderate" else (2.0, 0.25)
    )

    complete = out["data_quality"].eq("complete")
    candidate_values = out["consumption_kwh"].to_numpy(dtype=float)
    candidate_idx = np.flatnonzero(
        complete.to_numpy() & np.isfinite(candidate_values)
    )
    candidate_idx = candidate_idx[candidate_idx >= min_index]

    if len(candidate_idx) < n:
        raise ValueError(
            "Não há dias completos elegíveis suficientes para a injeção. "
            f"Candidatos={len(candidate_idx)}; solicitados={n}. "
            "Reduza n ou min_index."
        )

    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(candidate_idx, size=int(n), replace=False)
    permutation = rng.permutation(chosen)
    n_spikes = int(round(n * spike_ratio))
    spike_idx = permutation[:n_spikes]
    drop_idx = permutation[n_spikes:]

    out.loc[spike_idx, "consumption_kwh"] *= spike_factor
    out.loc[spike_idx, label_col] = 1
    out.loc[spike_idx, type_col] = "spike"

    out.loc[drop_idx, "consumption_kwh"] *= drop_factor
    out.loc[drop_idx, label_col] = 1
    out.loc[drop_idx, type_col] = "drop"
    return out
