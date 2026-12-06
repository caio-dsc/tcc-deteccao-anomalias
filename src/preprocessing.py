"""Pré-processamento e agregação diária do consumo residencial de energia.

A base original possui resolução nominal de um minuto. Como os timestamps são
locais e não carregam informação explícita de fuso horário, registros que
compartilham o mesmo minuto são preservados e sinalizados como ambíguos, em
vez de serem removidos automaticamente (por exemplo, em uma transição de
horário de verão).
"""

from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_MINUTES_PER_DAY = 1440
REQUIRED_RAW_COLUMNS = {"Date", "Time", "Global_active_power"}
REQUIRED_PREPARED_COLUMNS = {"datetime", "Global_active_power"}

DAILY_COLUMNS = [
    "date",
    "consumption_kwh",
    "valid_measurements",
    "coverage",
    "data_quality",
    "unique_timestamps",
    "duplicate_measurements",
    "missing_minutes",
]


def _require_columns(df: pd.DataFrame, required: set[str], context: str) -> None:
    """Falha com uma mensagem clara quando faltam colunas obrigatórias."""
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            f"Colunas obrigatórias ausentes em {context}: {', '.join(missing)}"
        )


def load_raw_data(file_path: str | Path) -> pd.DataFrame:
    """Carrega o arquivo bruto da UCI (separador ';' e ausências marcadas '?')."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")

    return pd.read_csv(
        path,
        sep=";",
        na_values="?",
        low_memory=False,
    )


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Valida e prepara as medições em nível de minuto.

    Regras:
    - exige Date, Time e Global_active_power;
    - converte data/hora e potência para tipos utilizáveis;
    - remove registros sem timestamp válido, potência ausente/não finita ou
      potência negativa;
    - normaliza os timestamps para a resolução de minuto;
    - preserva timestamps repetidos, pois sem fuso horário não é possível
      distinguir com segurança duplicatas de importação de horas repetidas
      em transições de horário de verão.

    Um resumo das linhas removidas e dos timestamps repetidos fica disponível
    em ``prepared.attrs['quality_audit']``.
    """
    _require_columns(df, REQUIRED_RAW_COLUMNS, "dados brutos")

    prepared = df.copy()

    date_text = prepared["Date"].astype("string").str.strip()
    time_text = prepared["Time"].astype("string").str.strip()
    datetime_text = date_text.str.cat(time_text, sep=" ")
    parsed_datetime = pd.to_datetime(
        datetime_text,
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )

    power = pd.to_numeric(
        prepared["Global_active_power"],
        errors="coerce",
    )
    power_values = power.to_numpy(dtype="float64", na_value=np.nan)
    valid_power = np.isfinite(power_values) & (power_values >= 0)
    valid_datetime = parsed_datetime.notna().to_numpy()
    valid_record = valid_datetime & valid_power

    audit = {
        "raw_records": int(len(prepared)),
        "invalid_datetime_records": int((~valid_datetime).sum()),
        "invalid_power_records": int((valid_datetime & ~valid_power).sum()),
        "removed_records": int((~valid_record).sum()),
    }

    prepared = prepared.loc[valid_record].copy()
    prepared["datetime"] = parsed_datetime.loc[valid_record].dt.floor("min")
    prepared["Global_active_power"] = power.loc[valid_record].astype(float)
    prepared = prepared.sort_values("datetime", kind="stable").reset_index(drop=True)

    audit["valid_records"] = int(len(prepared))
    audit["duplicate_timestamp_records"] = int(
        prepared.duplicated(subset=["datetime"], keep="first").sum()
    )
    prepared.attrs["quality_audit"] = audit

    # Guarda o calendário antes de remover medições sem potência.
    valid_calendar_timestamps = parsed_datetime.loc[parsed_datetime.notna()]
    if valid_calendar_timestamps.empty:
        calendar_dates = []
    else:
        calendar_dates = pd.date_range(
            valid_calendar_timestamps.min().normalize(),
            valid_calendar_timestamps.max().normalize(),
            freq="D",
        ).date.tolist()
    prepared.attrs["calendar_dates"] = calendar_dates

    return prepared


def calculate_daily_consumption(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega medições e preserva todas as datas do intervalo observado.

    Dias sem qualquer medição válida permanecem na saída como parciais, com
    consumo ausente (NaN), cobertura zero e 1.440 minutos ausentes. Eles não
    são interpretados como dias de consumo zero.
    """
    _require_columns(df, REQUIRED_PREPARED_COLUMNS, "dados preparados")

    # Usa o calendário capturado antes da filtragem da potência. Para entradas
    # preparadas manualmente, deriva o intervalo dos timestamps disponíveis.
    calendar_dates = df.attrs.get("calendar_dates")
    if calendar_dates:
        date_values = pd.to_datetime(
            pd.Series(calendar_dates),
            errors="coerce",
        ).dropna()
    else:
        date_values = pd.to_datetime(
            df["datetime"],
            errors="coerce",
        ).dropna()

    if date_values.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    calendar_index = pd.date_range(
        date_values.min().normalize(),
        date_values.max().normalize(),
        freq="D",
    ).date

    data = df[["datetime", "Global_active_power"]].copy()
    data["datetime"] = pd.to_datetime(data["datetime"], errors="coerce")
    data["Global_active_power"] = pd.to_numeric(
        data["Global_active_power"],
        errors="coerce",
    )

    power_values = data["Global_active_power"].to_numpy(
        dtype="float64",
        na_value=np.nan,
    )
    valid = (
        data["datetime"].notna().to_numpy()
        & np.isfinite(power_values)
        & (power_values >= 0)
    )
    data = data.loc[valid].copy()

    if data.empty:
        daily = pd.DataFrame(
            columns=[
                "consumption_kwh",
                "valid_measurements",
                "unique_timestamps",
            ],
            index=pd.Index([], name="date"),
        )
    else:
        data["datetime"] = data["datetime"].dt.floor("min")
        data["date"] = data["datetime"].dt.date
        data["energy_kwh"] = data["Global_active_power"] / 60.0

        daily = data.groupby("date", sort=True).agg(
            consumption_kwh=("energy_kwh", "sum"),
            valid_measurements=("Global_active_power", "size"),
            unique_timestamps=("datetime", "nunique"),
        )

    daily = daily.reindex(calendar_index)
    daily.index.name = "date"
    daily["valid_measurements"] = (
        daily["valid_measurements"].fillna(0).astype(int)
    )
    daily["unique_timestamps"] = (
        daily["unique_timestamps"].fillna(0).astype(int)
    )
    daily["duplicate_measurements"] = (
        daily["valid_measurements"] - daily["unique_timestamps"]
    )
    daily["missing_minutes"] = (
        EXPECTED_MINUTES_PER_DAY - daily["unique_timestamps"]
    ).clip(lower=0)
    daily["coverage"] = (
        daily["unique_timestamps"] / EXPECTED_MINUTES_PER_DAY
    ).clip(upper=1.0)

    is_complete = (
        daily["unique_timestamps"].eq(EXPECTED_MINUTES_PER_DAY)
        & daily["duplicate_measurements"].eq(0)
    )
    daily["data_quality"] = np.where(is_complete, "complete", "partial")

    # Datas sem valores válidos ficam com consumption_kwh = NaN.
    return daily.reset_index()[DAILY_COLUMNS]

def process_dataset(
    input_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """Executa o pipeline e grava o CSV diário, criando a pasta de destino."""
    raw = load_raw_data(input_path)
    prepared = prepare_data(raw)
    quality_audit = prepared.attrs.get("quality_audit", {}).copy()

    daily = calculate_daily_consumption(prepared)
    daily.attrs["quality_audit"] = quality_audit

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(destination, index=False)

    return daily
