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

    return prepared


def calculate_daily_consumption(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega as medições por data e calcula indicadores de qualidade.

    ``valid_measurements`` conta registros válidos recebidos. Já
    ``unique_timestamps`` conta minutos distintos, após normalização para
    minuto. A cobertura usa minutos distintos e é limitada a 100%.

    Um dia só é ``complete`` quando contém exatamente 1.440 minutos distintos
    e nenhum timestamp repetido. Dias incompletos ou com timestamps ambíguos
    recebem ``partial`` e, assim, são ignorados pelos detectores que já filtram
    por ``data_quality == 'complete'``.

    Registros repetidos são preservados no somatório de energia. Isso evita
    descartar automaticamente uma possível hora repetida por horário de verão;
    o dia, porém, fica marcado como parcial para não entrar silenciosamente na
    detecção estatística.
    """
    _require_columns(df, REQUIRED_PREPARED_COLUMNS, "dados preparados")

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
        return pd.DataFrame(columns=DAILY_COLUMNS)

    data["datetime"] = data["datetime"].dt.floor("min")
    data["date"] = data["datetime"].dt.date
    data["energy_kwh"] = data["Global_active_power"] / 60.0

    daily = (
        data.groupby("date", sort=True)
        .agg(
            consumption_kwh=("energy_kwh", "sum"),
            valid_measurements=("Global_active_power", "size"),
            unique_timestamps=("datetime", "nunique"),
        )
        .reset_index()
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

    # Mantém a ordem das colunas antigas e acrescenta os novos diagnósticos.
    return daily[DAILY_COLUMNS]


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
