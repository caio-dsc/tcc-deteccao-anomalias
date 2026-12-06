import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    calculate_daily_consumption,
    prepare_data,
    process_dataset,
)


def make_raw_day(n=1440, start="2007-01-01", power=1.0):
    timestamps = pd.date_range(start=start, periods=n, freq="min")
    return pd.DataFrame(
        {
            "Date": timestamps.strftime("%d/%m/%Y"),
            "Time": timestamps.strftime("%H:%M:%S"),
            "Global_active_power": power,
        }
    )


def test_full_day_with_1440_unique_minutes_is_complete():
    prepared = prepare_data(make_raw_day())
    daily = calculate_daily_consumption(prepared)

    assert len(daily) == 1
    row = daily.iloc[0]
    assert row["valid_measurements"] == 1440
    assert row["unique_timestamps"] == 1440
    assert row["duplicate_measurements"] == 0
    assert row["missing_minutes"] == 0
    assert row["coverage"] == pytest.approx(1.0)
    assert row["consumption_kwh"] == pytest.approx(24.0)
    assert row["data_quality"] == "complete"


def test_missing_minute_is_reported_and_day_is_partial():
    raw = make_raw_day().drop(index=100).reset_index(drop=True)
    daily = calculate_daily_consumption(prepare_data(raw))
    row = daily.iloc[0]

    assert row["valid_measurements"] == 1439
    assert row["unique_timestamps"] == 1439
    assert row["missing_minutes"] == 1
    assert row["coverage"] == pytest.approx(1439 / 1440)
    assert row["data_quality"] == "partial"


def test_repeated_minute_is_flagged_not_silently_deduplicated():
    raw = make_raw_day()
    duplicate = raw.iloc[[100]].copy()
    duplicate["Global_active_power"] = 2.0
    raw = pd.concat([raw, duplicate], ignore_index=True)

    prepared = prepare_data(raw)
    daily = calculate_daily_consumption(prepared)
    row = daily.iloc[0]

    assert len(prepared) == 1441
    assert row["valid_measurements"] == 1441
    assert row["unique_timestamps"] == 1440
    assert row["duplicate_measurements"] == 1
    assert row["missing_minutes"] == 0
    assert row["coverage"] == pytest.approx(1.0)
    assert row["data_quality"] == "partial"
    # O segundo registro permanece no somatório, mas o dia é excluído
    # dos detectores por não estar classificado como completo.
    assert row["consumption_kwh"] == pytest.approx(24.0 + 2.0 / 60.0)


def test_invalid_datetime_and_invalid_power_are_removed_and_audited():
    raw = make_raw_day()
    raw["Global_active_power"] = raw["Global_active_power"].astype(object)
    raw.loc[0, "Date"] = "data-invalida"
    raw.loc[1, "Global_active_power"] = "?"
    raw.loc[2, "Global_active_power"] = -0.5
    raw.loc[3, "Global_active_power"] = np.inf

    prepared = prepare_data(raw)
    audit = prepared.attrs["quality_audit"]

    assert len(prepared) == 1436
    assert audit["raw_records"] == 1440
    assert audit["invalid_datetime_records"] == 1
    assert audit["invalid_power_records"] == 3
    assert audit["removed_records"] == 4
    assert audit["valid_records"] == 1436


def test_zero_power_is_valid_measurement():
    raw = make_raw_day(n=1440, power=0.0)
    prepared = prepare_data(raw)
    daily = calculate_daily_consumption(prepared)

    assert daily.iloc[0]["valid_measurements"] == 1440
    assert daily.iloc[0]["consumption_kwh"] == pytest.approx(0.0)
    assert daily.iloc[0]["data_quality"] == "complete"


def test_missing_required_columns_raise_clear_error():
    with pytest.raises(ValueError, match="Global_active_power"):
        prepare_data(pd.DataFrame({"Date": ["01/01/2007"], "Time": ["00:00:00"]}))


def test_empty_prepared_data_returns_empty_daily_schema():
    empty = pd.DataFrame(
        {
            "datetime": pd.Series(dtype="datetime64[ns]"),
            "Global_active_power": pd.Series(dtype="float64"),
        }
    )
    daily = calculate_daily_consumption(empty)

    assert daily.empty
    assert list(daily.columns) == [
        "date",
        "consumption_kwh",
        "valid_measurements",
        "coverage",
        "data_quality",
        "unique_timestamps",
        "duplicate_measurements",
        "missing_minutes",
    ]


def test_process_dataset_writes_csv_and_preserves_audit(tmp_path):
    raw_path = tmp_path / "raw.txt"
    output_path = tmp_path / "processed" / "daily.csv"
    make_raw_day().to_csv(raw_path, sep=";", index=False)

    daily = process_dataset(raw_path, output_path)

    assert output_path.is_file()
    saved = pd.read_csv(output_path)
    assert len(saved) == 1
    assert "unique_timestamps" in saved.columns
    assert daily.attrs["quality_audit"]["raw_records"] == 1440


def test_calculation_rejects_negative_and_non_finite_power_even_if_not_prepared():
    data = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                ["2007-01-01 00:00:00", "2007-01-01 00:01:00", "2007-01-01 00:02:00"]
            ),
            "Global_active_power": [1.0, -1.0, np.inf],
        }
    )
    daily = calculate_daily_consumption(data)

    assert len(daily) == 1
    assert daily.iloc[0]["valid_measurements"] == 1
    assert daily.iloc[0]["consumption_kwh"] == pytest.approx(1 / 60)
    assert daily.iloc[0]["data_quality"] == "partial"



def test_day_with_no_valid_power_is_preserved_as_partial():
    raw = make_raw_day(n=1440, start="2007-01-01")
    raw["Global_active_power"] = "?"

    prepared = prepare_data(raw)
    assert prepared.empty
    daily = calculate_daily_consumption(prepared)

    assert len(daily) == 1
    row = daily.iloc[0]
    assert row["date"] == pd.Timestamp("2007-01-01").date()
    assert pd.isna(row["consumption_kwh"])
    assert row["valid_measurements"] == 0
    assert row["unique_timestamps"] == 0
    assert row["duplicate_measurements"] == 0
    assert row["missing_minutes"] == 1440
    assert row["coverage"] == pytest.approx(0.0)
    assert row["data_quality"] == "partial"


def test_calendar_days_missing_from_input_rows_are_added_as_partial():
    first = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2007-01-01 00:00:00"]),
            "Global_active_power": [1.0],
        }
    )
    third = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2007-01-03 00:00:00"]),
            "Global_active_power": [1.0],
        }
    )
    prepared = pd.concat([first, third], ignore_index=True)
    daily = calculate_daily_consumption(prepared)

    assert daily["date"].astype(str).tolist() == [
        "2007-01-01",
        "2007-01-02",
        "2007-01-03",
    ]
    missing_day = daily.iloc[1]
    assert pd.isna(missing_day["consumption_kwh"])
    assert missing_day["valid_measurements"] == 0
    assert missing_day["coverage"] == pytest.approx(0.0)
    assert missing_day["data_quality"] == "partial"
