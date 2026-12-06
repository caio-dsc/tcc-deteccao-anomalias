import numpy as np
import pandas as pd
import pytest

from src.detectors import (
    detect_zscore_rolling,
    detect_iqr,
    detect_moving_average,
)


def _make_df(consumptions, qualities=None, start="2024-01-01"):
    if qualities is None:
        qualities = ["complete"] * len(consumptions)
    dates = pd.date_range(start=start, periods=len(consumptions), freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "consumption_kwh": consumptions,
            "data_quality": qualities,
        }
    )


def test_zscore_detects_spike_using_previous_complete_observations():
    df = _make_df(
        [10, 11, 9, 10, 11, 9, 10, 100],
        qualities=["complete"] * 8,
    )
    out = detect_zscore_rolling(df, window=3, threshold=3.0)
    assert out.iloc[-1]["anomaly_zscore"]


def test_partial_days_do_not_consume_rolling_window_positions():
    df = _make_df(
        [10, 11, 9, 500, 10, 11, 9, 100],
        qualities=[
            "complete", "complete", "complete", "partial",
            "complete", "complete", "complete", "complete",
        ],
    )
    out = detect_zscore_rolling(df, window=3, threshold=3.0)
    # A janela do último dia deve usar 10, 11 e 9, ignorando o dia parcial.
    assert out.iloc[-1]["rolling_mean"] == pytest.approx(10.0)
    assert out.iloc[-1]["anomaly_zscore"]


def test_rolling_reference_can_be_kept_clean_of_injected_values():
    reference = _make_df([10, 11, 9, 10, 11, 9, 10, 10, 10])
    observed = reference.copy()
    observed.loc[7, "consumption_kwh"] = 100.0

    out = detect_moving_average(
        observed.iloc[7:].copy(),
        window=3,
        rel_threshold=0.3,
        reference_df=reference,
    )
    assert out.iloc[0]["ma_mean"] == pytest.approx(10.0)
    assert out.iloc[0]["anomaly_ma"]


def test_zscore_constant_history_does_not_create_infinite_anomalies():
    df = _make_df([10] * 10)
    out = detect_zscore_rolling(df, window=3)
    assert not out["anomaly_zscore"].any()
    assert out["zscore"].iloc[-1] == pytest.approx(0.0) or pd.isna(
        out["zscore"].iloc[-1]
    )


def test_iqr_uses_reference_distribution_not_test_outliers():
    calibration = _make_df([9, 10, 10, 11, 10, 9, 11, 10])
    evaluation = _make_df([100, 1], start="2024-02-01")
    out = detect_iqr(evaluation, k=1.5, reference_df=calibration)

    expected_q1 = calibration["consumption_kwh"].quantile(0.25)
    expected_q3 = calibration["consumption_kwh"].quantile(0.75)
    assert (out["iqr_q1"] == pytest.approx(expected_q1)).all()
    assert (out["iqr_q3"] == pytest.approx(expected_q3)).all()
    assert out["anomaly_iqr"].tolist() == [True, True]


def test_partial_days_are_not_flagged_by_any_detector():
    df = _make_df(
        [10, 11, 9, 10, 11, 9, 10, 100],
        qualities=["complete"] * 7 + ["partial"],
    )
    assert not detect_zscore_rolling(df, window=3).iloc[-1]["anomaly_zscore"]
    assert not detect_iqr(df).iloc[-1]["anomaly_iqr"]
    assert not detect_moving_average(df, window=3).iloc[-1]["anomaly_ma"]


@pytest.mark.parametrize(
    "call",
    [
        lambda df: detect_zscore_rolling(df, window=0),
        lambda df: detect_zscore_rolling(df, window=2.5),
        lambda df: detect_zscore_rolling(df, threshold=0),
        lambda df: detect_iqr(df, k=0),
        lambda df: detect_moving_average(df, window=-1),
        lambda df: detect_moving_average(df, rel_threshold=float("inf")),
    ],
)
def test_invalid_detector_parameters_raise_value_error(call):
    df = _make_df([10, 11, 9, 10, 11])
    with pytest.raises(ValueError):
        call(df)


def test_duplicate_dates_are_rejected():
    df = _make_df([10, 11, 9])
    df.loc[2, "date"] = df.loc[1, "date"]
    with pytest.raises(ValueError, match="mesma data"):
        detect_iqr(df)


def test_detector_rejects_missing_columns():
    with pytest.raises(ValueError, match="data_quality"):
        detect_iqr(pd.DataFrame({"date": ["2024-01-01"], "consumption_kwh": [10]}))
