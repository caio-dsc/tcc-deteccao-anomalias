import numpy as np
import pandas as pd
import pytest

from run_experiments import run_experiments


def _make_daily_data(n=180):
    day = np.arange(n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "consumption_kwh": 20 + 2 * np.sin(day / 8) + 0.3 * np.cos(day / 3),
            "data_quality": "complete",
        }
    )


def test_repeated_experiment_uses_same_test_set_for_every_detector():
    detailed, summary = run_experiments(
        _make_daily_data(),
        n_runs=3,
        base_seed=100,
        n_anomalies=8,
        calibration_fraction=0.4,
    )

    assert len(detailed) == 3 * 5
    assert detailed["evaluation_records"].nunique() == 1
    assert detailed["calibration_records"].nunique() == 1
    assert (detailed["injected_anomalies"] == 8).all()
    assert len(summary) == 5
    assert (summary["runs"] == 3).all()
    for metric in ("precision", "recall", "f1", "fpr"):
        assert f"{metric}_mean" in summary.columns
        assert f"{metric}_std" in summary.columns
        assert summary[f"{metric}_std"].notna().all()


def test_experiment_rejects_one_run_because_variability_needs_repetition():
    with pytest.raises(ValueError, match="igual ou maior que 2"):
        run_experiments(_make_daily_data(), n_runs=1, n_anomalies=5)


def test_experiment_rejects_too_many_injected_anomalies():
    with pytest.raises(ValueError, match="período de teste"):
        run_experiments(
            _make_daily_data(60),
            n_runs=2,
            n_anomalies=40,
            calibration_fraction=0.5,
        )
