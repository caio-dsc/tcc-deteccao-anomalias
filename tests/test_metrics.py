import pandas as pd
import pytest

from src.metrics import (
    confusion_counts,
    precision,
    recall,
    f1_score,
    false_positive_rate,
)


def test_confusion_counts_basic_case():
    y_true = pd.Series([1, 1, 0, 0])
    y_pred = pd.Series([1, 0, 1, 0])
    counts = confusion_counts(y_true, y_pred)
    assert counts == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}


def test_confusion_counts_accepts_boolean_inputs():
    counts = confusion_counts(
        pd.Series([True, False, True]),
        pd.Series([True, True, False]),
    )
    assert counts == {"tp": 1, "fp": 1, "tn": 0, "fn": 1}


def test_confusion_counts_rejects_different_lengths():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        confusion_counts([1, 0], [1])


def test_confusion_counts_rejects_non_binary_and_missing_values():
    with pytest.raises(ValueError, match="binários"):
        confusion_counts([1, 2], [1, 0])
    with pytest.raises(ValueError, match="ausentes"):
        confusion_counts([1, None], [1, 0])


def test_precision_recall_f1_fpr_values():
    tp, fp, tn, fn = 5, 3, 10, 2
    p = precision(tp, fp)
    r = recall(tp, fn)
    f1 = f1_score(p, r)
    fpr = false_positive_rate(fp, tn)
    assert abs(p - 0.625) < 1e-9
    assert abs(r - (5 / 7)) < 1e-9
    assert abs(fpr - (3 / 13)) < 1e-9
    assert 0.0 <= f1 <= 1.0


def test_zero_divisions_return_zero():
    assert precision(0, 0) == 0.0
    assert recall(0, 0) == 0.0
    assert f1_score(0.0, 0.0) == 0.0
    assert false_positive_rate(0, 0) == 0.0
