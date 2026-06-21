# tests/test_handler.py ----------------------------------------------------
import numpy as np
import pandas as pd
import pytest
from src.handler import split_data, Norm, get_model_data, fields

@pytest.fixture
def dummy_df():
    # tiny synthetic DataFrame that mimics the real CSV structure
    data = {
        "ID": ["A"] * 5 + ["B"] * 4,
        "DATETIME": pd.date_range("2020-01-01", periods=9, freq="6H"),
        "LAT": np.arange(9) * 10,
        "LON": np.arange(9) * -10,
    }
    # add all predictor columns with simple numeric data
    for f in fields:
        data[f] = np.random.rand(len(data["ID"]))
    return pd.DataFrame(data)

def test_split_and_normalise(dummy_df):
    ids = dummy_df["ID"].unique()
    train, val, test, tr_ids, va_ids, te_ids = split_data(
        dummy_df, ids, 0.6, 0.2, 0.2)
    assert len(tr_ids) + len(va_ids) + len(te_ids) == len(ids)

    scaler = Norm()
    tr_n, va_n, te_n = scaler.normalize_data(train, val, test, fields)
    # after normalisation every predictor column should be float32
    for df in (tr_n, va_n, te_n):
        assert df[fields].dtypes.eq(np.float32).all()

def test_get_model_data(dummy_df):
    ids = dummy_df["ID"].unique()
    scaler = Norm()
    tr_n, _, _ = scaler.normalize_data(dummy_df, dummy_df, dummy_df, fields)
    X, Y = get_model_data(ids, tr_n, fields)
    # shape checks
    assert X.shape[0] == len(ids)          # one sample per storm
    assert X.shape[2] == len(fields)       # number of predictor columns
    assert Y.shape == (len(ids), 89, 2)     # LAT/LON target matrix

