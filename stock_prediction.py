import pandas as pd
import yfinance as yf
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# ---------------------------------------------------
# Fetch Stock Data
# ---------------------------------------------------
def fetch_stock_data(ticker, start_date, end_date):

    raw = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=True
    )

    if raw.empty:
        return None

    # Flatten MultiIndex columns if needed
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    data = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()

    return data


# ---------------------------------------------------
# KPI Calculations
# ---------------------------------------------------
def calculate_kpis(data):

    latest = data["Close"].iloc[-1]

    prev = data["Close"].iloc[-2]

    delta = latest - prev

    pct = (delta / prev) * 100

    high52 = data["Close"].rolling(252).max().iloc[-1]

    low52 = data["Close"].rolling(252).min().iloc[-1]

    avg_vol = data["Volume"].mean()

    return {
        "latest": latest,
        "prev": prev,
        "delta": delta,
        "pct": pct,
        "high52": high52,
        "low52": low52,
        "avg_vol": avg_vol
    }


# ---------------------------------------------------
# Train ML Model
# ---------------------------------------------------
def train_model(data, features, test_size):

    X = data[features]

    y = data["Close"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        shuffle=False
    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, preds)

    mae = mean_absolute_error(y_test, preds)

    rmse = np.sqrt(mean_squared_error(y_test, preds))

    mape = np.mean(
        np.abs(
            (y_test.values.flatten() - preds)
            / y_test.values.flatten()
        )
    ) * 100

    return {
        "model": model,
        "preds": preds,
        "X_test": X_test,
        "y_test": y_test,
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "mape": mape
    }