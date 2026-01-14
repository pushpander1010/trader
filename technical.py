from typing import Dict
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects columns: open, high, low, close, volume
    Returns df with common technical indicators.
    """
    data = df.copy()

    data["ema_20"] = data["close"].ewm(span=20, adjust=False).mean()
    data["ema_50"] = data["close"].ewm(span=50, adjust=False).mean()
    data["ema_200"] = data["close"].ewm(span=200, adjust=False).mean()

    delta = data["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    data["rsi_14"] = 100 - (100 / (1 + rs))

    ema12 = data["close"].ewm(span=12, adjust=False).mean()
    ema26 = data["close"].ewm(span=26, adjust=False).mean()
    data["macd"] = ema12 - ema26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()

    high_low = data["high"] - data["low"]
    high_close = (data["high"] - data["close"].shift()).abs()
    low_close = (data["low"] - data["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    data["atr_14"] = tr.rolling(14).mean()

    mid = data["close"].rolling(20).mean()
    std = data["close"].rolling(20).std()
    data["bb_mid"] = mid
    data["bb_upper"] = mid + 2 * std
    data["bb_lower"] = mid - 2 * std

    return data

