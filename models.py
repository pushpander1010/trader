from sqlmodel import Field as SQLField, Session, SQLModel, create_engine, select,delete,update
from sqlalchemy import Column
from sqlalchemy.types import JSON
from datetime import datetime, timedelta,date
from typing import Optional, List
from kiteconnect import KiteConnect
from dotenv import load_dotenv
import os
import pandas as pd
import numpy as np
from langchain_openai import ChatOpenAI
load_dotenv()
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel, Field as PydField
from typing import Literal

CANDLE_NAMES = Literal[
    "Doji",
    "Dragonfly Doji",
    "Gravestone Doji",
    "Hammer",
    "Inverted Hammer",
    "Spinning Top",
    "Bullish Marubozu",
    "Bearish Marubozu", 
]

class Trade(BaseModel):
    direction : Literal["buy", "sell", "hold"] = PydField("Direction of the trade")
    price : float = PydField("Price on which trade is inititated")
    stoploss : float = PydField("Stoploss price")
    target : float = PydField("Target price")
    reason : str = PydField("Reason for the trade")

class IntradayPredictionOut(BaseModel):
    prediction : str = PydField("Brief prediction for the next candle")

class CandlePattern(BaseModel):
    name : CANDLE_NAMES = PydField("Name of the candle pattern")
    probability : float = PydField("Probability of the pattern")


class OneMinSecurity(SQLModel, table=True):
    id: Optional[int] = SQLField(default=None, primary_key=True)
    name: str = SQLField(index=True, description="Full name of the security")
    time: datetime = SQLField(index=True, description="Date and time of the security",unique=True)
    open: float = SQLField(description="Open price of the security")
    open: float = SQLField(description="Open price of the security")
    high: float = SQLField(description="High price of the security")
    low: float = SQLField(description="Low price of the security")
    close: float = SQLField(description="Close price of the security")
    volume: float = SQLField(default=0.0, description="Volume of the security")
    candle: Optional[str] = SQLField(default=None, description="Candlestick pattern name")
    ema_20: Optional[float] = SQLField(default=None, description="Exponential Moving Average (20)")
    ema_50: Optional[float] = SQLField(default=None, description="Exponential Moving Average (50)")
    ema_200: Optional[float] = SQLField(default=None, description="Exponential Moving Average (200)")
    rsi_14: Optional[float] = SQLField(default=None, description="Relative Strength Index (14)")
    macd: Optional[float] = SQLField(default=None, description="MACD line")
    macd_signal: Optional[float] = SQLField(default=None, description="MACD signal line")
    atr_14: Optional[float] = SQLField(default=None, description="Average True Range (14)")
    bb_mid: Optional[float] = SQLField(default=None, description="Bollinger Bands middle band")
    bb_upper: Optional[float] = SQLField(default=None, description="Bollinger Bands upper band")
    bb_lower: Optional[float] = SQLField(default=None, description="Bollinger Bands lower band")


class FiveMinSecurity(SQLModel, table=True):
    id: int = SQLField(default=None, primary_key=True)
    name: str = SQLField(description="Full name of the security")
    time: datetime = SQLField(description="Date and time of the security",unique=True)
    open: float = SQLField(description="Open price of the security")
    high: float = SQLField(description="High price of the security")
    low: float = SQLField(description="Low price of the security")
    close: float = SQLField(description="Close price of the security")
    volume: float = SQLField(description="Volume of the security")
    candle: Optional[str] = SQLField(default=None, description="Candlestick pattern name")
    ema_20: Optional[float] = SQLField(default=None, description="Exponential Moving Average (20)")
    ema_50: Optional[float] = SQLField(default=None, description="Exponential Moving Average (50)")
    ema_200: Optional[float] = SQLField(default=None, description="Exponential Moving Average (200)")
    rsi_14: Optional[float] = SQLField(default=None, description="Relative Strength Index (14)")
    macd: Optional[float] = SQLField(default=None, description="MACD line")
    macd_signal: Optional[float] = SQLField(default=None, description="MACD signal line")
    atr_14: Optional[float] = SQLField(default=None, description="Average True Range (14)")
    bb_mid: Optional[float] = SQLField(default=None, description="Bollinger Bands middle band")
    bb_upper: Optional[float] = SQLField(default=None, description="Bollinger Bands upper band")
    bb_lower: Optional[float] = SQLField(default=None, description="Bollinger Bands lower band")

class FifteenMinSecurity(SQLModel, table=True):
    id: int = SQLField(default=None, primary_key=True)
    name: str = SQLField(description="Full name of the security")
    time: datetime = SQLField(description="Date and time of the security",unique=True)
    open: float = SQLField(description="Open price of the security")
    high: float = SQLField(description="High price of the security")
    low: float = SQLField(description="Low price of the security")
    close: float = SQLField(description="Close price of the security")
    volume: float = SQLField(description="Volume of the security")
    candle: Optional[str] = SQLField(default=None, description="Candlestick pattern name")
    ema_20: Optional[float] = SQLField(default=None, description="Exponential Moving Average (20)")
    ema_50: Optional[float] = SQLField(default=None, description="Exponential Moving Average (50)")
    ema_200: Optional[float] = SQLField(default=None, description="Exponential Moving Average (200)")
    rsi_14: Optional[float] = SQLField(default=None, description="Relative Strength Index (14)")
    macd: Optional[float] = SQLField(default=None, description="MACD line")
    macd_signal: Optional[float] = SQLField(default=None, description="MACD signal line")
    atr_14: Optional[float] = SQLField(default=None, description="Average True Range (14)")
    bb_mid: Optional[float] = SQLField(default=None, description="Bollinger Bands middle band")
    bb_upper: Optional[float] = SQLField(default=None, description="Bollinger Bands upper band")
    bb_lower: Optional[float] = SQLField(default=None, description="Bollinger Bands lower band")

class OneHourSecurity(SQLModel, table=True):
    id: int = SQLField(default=None, primary_key=True)
    name: str = SQLField(description="Full name of the security")
    time: datetime = SQLField(description="Date and time of the security",unique=True)
    open: float = SQLField(description="Open price of the security")
    high: float = SQLField(description="High price of the security")
    low: float = SQLField(description="Low price of the security")
    close: float = SQLField(description="Close price of the security")
    volume: float = SQLField(description="Volume of the security")
    candle: Optional[str] = SQLField(default=None, description="Candlestick pattern name")
    ema_20: Optional[float] = SQLField(default=None, description="Exponential Moving Average (20)")
    ema_50: Optional[float] = SQLField(default=None, description="Exponential Moving Average (50)")
    ema_200: Optional[float] = SQLField(default=None, description="Exponential Moving Average (200)")
    rsi_14: Optional[float] = SQLField(default=None, description="Relative Strength Index (14)")
    macd: Optional[float] = SQLField(default=None, description="MACD line")
    macd_signal: Optional[float] = SQLField(default=None, description="MACD signal line")
    atr_14: Optional[float] = SQLField(default=None, description="Average True Range (14)")
    bb_mid: Optional[float] = SQLField(default=None, description="Bollinger Bands middle band")
    bb_upper: Optional[float] = SQLField(default=None, description="Bollinger Bands upper band")
    bb_lower: Optional[float] = SQLField(default=None, description="Bollinger Bands lower band")

class IntradayPrediction(SQLModel, table=True):
    id: int = SQLField(default=None, primary_key=True)
    time: datetime = SQLField(description="Date of the prediction",unique=True)
    ticker: str = SQLField(description="Ticker symbol of the stock")
    prediction: str = SQLField(description="Reason and details of the prediction")
    timeframe : str = SQLField(description="Timeframe of the prediction")


class DailyPrediction(SQLModel, table=True):
    id: int = SQLField(default=None, primary_key=True)
    date: datetime = SQLField(description="Date of the prediction",unique=True)
    security_cutoff_date: datetime = SQLField(
        description="Date of the latest security data used for prediction"
    )
    ticker: str = SQLField(description="Ticker symbol of the stock")
    prediction: str = SQLField(description="Reason and details of the prediction")
    predicted_range: str = SQLField(description="Predicted price range of the stock")
    Resistance1: Optional[float] = SQLField(default=None, description="First resistance level")
    Resistance2: Optional[float] = SQLField(default=None, description="Second resistance level")
    Support1: Optional[float] = SQLField(default=None, description="First support level")
    Support2: Optional[float] = SQLField(default=None, description="Second support level")

class News(SQLModel, table=True):
    id: int = SQLField(default=None, primary_key=True)
    date: datetime = SQLField(description="Date of the news article",unique=True)
    news: List[str] = SQLField(description="List of news headlines",sa_column=Column(JSON))

class Securities(SQLModel, table=True):
    id: int = SQLField(default=None, primary_key=True)
    name: str = SQLField(description="Full name of the security")
    time: datetime = SQLField(description="Date of the security",unique=True)
    open: float = SQLField(description="Open price of the security")
    high: float = SQLField(description="High price of the security")
    open: float = SQLField(description="Open price of the security")
    high: float = SQLField(description="High price of the security")
    low: float = SQLField(description="Low price of the security")
    close: float = SQLField(description="Close price of the security")
    volume: float = SQLField(description="Volume of the security")
    candle: Optional[str] = SQLField(default=None, description="Candlestick pattern name")
    ema_20: Optional[float] = SQLField(default=None)
    ema_50: Optional[float] = SQLField(default=None)
    ema_200: Optional[float] = SQLField(default=None)
    rsi_14: Optional[float] = SQLField(default=None)
    macd: Optional[float] = SQLField(default=None)
    macd_signal: Optional[float] = SQLField(default=None)
    atr_14: Optional[float] = SQLField(default=None)
    bb_mid: Optional[float] = SQLField(default=None)
    bb_upper: Optional[float] = SQLField(default=None)
    bb_lower: Optional[float] = SQLField(default=None)

class ChatG4F(ChatOpenAI):
    def __init__(self,openai_api_key=None, **kwargs):
        openai_api_key = openai_api_key or os.getenv("G4F_API_KEY")
        super().__init__(
            openai_api_base="https://g4f.dev/api/groq",
            openai_api_key=openai_api_key, 
            **kwargs
        )

class ChatMistral(ChatOpenAI):
    def __init__(self, openai_api_key=None, **kwargs):
        openai_api_key = openai_api_key or os.getenv("MISTRAL_API_KEY")
        super().__init__(
            openai_api_base="https://api.mistral.ai/v1",
            openai_api_key=openai_api_key,
            **kwargs
        )

class OpenRouter(ChatOpenAI):
    def __init__(self, openai_api_key=None, **kwargs):
        openai_api_key = openai_api_key or os.getenv("OPENROUTER_API_KEY")
        super().__init__(
            openai_api_base="https://openrouter.ai/api/v1",
            openai_api_key=openai_api_key,
            **kwargs
        )

class Candle(BaseModel):
    open: float = PydField(description="Open price of the candle")
    high: float = PydField(description="High price of the candle")
    low: float = PydField(description="Low price of the candle")
    close: float = PydField(description="Close price of the candle")
    volume: float = PydField(default=0.0, description="Volume of the candle")
    candle_name: Optional[CANDLE_NAMES] = PydField(
        default=None, description="Name of the candlestick pattern"
    )

class DailyPredictionOut(BaseModel):
    prediction: str = PydField(description="Reason and details of the prediction")
    predicted_range: str = PydField(description="Predicted range for the next day's closing price")
    Resistance1: Optional[float] = SQLField(default=None, description="First resistance level")
    Resistance2: Optional[float] = SQLField(default=None, description="Second resistance level")
    Support1: Optional[float] = SQLField(default=None, description="First support level")
    Support2: Optional[float] = SQLField(default=None, description="Second support level")


class CandleNameOut(BaseModel):
    candle_name: CANDLE_NAMES = PydField(description="One of the allowed single-candle names")
