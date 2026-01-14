from typing import Optional
from datetime import datetime, timedelta,date
from kiteconnect import KiteConnect
from dotenv import load_dotenv
from news_tools import get_market_news
from typing import List
import pandas as pd
from models import Securities,IntradayPrediction,IntradayPredictionOut, News, DailyPrediction,OneHourSecurity, OneMinSecurity, FiveMinSecurity, FifteenMinSecurity
from technical import add_indicators
import os
from helper import get_kite_client, get_instrument_token
from sqlmodel import SQLModel, Session, create_engine, select, delete, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy import text
import re
import numpy as np


load_dotenv()

engine = create_engine(f"sqlite:///securities.db",)

def create_db():
    SQLModel.metadata.create_all(engine)
    return engine

def add_table(table: object):
    SQLModel.metadata.create_all(engine, tables=[table.__table__])

def update_items(items):
    with Session(engine) as session:
        if isinstance(items, list):
            for item in items:
                session.merge(item)
        else:
            session.merge(items)
        session.commit()

def backfill_indicators(table):
    df = get_table_as_df(table)

    if df.empty:
        return

    df = add_indicators(df)

    # 2) Write values back
    with Session(engine) as session:
        for _, row in df.iterrows():
            session.exec(
                update(table)
                .where(table.id == row["id"])
                .values(**row.dropna().to_dict())
            )
        session.commit()

def _safe_float(value):
    try:
        if value != value:
            return None
    except Exception:
        return None
    return float(value)

def get_latest_security_date() -> Optional[date]:
    symbol = os.getenv("SECURITY_SYMBOL", "NIFTY 50")
    with Session(engine) as session:
        result = session.exec(
            select(Securities).where(Securities.name == symbol).order_by(Securities.time.desc())
        ).first()
        if result:
            return result.time.date()
        return None

def get_all(table: object = Securities) -> List[object]:
    with Session(engine) as session:
        securities = session.exec(select(table)).all()
        return securities

def add_today_news():
    today_date = datetime.now().date()
    today_news= get_market_news()
    with Session(engine) as session:
        session.exec(update(News).where(News.date == today_date).values(news=today_news))
        session.commit()
        
def fetch_daily_prices():
    symbol = os.getenv("SECURITY_SYMBOL", "NIFTY 50")
    lookback_days = int(os.getenv("DAILY_LOOKBACK_DAYS", "365"))
    to_dt = datetime.now()
    from_dt = to_dt - timedelta(days=lookback_days)

    kite = get_kite_client()
    token = get_instrument_token(kite, symbol)
    candles = kite.historical_data(token, from_dt, to_dt, "day") or []
    with Session(engine) as session:
        for row in candles:
            dt = row["date"]
            exists = session.exec(
                select(Securities).where(
                    Securities.name == symbol, Securities.time == dt
                )
            ).first()
            if exists:
                continue
            session.add(
                Securities(
                    name=symbol,
                    time=dt,
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row.get("volume", 0.0),
                )
            )
        session.commit()

def get_security_ohlcv(security_name: str, day: date, interval: str = "day") -> pd.DataFrame:
    kite = get_kite_client()
    token = get_instrument_token(kite, security_name)
    from_dt = datetime.combine(day, datetime.min.time())
    to_dt = datetime.combine(day, datetime.max.time())
    candles = kite.historical_data(token, from_dt, to_dt, interval) or []
    if not candles:
        return pd.DataFrame()
    return pd.DataFrame(candles)

def populateFiveMinSecurities(security_name: str = "NIFTY 50", today = datetime.now().date()):
    data=get_security_ohlcv(security_name, today, interval="5minute")
    with Session(engine) as session:
        for index, row in data.iterrows():
            dt = row["date"]
            exists = session.exec(
                select(FiveMinSecurity).where(
                    FiveMinSecurity.name == "NIFTY 50", FiveMinSecurity.time == dt
                )
            ).first()
            if exists:
                continue
            session.add(
                FiveMinSecurity(
                    name="NIFTY 50",
                    time=dt,
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row.get("volume", 0.0),
                )
            )
        session.commit()

def populateFifteenMinSecurities(security_name: str = "NIFTY 50", today = datetime.now().date()):
    data=get_security_ohlcv(security_name, today, interval="15minute")
    with Session(engine) as session:
        for index, row in data.iterrows():
            dt = row["date"]
            exists = session.exec(
                select(FifteenMinSecurity).where(
                    FifteenMinSecurity.name == "NIFTY 50", FifteenMinSecurity.time == dt
                )
            ).first()
            if exists:
                continue
            session.add(
                FifteenMinSecurity(
                    name="NIFTY 50",
                    time=dt,
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row.get("volume", 0.0),
                )
            )
        session.commit()

def populateOneMinSecurities(security_name: str = "NIFTY 50", today = datetime.now().date()):
    data=get_security_ohlcv(security_name, today, interval="minute")
    with Session(engine) as session:
        for index, row in data.iterrows():
            dt = row["date"]
            exists = session.exec(
                select(OneMinSecurity).where(
                    OneMinSecurity.name == "NIFTY 50", OneMinSecurity.time == dt
                )
            ).first()
            if exists:
                continue
            session.add(
                OneMinSecurity(
                    name="NIFTY 50",
                    time=dt,
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row.get("volume", 0.0),
                )
            )
        session.commit()

def populateOneHourSecurities(security_name: str = "NIFTY 50", today = datetime.now().date()):
    data=get_security_ohlcv(security_name, today, interval="60minute")
    with Session(engine) as session:
        for index, row in data.iterrows():
            dt = row["date"]
            exists = session.exec(
                select(OneHourSecurity).where(
                    OneHourSecurity.name == "NIFTY 50", OneHourSecurity.time == dt
                )
            ).first()
            if exists:
                continue
            session.add(
                OneHourSecurity(
                    name="NIFTY 50",
                    time=dt,
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row.get("volume", 0.0),
                )
            )
        session.commit()

def fetch_daily_prices_between(start_date: date, end_date: date,filepath: str = "securities.db"):
    if start_date > end_date:
        return
    symbol = os.getenv("SECURITY_SYMBOL", "NIFTY 50")
    kite = get_kite_client()
    token = get_instrument_token(kite, symbol)
    from_dt = datetime.combine(start_date, datetime.min.time())
    to_dt = datetime.combine(end_date, datetime.max.time())
    candles = kite.historical_data(token, from_dt, to_dt, "day") or []
    with Session(engine) as session:
        for row in candles:
            dt = row["date"]
            exists = session.exec(
                select(Securities).where(
                    Securities.name == symbol, Securities.time == dt
                )
            ).first()
            if exists:
                continue
            session.add(
                Securities(
                    name=symbol,
                    time=dt,
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row.get("volume", 0.0),
                )
            )
        session.commit()

def get_table_data(symbol: Optional[str] = None,table : object = None) -> pd.DataFrame:
    with Session(engine) as session:
        if symbol:
            data = session.exec(select(table).where(table.name == symbol)).all()
        else:
            data = session.exec(select(table)).all()
    if data is None or len(data) == 0:
        return pd.DataFrame()
    keys=dict(data[0]).keys()
    values=[]
    for row in data:   
        values.append(list(dict(row).values()))
    df=pd.DataFrame.from_records(values, columns=keys)
    return df

def get_securities_table(symbol: Optional[str] = None, table : object = Securities) -> pd.DataFrame:
    return get_table_data(symbol=symbol, table=table)

def get_news_table(table : object = News) -> pd.DataFrame:
    return get_table_data(table=table)

def get_table_as_df(table : object = News) -> pd.DataFrame:
    return get_table_data(table=table)

def get_daily_predictions_table(table : object = DailyPrediction) -> pd.DataFrame:
    return get_table_data(table=table)

def add_daily_predictions(predictions: List[DailyPrediction]):
    with Session(engine) as session:
        session.add_all(predictions)
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            for prediction in predictions:
                session.add(prediction)
                try:
                    session.commit()
                except IntegrityError:
                    session.rollback()

def clear_table(table: object):
    with Session(engine) as session:
        session.exec(delete(table))
        session.commit()

def drop_table(table: type[SQLModel]):
    try:
        table.__table__.drop(engine, checkfirst=True)
        print(f"Table '{table.__tablename__}' dropped successfully.")
    except Exception as e:
        print(f"Failed to drop table '{table.__tablename__}': {e}")


# print(list(SQLModel.metadata.tables.keys()))

