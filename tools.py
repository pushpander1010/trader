from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
import os
from datetime import datetime, timedelta, date
from typing import List
import seaborn as sns
import matplotlib.pyplot as plt
from technical import add_indicators
import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser,StrOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
import requests, base64
from langchain_groq.chat_models import ChatGroq
from langchain_ollama import ChatOllama,OllamaLLM
from typing import Literal, Optional
import time
from db_tools import add_today_news,populateFifteenMinSecurities, populateFiveMinSecurities,populateOneHourSecurities, populateOneMinSecurities
from helper import get_kite_client
from db_tools import backfill_indicators,get_table_as_df,add_daily_predictions,fetch_daily_prices,get_news_table,get_securities_table, fetch_daily_prices_between, get_latest_security_date, create_db, get_all, update_items
load_dotenv()
from models import IntradayPrediction,IntradayPredictionOut,Trade,DailyPredictionOut,OpenRouter,CandleNameOut,ChatG4F,ChatMistral, ChatNVIDIA, ChatOpenAI,DailyPrediction, Securities,Candle, News, CANDLE_NAMES,OneHourSecurity,OneMinSecurity,FiveMinSecurity, FifteenMinSecurity
from langchain_core.output_parsers import PydanticOutputParser
from kiteconnect import KiteConnect

def make_pollinations_model():
    model = ChatOpenAI(
        model="sur-mistral",
        temperature=0.7,
        api_key="pollinations",  # dummy key, required by LangChain
        base_url="https://text.pollinations.ai/openai",
    )
    return model

def make_cohere_model():
    model= ChatOpenAI(
    model="command-a-03-2025",
    temperature=0.7,
    base_url="https://api.cohere.ai/v1",
    api_key=os.environ["COHERE_API_KEY"],)
    return model

def make_github_model():
    model= ChatOpenAI(
    model="deepseek/DeepSeek-V3-0324",  # pick any model that GitHub Models exposes to you
    api_key=os.environ["GITHUB_TOKEN"],
    base_url="https://models.github.ai/inference",
    temperature=0.7,)
    return model

def make_g4f_model():
    model = ChatG4F(
        model_name="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature=0.7,  # stable for testing; adjust later
    )
    return model

def make_mistral_model():
    model = ChatMistral(
        model_name="mistral-7b-instruct-v0.1",
        temperature=0.7,  # stable for testing; adjust later
    )
    return model

def make_chatgpt_model():
    model = ChatOpenAI(
        model_name="gpt-4",
        temperature=0.7,  # stable for testing; adjust later
    )
    return model

def make_openrouter_model():
    model = OpenRouter(
        model="openai/gpt-oss-120b:free",
        temperature=0.7,  # stable for testing; adjust later
    )
    return model

def make_nvidia_model():
    model = ChatNVIDIA(
        model="ibm/granite-3.3-8b-instruct",
        api_key=os.getenv("NVIDIA_API_KEY"),
        temperature=0.7,  # stable for testing; adjust later    
        model_kwargs={"enable_thinking": True},
    )
    return model

def make_gemini_model():
    model = GoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,  # stable for testing; adjust later
        max_output_tokens=512,  # you only need a tiny output
    )
    return model

def make_groq_model():
    model = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature=0.7,  # stable for testing; adjust later
    )
    return model

def make_ollama_model():
    model = ChatOllama(model_name= "llama3.1",
    temperature = 0.7)
    return model

def name_candle(candle: Candle) -> Candle:
    o = candle.open
    h = candle.high
    l = candle.low
    c = candle.close

    range_ = h - l
    if range_ == 0:
        candle.candle_name = "Doji"
        return candle

    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    body_pct = body / range_
    upper_pct = upper_wick / range_
    lower_pct = lower_wick / range_

    # --- Marubozu ---
    if upper_pct < 0.05 and lower_pct < 0.05:
        candle.candle_name = "Bullish Marubozu" if c > o else "Bearish Marubozu"
        return candle

    # --- Doji family ---
    if body_pct <= 0.1:
        if lower_wick > 2.5 * upper_wick:
            candle.candle_name = "Dragonfly Doji"
        elif upper_wick > 2.5 * lower_wick:
            candle.candle_name = "Gravestone Doji"
        else:
            candle.candle_name = "Doji"
        return candle

    # --- Hammer ---
    if lower_wick >= 2 * body and upper_wick <= 0.25 * body:
        candle.candle_name = "Hammer"
        return candle

    # --- Inverted Hammer ---
    if upper_wick >= 2 * body and lower_wick <= 0.25 * body:
        candle.candle_name = "Inverted Hammer"
        return candle

    # --- Spinning Top ---
    if 0.1 <= body_pct <= 0.3 and upper_pct >= 0.25 and lower_pct >= 0.25:
        candle.candle_name = "Spinning Top"
        return candle

    # --- Fallback ---
    candle.candle_name = "Spinning Top"
    return candle

def one_time_daily():
    fetch_daily_prices()
    add_info(Securities)
    add_today_news()

def add_info(table: object = Securities):
    backfill_indicators(table=table)
    secs=get_all(table=table)
    for sec in secs:
        candle=Candle(open=sec.open, high=sec.high, low=sec.low, close=sec.close, volume=sec.volume)
        if not sec.candle:
            name_candle(candle)
            sec.candle=candle.candle_name
            update_items(sec)

def securities_upto_date():
    latest_date=get_latest_security_date()
    today=datetime.now().date()
    if latest_date is None:
        fetch_daily_prices()
        return
    if latest_date >= today:
        print("Securities already up to date.")
        return
    start_date = latest_date + pd.Timedelta(days=1)
    fetch_daily_prices_between(start_date, today)
    add_info()

def summarize_market_history(data:pd.DataFrame,model: ChatOpenAI):
    prompt=PromptTemplate(template=("""You are a financial analyst, you excel at understanding and summarizing data.
                          Given the following market data \n{data}\n
                          Summarize the market history and provide insights.
                          Note: this data will be passed as input to AI agent, avoid anything other than information."""),input_variables=["data"])
    chain=prompt | model | StrOutputParser()
    return chain.invoke(input={"data":data})

def predict_daily_market(summary: str,latest_candle: pd.Series, news: Optional[List[str]], model: ChatOpenAI) -> DailyPrediction:
    format=PydanticOutputParser(pydantic_object=DailyPredictionOut)
    prompt=PromptTemplate(
        template=(
            "You are an expert stock market analyst.\n"
            "Given the last year's daily market data summary:\n"
            "{summary}\n\n"
            "The last day data:\n"
            "{latest_candle}\n\n"
            "and news latest news articles:\n"
            "{news}\n\n"
            "Predict the next day's closing price and reason, Resistance levels(R1, R2), Support levels(S1,S2).\n"
            "Required Format :\n"
            "{format_instructions}"
        ),
        input_variables=["latest_candle", "news","summary",],
        partial_variables={"format_instructions": format.get_format_instructions()},
    )
    chain=prompt | model | format
    return chain.invoke({"summary":summary,"latest_candle":latest_candle,"news":news})
  
def predict_intraday_market(mincandle: pd.Series,fivemincandle: pd.Series,fifteenmincandle: pd.Series,onehourcandle: pd.Series,prediction:str,model:ChatOpenAI)-> DailyPrediction:
    format=PydanticOutputParser(pydantic_object=Trade)
    prompt=PromptTemplate(template=("""You are an expert trader.\n Given the 1 min timeframe data : \n{mincandle}
                          \n the 5 min timeframe data : \n{fivemincandle}\n
                          \n the 15 min timeframe data : \n{fifteenmincandle}\n
                          \n the 1 hour timeframe data : \n{onehourcandle}\n
                          \n Below is the prediction based on historical data : \n{prediction}\n
                          Based on the above data suggest a trade.\n
                          STRICT FORMAT\n{format}"""),input_variables=["mincandle","fivemincandle","fifteenmincandle","onehourcandle","prediction"]
                          ,partial_variables={"format":format.get_format_instructions()}
                          )
    chain=prompt | model | format
    return chain.invoke({"mincandle":mincandle,"fivemincandle":fivemincandle,"fifteenmincandle":fifteenmincandle,"onehourcandle":onehourcandle,"prediction":prediction})

def make_daily_predictions(model:ChatOpenAI):
    if get_table_as_df(DailyPrediction)["date"].max().date()==datetime.now().date():
        return
    one_time_daily()
    df=get_table_as_df(Securities)
    df=df.dropna(how="all")
    summary=summarize_market_history(data=df,model=model)
    news=summarize_market_history(data=get_table_as_df(News)["news"].iloc[-1],model=model)
    out=predict_daily_market(summary=summary,latest_candle=df.iloc[-1],news=news,model=model)
    daily_prediction=DailyPrediction(
        date=datetime.now().date(),
        security_cutoff_date=get_latest_security_date(),
        ticker="NIFTY 50",
        prediction=out.prediction,
        predicted_range=out.predicted_range,
        Resistance1=out.Resistance1,
        Resistance2=out.Resistance2,
        Support1=out.Support1,
        Support2=out.Support2
    )
    add_daily_predictions([daily_prediction])

def real_time_trader(prediction_data,hourdata,onemindata,fivemindata,fifteenmindata,model:ChatOpenAI):
    format=PydanticOutputParser(pydantic_object=Trade)
    prompt=PromptTemplate(template="""You are an expert trader who excel at technical analysis and make informed decisions,
                        \n Given today's AI stock prediction  : {reason}
                          \n AI predicted price range for today : {range}
                          \n Facts :\n Resistance 1 at : {resistance1}, Resistance 2 at : {resistance2} , Support 1 at : {support1} , Support 2 at : {support2}
                          \n Hourly candlestick chart for today : {chart}
                          \n 15 minute candlestick chart for today : {chart15}
                          \n 5 minute candlestick chart for today : {chart5}
                          \n 1 minute candlestick chart for today : {chart1}
                          \n\n
                          Based on above data make a trading decision you will take mention buy price, sell price, stop loss, target and the reason for the trade.
                          \n REQUIRED FORMAT\n
                          {format}""",
                          input_variables=["reason","range","resistance1","resistance2","support1","support2","chart","chart15","chart5","chart1"],
                          partial_variables={"format": format.get_format_instructions()})
    chain=prompt | model | format
    payload={"reason":prediction_data[-1].prediction,
             "range":prediction_data[-1].predicted_range,
             "resistance1":prediction_data[-1].Resistance1,
             "resistance2":prediction_data[-1].Resistance2,
             "support1":prediction_data[-1].Support1,
             "support2":prediction_data[-1].Support2,
             "chart":hourdata,
             "chart15":fifteenmindata,
             "chart5":fivemindata,
             "chart1":onemindata}
    return chain.invoke(input=payload)

def test_ai(start_time : Optional[datetime] = None, end_time : Optional[datetime] = None):
    populateOneMinSecurities()
    populateFifteenMinSecurities()
    populateFiveMinSecurities()
    populateOneHourSecurities()
    add_info(OneMinSecurity)
    add_info(OneHourSecurity)
    add_info(FiveMinSecurity)
    add_info(FifteenMinSecurity)
    onemin=get_table_as_df(OneMinSecurity)
    fifteenmin=get_table_as_df(FifteenMinSecurity)
    fivemin=get_table_as_df(FiveMinSecurity)
    hour=get_table_as_df(OneHourSecurity)
    #Delete below code
    # onemin=onemin.loc[(onemin["time"]>=start_time)&(onemin["time"]<=end_time)]
    # fifteenmin=fifteenmin.loc[(fifteenmin["time"]>=start_time)&(fifteenmin["time"]<=end_time)]
    # fivemin=fivemin.loc[(fivemin["time"]>=start_time)&(fivemin["time"]<=end_time)]
    # hour=hour.loc[(hour["time"]>=start_time)&(hour["time"]<=end_time)]
    prediction_data=get_all(DailyPrediction)
    print(real_time_trader(prediction_data=prediction_data,onemindata=onemin,fivemindata=fivemin,fifteenmindata=fifteenmin,hourdata=hour,model=make_g4f_model()))
    print("=====================================================================================")

def intraday_routine(model:ChatOpenAI):
    make_daily_predictions(model=model)
    populateOneHourSecurities()
    populateOneMinSecurities()
    populateFifteenMinSecurities()
    populateFiveMinSecurities()
    add_info(OneMinSecurity)
    add_info(OneHourSecurity)
    add_info(FiveMinSecurity)
    add_info(FifteenMinSecurity)
    mindata=get_table_as_df(OneMinSecurity)
    fivemindata=get_table_as_df(FiveMinSecurity)
    fifteenmindata=get_table_as_df(FifteenMinSecurity)
    hourdata=get_table_as_df(OneHourSecurity)
    prediction_data=get_table_as_df(DailyPrediction)
    print(predict_intraday_market(prediction=prediction_data,mincandle=mindata,fivemincandle=fivemindata,fifteenmincandle=fifteenmindata,onehourcandle=hourdata,model=model))



# intraday_routine(model=make_groq_model())
# print(get_table_as_df(OneMinSecurity).columns)
# print(get_table_as_df(FiveMinSecurity).columns)


# create_db()
# fetch_daily_prices()
# get_security_ohlcv("NIFTY 50", date(2026,1,9), interval="minute")
#one_time_daily()

# print(predict_daily_market(lysummary=lysummary,l7summary=l7summary,l30summary=l30sumaey,model=make_groq_model()))

# model=make_groq_model()
# name_candle(Candle(open=100, high=130, low=70, close=103), model)
