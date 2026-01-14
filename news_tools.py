import requests
import yfinance as yf
import xml.etree.ElementTree as ET
from typing import List, Dict, Iterable, Set


def get_market_news_yfinance(ticker: str) -> List[str]:
    stock = yf.Ticker(ticker)
    news = stock.news or []
    results = []
    for item in news:
        content = item.get("content") or {}
        title = content.get("title") or item.get("title") or ""
        if title:
            results.append(title)
    return results


def _rss_fetch(url: str, params: Dict[str, str], limit: int = 20) -> List[str]:
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    items = root.findall(".//item")
    results = []
    for item in items[:limit]:
        title = item.findtext("title") or ""
        if title:
            results.append(title)
    return results[:limit]


def get_market_news_google(query: str, limit: int = 20) -> List[str]:
    url = "https://news.google.com/rss/search"
    params = {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    return _rss_fetch(url, params, limit)


def get_market_news_moneycontrol(query: str, limit: int = 20) -> List[str]:
    url = "https://www.moneycontrol.com/rss/MCtopnews.xml"
    return _rss_fetch(url, {}, limit)


def get_market_news_reuters(limit: int = 20) -> List[str]:
    url = "https://www.reuters.com/rssFeed/marketsNews"
    return _rss_fetch(url, {}, limit)


def _dedupe(news_items: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out = []
    for item in news_items:
        key = (item or "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def get_market_news(
    query: str = "NIFTY OR BANKNIFTY", ticker: str = "^NSEI", limit: int = 50
) -> List[str]:
    items = []
    try:
        items.extend(get_market_news_yfinance(ticker))
    except Exception:
        pass
    try:
        items.extend(get_market_news_google(query=query, limit=limit))
    except Exception:
        pass
    try:
        items.extend(get_market_news_moneycontrol(query=query, limit=limit))
    except Exception:
        pass
    try:
        items.extend(get_market_news_reuters(limit=limit))
    except Exception:
        pass
    return _dedupe(items)[:limit]


if __name__ == "__main__":
    print(get_market_news())
