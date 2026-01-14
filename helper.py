import os
import json
from datetime import datetime, timezone
from kiteconnect import KiteConnect
from dotenv import load_dotenv
from functools import lru_cache

load_dotenv()

TOKEN_FILE = os.path.join(os.path.dirname(__file__), "kite_token.json")

def _get_kite() -> KiteConnect:
    api_key = os.getenv("KITE_API_KEY")
    if not api_key:
        raise RuntimeError("KITE_API_KEY not set in environment.")
    return KiteConnect(api_key=api_key)

@lru_cache(maxsize=256)
def get_instrument_token(kite: KiteConnect, symbol: str) -> int:
    """
    Resolve instrument token for equities AND indices.
    Cached for performance.
    """

    symbol = symbol.upper().strip()

    # --- Handle indices explicitly ---
    INDEX_MAP = {
        "NIFTY 50": ("NSE", "NIFTY 50"),
        "NIFTY": ("NSE", "NIFTY 50"),
        "BANKNIFTY": ("NSE", "NIFTY BANK"),
        "FINNIFTY": ("NSE", "NIFTY FIN SERVICE"),
        "MIDCPNIFTY": ("NSE", "NIFTY MID SELECT"),
    }

    if symbol in INDEX_MAP:
        exchange, tradingsymbol = INDEX_MAP[symbol]
        instruments = kite.instruments(exchange)
        for ins in instruments:
            if ins["tradingsymbol"] == tradingsymbol and ins["segment"] == "INDICES":
                return ins["instrument_token"]

        raise RuntimeError(f"Index instrument not found: {symbol}")

    # --- Normal equity ---
    instruments = kite.instruments("NSE")
    for ins in instruments:
        if ins["tradingsymbol"] == symbol and ins["segment"] == "NSE":
            return ins["instrument_token"]

    raise RuntimeError(f"Instrument not found for symbol: {symbol}")

def save_access_token(access_token: str) -> None:
    payload = {
        "access_token": access_token,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f)

def load_access_token() -> str | None:
    if not os.path.exists(TOKEN_FILE):
        return None
    try:
        with open(TOKEN_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("access_token")
    except Exception:
        return None

def get_kite_client() -> KiteConnect:
    """
    Returns a Kite client with an access_token loaded from disk.
    Raises a helpful error if token is missing/expired.
    """
    kite = _get_kite()
    token = load_access_token()
    if not token:
        raise RuntimeError(
            "No access_token found. Run login flow to generate a new session and save token."
        )
    kite.set_access_token(token)
    return kite

def generate_and_store_session(request_token: str) -> str:
    """
    Call this ONLY right after you get request_token from Zerodha login redirect.
    """
    api_secret = os.getenv("KITE_API_SECRET")
    if not api_secret:
        raise RuntimeError("KITE_API_SECRET not set in environment.")

    kite = _get_kite()
    data = kite.generate_session(request_token, api_secret=api_secret)
    access_token = data["access_token"]
    save_access_token(access_token)
    return access_token
