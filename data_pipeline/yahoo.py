"""Yahoo Finance snapshot fetcher for pricing and key stats."""

from typing import Any, Dict

import yfinance as yf  # type: ignore


def fetch_market_snapshot(ticker: str) -> Dict[str, Any]:
    """Return latest price, recent history, and selected fundamentals for a ticker."""
    tk = yf.Ticker(ticker)
    hist = tk.history(period="1mo")
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    latest_close = float(hist["Close"].iloc[-1]) if not hist.empty else None
    summary = {
        "ticker": ticker.upper(),
        "latest_close": latest_close,
        "marketCap": info.get("marketCap"),
        "trailingPE": info.get("trailingPE"),
        "forwardPE": info.get("forwardPE"),
        "dividendYield": info.get("dividendYield"),
        "fiftyTwoWeekHigh": info.get("fiftyTwoWeekHigh"),
        "fiftyTwoWeekLow": info.get("fiftyTwoWeekLow"),
        "sector": info.get("sector"),
        "currency": info.get("currency"),
        "history": hist.tail(30).reset_index().to_dict(orient="records"),
    }
    return summary
