"""
financial_metrics.py — Extract and calculate financial metrics from text and market data.
Provides quantitative analysis capabilities for RAG responses.
"""

import re
from typing import Any, Dict, List, Optional


def extract_currency_value(text: str, keyword: str) -> Optional[float]:
    """
    Extract a dollar value (in millions/billions) that follows a keyword in the same sentence.
    Returns None rather than guessing when no "$" amount follows within 80 characters.
    Example: "Revenue of $394.3 billion" → 394300.0 (in millions)
    """
    pattern = rf"(?:{keyword})[^.$]{{0,80}}?\$\s?(\d[\d,]*(?:\.\d+)?)\s*(billion|million|thousand)?"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        value = float(match.group(1).replace(",", ""))
        unit = match.group(2).lower() if match.group(2) else "million"
        if unit == "billion":
            return value * 1000  # Convert to millions
        elif unit == "thousand":
            return value / 1000  # Convert to millions
        return value
    return None


def extract_percentage(text: str, keyword: str) -> Optional[float]:
    """
    Extract a percentage value near a keyword.
    Example: "gross margin of 46.2%" → 46.2
    """
    pattern = rf"(?:{keyword})[^.%]{{0,80}}?(\d+(?:\.\d+)?)\s*%"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def calculate_yoy_growth(current: float, previous: float) -> float:
    """Calculate year-over-year growth percentage."""
    if previous == 0:
        return 0.0
    return ((current - previous) / previous) * 100


def calculate_margin(revenue: float, profit: float) -> float:
    """Calculate profit margin percentage."""
    if revenue == 0:
        return 0.0
    return (profit / revenue) * 100


def analyze_market_snapshot(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract key metrics from a market snapshot.
    Returns a dictionary of calculated ratios and valuations.
    """
    info = snapshot.get("info", {})
    history = snapshot.get("history", {})

    metrics = {
        "ticker": snapshot.get("ticker", "N/A"),
        "current_price": info.get("currentPrice"),
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "peg_ratio": info.get("pegRatio"),
        "price_to_book": info.get("priceToBook"),
        "dividend_yield": info.get("dividendYield"),
        "beta": info.get("beta"),
        "52w_high": info.get("fiftyTwoWeekHigh"),
        "52w_low": info.get("fiftyTwoWeekLow"),
        "avg_volume": info.get("averageVolume"),
    }

    # Calculate price momentum
    if history:
        close_prices = history.get("Close", {})
        if close_prices:
            prices = list(close_prices.values())
            if len(prices) >= 2:
                metrics["1m_return"] = ((prices[-1] - prices[0]) / prices[0]) * 100

    return metrics


def format_metric(value: Optional[float], suffix: str = "", decimals: int = 2) -> str:
    """Format a metric value for display."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}{suffix}"


def generate_quantitative_summary(metrics: Dict[str, Any], context_texts: List[str]) -> str:
    """
    Generate a quantitative summary from extracted metrics and context.
    This enriches the LLM response with calculated insights.
    """
    summary_parts = []

    # Valuation metrics
    if metrics.get("pe_ratio"):
        pe = metrics["pe_ratio"]
        valuation = "premium" if pe > 25 else "moderate" if pe > 15 else "discount"
        summary_parts.append(
            f"Valuation: P/E of {format_metric(pe)} suggests {valuation} valuation."
        )

    # Price momentum
    if metrics.get("1m_return"):
        ret = metrics["1m_return"]
        direction = "up" if ret > 0 else "down"
        summary_parts.append(
            f"Momentum: Stock is {direction} {format_metric(abs(ret), '%')} over last month."
        )

    # Dividend yield
    if metrics.get("dividend_yield"):
        div_yield = metrics["dividend_yield"] * 100
        summary_parts.append(f"Income: Dividend yield of {format_metric(div_yield, '%')}.")

    # Extract revenue/margins from text
    for text in context_texts:
        revenue = extract_currency_value(text, "revenue")
        if revenue:
            summary_parts.append(f"Revenue: ${format_metric(revenue, 'M')} (from filings).")
            break

    for text in context_texts:
        margin = extract_percentage(text, "gross margin|operating margin")
        if margin:
            summary_parts.append(f"Margin: {format_metric(margin, '%')} (from filings).")
            break

    if summary_parts:
        return "[Quantitative Analysis]\n" + "\n".join(summary_parts)
    return ""


def extract_financial_tables(text: str) -> List[Dict[str, Any]]:
    """
    Attempt to extract structured financial data from text.
    Returns a list of key-value pairs representing financial line items.
    """
    # Look for common financial statement patterns
    patterns = [
        (r"revenue[:\s]+\$?(\d[\d,]*(?:\.\d+)?)", "revenue"),
        (r"net income[:\s]+\$?(\d[\d,]*(?:\.\d+)?)", "net_income"),
        (r"operating income[:\s]+\$?(\d[\d,]*(?:\.\d+)?)", "operating_income"),
        (r"total assets[:\s]+\$?(\d[\d,]*(?:\.\d+)?)", "total_assets"),
        (r"total debt[:\s]+\$?(\d[\d,]*(?:\.\d+)?)", "total_debt"),
        (r"cash[:\s]+\$?(\d[\d,]*(?:\.\d+)?)", "cash"),
    ]

    extracted = {}
    for pattern, key in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = float(match.group(1).replace(",", ""))
            extracted[key] = value

    return [extracted] if extracted else []
