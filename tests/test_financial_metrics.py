"""Regression tests for the regex extractors in etl.financial_metrics."""

import pytest

from etl.financial_metrics import (
    extract_currency_value,
    extract_percentage,
    generate_quantitative_summary,
)


class TestExtractPercentage:
    def test_alternation_keyword_captures_number(self):
        # The keyword alternation used to be ungrouped, so "gross margin" matched with no number
        # captured and float(None) crashed answer_question.
        assert extract_percentage("Gross margin was 40%.", "gross margin|operating margin") == 40.0
        assert (
            extract_percentage("operating margin of 12.5 %", "gross margin|operating margin")
            == 12.5
        )

    def test_keyword_without_number_returns_none(self):
        assert extract_percentage("Gross margin improved.", "gross margin|operating margin") is None


class TestExtractCurrencyValue:
    def test_billions_converted_to_millions(self):
        assert extract_currency_value("Revenue, net was $394.3 billion", "revenue") == 394300.0

    def test_lone_comma_is_not_a_number(self):
        # "[\d,]+" used to match the comma in "Revenue, net" and float("") crashed.
        assert extract_currency_value("Revenue, net", "revenue") is None


def test_summary_does_not_crash_on_typical_filing_text():
    text = "Revenue, net increased. Gross margin was 40%. Revenue of $1,200 million."
    summary = generate_quantitative_summary({}, [text])
    assert "Margin: 40.00%" in summary
    # Must not pick up the 40 from the next sentence as revenue.
    assert "Revenue: $1200.00M" in summary


def test_number_in_a_later_sentence_is_ignored():
    assert extract_currency_value("Revenue increased. Margin was 40%.", "revenue") is None


class TestHelpers:
    def test_growth_and_margin(self):
        from etl.financial_metrics import calculate_margin, calculate_yoy_growth

        assert calculate_yoy_growth(110, 100) == pytest.approx(10.0)
        assert calculate_yoy_growth(5, 0) == 0.0
        assert calculate_margin(200, 50) == pytest.approx(25.0)
        assert calculate_margin(0, 50) == 0.0

    def test_format_metric(self):
        from etl.financial_metrics import format_metric

        assert format_metric(None) == "N/A"
        assert format_metric(3.14159, "%", 1) == "3.1%"

    def test_analyze_market_snapshot_momentum(self):
        from etl.financial_metrics import analyze_market_snapshot

        snap = {
            "ticker": "TEST",
            "info": {"trailingPE": 28.5, "dividendYield": 0.01},
            "history": {"Close": {"d1": 100.0, "d2": 110.0}},
        }
        metrics = analyze_market_snapshot(snap)
        assert metrics["ticker"] == "TEST"
        assert metrics["pe_ratio"] == 28.5
        assert metrics["1m_return"] == pytest.approx(10.0)

    def test_summary_with_market_metrics(self):
        summary = generate_quantitative_summary(
            {"pe_ratio": 30.0, "1m_return": -4.2, "dividend_yield": 0.015}, []
        )
        assert "premium valuation" in summary
        assert "down 4.20%" in summary
        assert "Dividend yield of 1.50%" in summary
        assert generate_quantitative_summary({}, []) == ""

    def test_extract_financial_tables(self):
        from etl.financial_metrics import extract_financial_tables

        text = "Revenue: $1,200.5 Net income: 300 Total assets: 9,000 Cash, and equivalents"
        rows = extract_financial_tables(text)
        assert rows == [{"revenue": 1200.5, "net_income": 300.0, "total_assets": 9000.0}]
        assert extract_financial_tables("no numbers here") == []
