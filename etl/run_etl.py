"""Run a minimal ETL job: fetch filings, preprocess, index, and score sentiment."""

import logging
import os

from dotenv import load_dotenv

from config.settings import Settings
from data_pipeline.news import fetch_company_news
from data_pipeline.sec import fetch_latest_filings_text
from etl.ingest import ingest_sec_filings
from etl.preprocess_text import clean_html_to_text, normalize_text_sections
from etl.sentiment import SentimentAnalyzer

load_dotenv()
logging.basicConfig(level=logging.INFO)


def main():
    settings = Settings()
    ticker = "AAPL"

    # 1️⃣ Fetch data
    filings = fetch_latest_filings_text(ticker, api_key=os.getenv("SEC_API_KEY"))
    if not filings:
        logging.error("No filings found.")
        return

    for f in filings:
        html = f["text"]
        f["text"] = normalize_text_sections(clean_html_to_text(html))

    # 2️⃣ Ingest & embed
    count = ingest_sec_filings(settings, filings, vector_subdir=ticker)
    logging.info(f"✅ Ingested {count} chunks into vector DB.")

    # 3️⃣ Sentiment (optional)
    analyzer = SentimentAnalyzer()
    headlines = []
    if settings.newsapi_key:
        news = fetch_company_news(settings.newsapi_key, query=ticker, days=7, page_size=25)
        headlines = [a["title"] for a in news if a.get("title")]
    if headlines:
        scores = analyzer.score_texts(headlines)
        confidence = analyzer.company_confidence_score(scores)
        logging.info(f"📊 Company Confidence Score ({ticker}): {confidence:.2f}")
    else:
        logging.info("No recent headlines for sentiment analysis.")


if __name__ == "__main__":
    main()
