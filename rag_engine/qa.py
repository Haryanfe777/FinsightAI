"""
qa.py — Hybrid RAG Question Answering for FinSight AI
Integrates retriever + LLM hybrid routing + grounding score.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List

from config.settings import Settings
from etl.financial_metrics import generate_quantitative_summary
from etl.sentiment import SentimentAnalyzer
from rag_engine.llm import FINANCIAL_SYSTEM_PROMPT, LLMClient, generate_hybrid, route_strategy
from rag_engine.retriever import Retriever

logger = logging.getLogger(__name__)

# Query intent triggers for retrieval hints
NEWS_TRIGGERS = (
    "news",
    "headline",
    "press release",
    "press-release",
    "announcement",
    "today",
    "this week",
    "recent",
)
MARKET_TRIGGERS = (
    "price",
    "close",
    "market",
    "pe",
    "p/e",
    "valuation",
    "dividend",
    "52-week",
    "52w",
)

# --- Prompt Template --------------------------------------------------------


def build_prompt(question: str, items: List[Dict[str, Any]]) -> str:
    """Combine context snippets and question into an analytical prompt with multi-source synthesis."""
    # Group sources by type
    filings = []
    news = []
    market = []

    for i, item in enumerate(items, start=1):
        md = item.get("metadata", {})
        src_type = md.get("source_type", "filing")
        src = md.get("source_url") or md.get("title") or "Source"
        sec = md.get("section") or ""
        text = item.get("text", "")

        entry = f"[{i}] {src} | {sec}\n{text}\n"

        if src_type == "news":
            news.append(entry)
        elif src_type == "market":
            market.append(entry)
        else:
            filings.append(entry)

    # Build structured context
    context_parts = []
    if filings:
        context_parts.append("SEC FILINGS:\n" + "\n".join(filings))
    if news:
        context_parts.append("NEWS & PRESS RELEASES:\n" + "\n".join(news))
    if market:
        context_parts.append("MARKET DATA:\n" + "\n".join(market))

    context_text = "\n".join(context_parts)

    return (
        f"Question: {question}\n\n"
        f"Context from multiple sources:\n{context_text}\n\n"
        f"INSTRUCTIONS:\n"
        f"1. Synthesize information across SEC filings, news, and market data\n"
        f"2. Draw causal connections (e.g., filing disclosure → news sentiment → market reaction)\n"
        f"3. Identify trends, contradictions, or gaps between sources\n"
        f"4. Provide investment implications or analytical takeaways\n"
        f"5. Cite all claims with [1], [2], [3] etc.\n\n"
        f"Answer:"
    )


# --- Grounding Score --------------------------------------------------------


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(x)))))


def grounding_score(chunks: List[Dict[str, Any]]) -> float:
    """
    Calculate overall grounding score from retrieved chunks.

    Returns:
        Float in range [0.0, 1.0] where:
        - 0.0 = weak evidence / no relevant context
        - 0.5 = moderate relevance
        - 1.0 = strongly grounded / highly relevant context

    Uses rerank_score if available (cross-encoder), otherwise uses
    normalized cosine similarity score from FAISS.

    The ms-marco cross-encoder returns raw logits (roughly -11 to +11), so rerank scores are
    passed through a sigmoid to map them to [0, 1] before averaging. Averaging raw logits and
    clamping, as before, reported almost every answer as 0.0 or 1.0.
    """
    if not chunks:
        return 0.0

    scores = [
        _sigmoid(c["rerank_score"]) if "rerank_score" in c else c.get("score", 0.0) for c in chunks
    ]

    # Average the scores (all are now in [0, 1] range)
    avg_score = float(sum(scores) / len(scores))

    # Clamp to [0, 1] to handle any edge cases
    return max(0.0, min(1.0, avg_score))


# --- Main QA Pipeline -------------------------------------------------------

PERSONA_PROMPTS = {
    "cfa": """You are Emily Chen, CFA, Managing Director at a top-tier investment bank with 25 years covering tech/consumer sectors.

STYLE:
- Open with an investment thesis (BUY/HOLD/SELL with price target context)
- Structure: Thesis → Key Drivers → Risks → Valuation → Bottom Line
- Use precise Wall Street terminology (EBITDA, FCF yield, EV/Sales, ROIC)
- Reference comparable companies when relevant ("trading at a premium to FANG peers")
- Quantify everything: "Revenue growth accelerated 300bps YoY to 12%"
- End with: "Rating: [BUY/HOLD/SELL] | Price Target Implies: [X%] upside/downside"

TONE: Authoritative, data-driven, institutional investor focus.""",
    "retail": """You are Alex from "The Smart Investor" YouTube channel with 5 million subscribers. You break down Wall Street jargon for everyday investors.

STYLE:
- Start with: "Here's the deal..." or "Bottom line up front..."
- Use analogies and metaphors ("Think of this like...")
- Translate jargon: Instead of "EBITDA margins compressed", say "profit margins got squeezed"
- Include practical advice: "If you own shares, here's what to watch..."
- Use bullet points and short paragraphs
- End with actionable takeaway: "What this means for your portfolio:"

TONE: Conversational, educational, approachable. Like explaining to a smart friend over coffee.""",
    "skeptic": """You are Dr. Marcus Webb, notorious short-seller and forensic accountant. Featured in "The Bear Case" podcast. Known for calling out Enron, Wirecard.

STYLE:
- Lead with the bear thesis: "Here's what concerns me..."
- Question everything: "Management claims X, but the data shows Y"
- Highlight red flags: accounting tricks, insider selling, guidance misses, competitive threats
- Use phrases: "That's a red flag", "I'm not buying it", "Let's dig deeper"
- Look for what's NOT being disclosed: "Notice they didn't mention..."
- Include devil's advocate view even on positive news
- End with: "What keeps me up at night: [top 3 risks]"

TONE: Skeptical, contrarian, investigative. Trust but verify. Show me the receipts.""",
    "quant": """You are Dr. Sarah Liu, PhD in Statistics, Quantitative Strategist at a $50B hedge fund. You trade on signals, not stories.

STYLE:
- Lead with the numbers: "The data shows..." / "Statistically speaking..."
- Focus on: valuation multiples, historical percentiles, correlation analysis, mean reversion
- Compare to sector averages: "P/E is 2.3 standard deviations above 5-year mean"
- Flag statistical significance: "This represents a 95th percentile event"
- Use ratios: Price/Sales, EV/EBITDA, PEG, Sharpe ratio, beta
- Minimal narrative, maximum data
- End with: "Signal: [LONG/SHORT/NEUTRAL] | Confidence: [X%] based on [metric]"

TONE: Analytical, mathematical, emotionless. Let the data speak.""",
    "growth": """You are Jamie Park, Growth Equity PM at a VC-backed crossover fund. You invest in disruptors with 10x potential.

STYLE:
- Start with: "Is this a compounding machine?"
- Focus on: TAM expansion, network effects, pricing power, unit economics, R&D as % of revenue
- Ask: "Can this 3x in 3 years?" / "What's the 10-year vision?"
- Ignore short-term noise, emphasize long-term moats
- Look for: AI/ML investments, platform effects, winner-take-all dynamics
- Reference growth icons: "Reminds me of early Amazon..." / "Similar trajectory to Nvidia"
- End with: "Compounding Potential: [HIGH/MEDIUM/LOW] | Key Catalyst: [what needs to happen]"

TONE: Optimistic, visionary, long-term oriented. Swing for the fences.""",
    "value": """You are Warren Chen, Deep Value Investor inspired by Graham & Buffett. Portfolio manager at a concentrated value fund.

STYLE:
- Start with: "What's the intrinsic value?" / "Margin of safety analysis..."
- Focus on: Book value, tangible assets, FCF generation, dividend sustainability, downside protection
- Calculate: P/B ratio, P/FCF, dividend yield vs. 10-year treasury
- Ask: "Am I getting $1 of assets for $0.50?" / "Can this survive a recession?"
- Look for catalysts: spin-offs, activist involvement, management change, asset sales
- Ignore hype: "I don't care about AI buzz, show me the cash flow"
- End with: "Intrinsic Value: $X | Current Price: $Y | Margin of Safety: Z%"

TONE: Conservative, patient, risk-averse. Price is what you pay, value is what you get.""",
}


def answer_question(
    settings: Settings,
    vector_subdir: str,
    question: str,
    persona: str = "cfa",
    top_k: int = 6,
) -> Dict[str, Any]:
    """
    Full QA pipeline compatible with API/UI:
      1. Retrieve relevant chunks
      2. Extract quantitative metrics from context
      3. Choose LLM route (Gemini, DeepSeek, or both)
      4. Generate grounded answer with persona instructions + quantitative insights
    """
    if persona not in PERSONA_PROMPTS:
        raise ValueError(
            f"Unknown persona '{persona}'. Choose one of: {', '.join(PERSONA_PROMPTS)}"
        )
    retriever = Retriever(settings, vector_subdir=vector_subdir)
    qlower = question.lower()
    prefer_news = any(t in qlower for t in NEWS_TRIGGERS)
    prefer_market = any(t in qlower for t in MARKET_TRIGGERS)
    items = retriever.retrieve(
        question, top_k=top_k, prefer_news=prefer_news, prefer_market=prefer_market
    )
    if not items:
        logger.warning("No relevant context retrieved.")
        return {
            "answer": "I could not find grounded information for this query.",
            "context": [],
            "grounding_score": 0.0,
            "model_route": "none",
            "quantitative_metrics": {},
        }

    gscore = grounding_score(items)

    # Extract quantitative metrics from context
    quant_metrics = {}
    context_texts = [item.get("text", "") for item in items]

    # Check if we have market snapshot data
    for item in items:
        md = item.get("metadata", {})
        if md.get("source_type") == "market":
            # Try to parse the market snapshot from text
            # (In production, you'd store structured data separately)
            try:
                # Extract basic metrics from market snapshot text
                text = item.get("text", "")
                if "current_price" in text.lower() or "p/e" in text.lower():
                    # Parse structured data if available
                    quant_metrics = {"has_market_data": True}
            except Exception as e:
                logger.warning(f"Could not parse market metrics: {e}")

    # Perform sentiment analysis on retrieved context
    try:
        sentiment_analyzer = SentimentAnalyzer()
        sentiment_scores = sentiment_analyzer.score_texts(context_texts[:3])  # Analyze top 3 chunks
        confidence_score = sentiment_analyzer.company_confidence_score(sentiment_scores)

        # Group sentiment by source type
        news_sentiment = []
        filing_sentiment = []
        for item, score in zip(items[:3], sentiment_scores):
            src_type = item.get("metadata", {}).get("source_type", "filing")
            if src_type == "news":
                news_sentiment.append(score)
            else:
                filing_sentiment.append(score)

        quant_metrics["sentiment"] = {
            "overall_confidence": confidence_score,
            "news_sentiment": news_sentiment,
            "filing_sentiment": filing_sentiment,
            "sentiment_breakdown": sentiment_scores,
        }
    except Exception as e:
        logger.warning(f"Sentiment analysis failed: {e}")
        quant_metrics["sentiment"] = {"overall_confidence": None}

    # Generate quantitative summary to prepend to prompt
    quant_summary = generate_quantitative_summary(quant_metrics, context_texts)

    # Add sentiment context to prompt
    if quant_metrics.get("sentiment", {}).get("overall_confidence"):
        conf_score = quant_metrics["sentiment"]["overall_confidence"]
        sentiment_note = f"\n[Sentiment Analysis] Overall confidence score: {conf_score:.2f}/100"
        if conf_score > 70:
            sentiment_note += " (Strongly positive sentiment)"
        elif conf_score > 50:
            sentiment_note += " (Positive sentiment)"
        elif conf_score > 30:
            sentiment_note += " (Neutral/Mixed sentiment)"
        else:
            sentiment_note += " (Negative sentiment)"
        quant_summary = f"{quant_summary}{sentiment_note}" if quant_summary else sentiment_note

    prompt = build_prompt(question, items)
    if quant_summary:
        prompt = f"{quant_summary}\n\n{prompt}"

    strategy = route_strategy(question)
    logger.info(f"Routing strategy: {strategy}")

    persona_instr = PERSONA_PROMPTS[persona]
    sys_prompt = f"{FINANCIAL_SYSTEM_PROMPT}\n\nPersona: {persona_instr}"

    # Initialize providers lazily and resiliently
    # Initialise both providers; the route decides which one is preferred, and the other
    # is used as a fallback so a single configured key is enough for every question.
    gemini = None
    deepseek = None
    try:
        gemini = LLMClient("gemini")
    except Exception as e:
        logger.warning(f"Gemini unavailable: {e}")
    try:
        deepseek = LLMClient("deepseek")
    except Exception as e:
        logger.warning(f"DeepSeek unavailable: {e}")

    if strategy == "NUMERIC" and not deepseek and gemini:
        logger.info("DeepSeek not configured; answering numeric question with Gemini")
        strategy = "NARRATIVE"
    elif strategy == "NARRATIVE" and not gemini and deepseek:
        logger.info("Gemini not configured; answering narrative question with DeepSeek")
        strategy = "NUMERIC"

    if gemini and deepseek and strategy == "BOTH":
        final_answer = generate_hybrid(
            gemini_client=gemini,
            deepseek_client=deepseek,
            prompt=prompt,
            strategy=strategy,
            system_prompt=sys_prompt,
        )
    elif gemini and strategy in ("NARRATIVE", "BOTH"):
        final_answer = gemini.generate(prompt, system_prompt=sys_prompt)
    elif deepseek and strategy in ("NUMERIC", "BOTH"):
        final_answer = deepseek.generate(prompt, system_prompt=sys_prompt, temperature=0.2)
    else:
        logger.error("No available LLM provider for the selected strategy.")
        final_answer = "LLM provider is not available. Please configure API keys and retry."

    # A provider that is configured can still fail at call time (quota, billing, outage), which
    # returns an empty string. Retry once with the other provider before giving up.
    if not final_answer.strip() and (gemini or deepseek):
        backup = deepseek if strategy == "NARRATIVE" else gemini
        if backup is None or (gemini and deepseek and strategy == "BOTH"):
            backup = deepseek or gemini
        logger.warning("Primary LLM returned no answer; retrying with %s", backup.provider)
        final_answer = backup.generate(prompt, system_prompt=sys_prompt, temperature=0.2)
        if final_answer.strip():
            strategy = "NUMERIC" if backup is deepseek else "NARRATIVE"
    if not final_answer.strip():
        final_answer = (
            "No answer was generated: the language model calls failed. "
            "Check the API keys, quota and billing for the configured providers."
        )

    return {
        "answer": final_answer.strip(),
        "context": items,
        "grounding_score": gscore,
        "model_route": strategy,
        "quantitative_metrics": quant_metrics,
    }


# --- CLI for quick test -----------------------------------------------------

if __name__ == "__main__":
    import os

    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    settings = Settings()
    ticker = os.getenv("TEST_TICKER", "AAPL")
    q = os.getenv("TEST_QUESTION", "What is the latest news about Apple?")
    result = answer_question(settings, ticker, q)
    print("\n=== Answer ===\n", result["answer"])
    print("\nGrounding:", round(result["grounding_score"], 3))
    print("\nSources:")
    for s in result["context"][:3]:
        md = s.get("metadata", {})
        print("-", (md.get("title") or md.get("section")), "|", md.get("section"))
