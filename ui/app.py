"""Enhanced Streamlit UI with modern design, tabs, and better UX."""

import os
import sys
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import Settings, ensure_directories
from data_pipeline.news import fetch_company_news
from data_pipeline.sec import fetch_latest_filings_text
from data_pipeline.yahoo import fetch_market_snapshot
from etl.ingest import ingest_market_snapshot, ingest_news_articles, ingest_sec_filings
from rag_engine.qa import answer_question

# Page config
st.set_page_config(
    page_title="FinSightAI", page_icon="📊", layout="wide", initial_sidebar_state="expanded"
)

settings = Settings()
ensure_directories(settings)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
    }
    .stButton>button {
        border-radius: 8px;
        height: 3rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .source-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-left: 3px solid #667eea;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Header
st.markdown('<h1 class="main-header">FinSightAI</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">🤖 AI Equity Research Analyst | 📊 Grounded in Real SEC Filings & Market Data</p>',
    unsafe_allow_html=True,
)

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")

    # Ticker input with validation
    ticker = (
        st.text_input(
            "Ticker Symbol",
            value="AAPL",
            max_chars=5,
            help="Enter a valid stock ticker (e.g., AAPL, MSFT, GOOGL)",
        )
        .upper()
        .strip()
    )

    # Index status indicator
    index_path = f"vectors/{ticker}/metadata.jsonl"
    if os.path.exists(index_path):
        try:
            with open(index_path) as f:
                chunk_count = sum(1 for _ in f)
            st.success(f"✅ Indexed: {chunk_count} chunks")

            # Show last updated
            mod_time = datetime.fromtimestamp(os.path.getmtime(index_path))
            st.caption(f"Last updated: {mod_time.strftime('%Y-%m-%d %H:%M')}")
        except Exception as e:
            st.warning(f"⚠️ Index exists but couldn't read: {e}")
    else:
        st.warning(f"⚠️ No data indexed for {ticker}")
        st.info("👆 Click 'Ingest Data' to fetch and index filings")

    st.divider()

    # Ingest button
    ingest_btn = st.button("📥 Ingest Latest Data", use_container_width=True, type="secondary")

    if ingest_btn:
        if not settings.sec_api_key:
            st.error("❌ SEC_API_KEY not configured")
            st.info("Set SEC_API_KEY in your .env file")
        else:
            with st.spinner(f"🔄 Fetching data for {ticker}..."):
                try:
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    # Fetch filings
                    status_text.text("📄 Fetching SEC filings...")
                    progress_bar.progress(20)
                    filings = fetch_latest_filings_text(
                        ticker=ticker,
                        api_key=settings.sec_api_key,
                        form_types=("10-Q", "10-K"),
                        limit=2,
                    )

                    if not filings:
                        st.warning(f"No filings found for {ticker}")
                    else:
                        total_chunks = 0

                        # Ingest filings
                        status_text.text("⚙️ Processing SEC filings...")
                        progress_bar.progress(40)
                        total_chunks += ingest_sec_filings(settings, filings, vector_subdir=ticker)

                        # Fetch and ingest news
                        if settings.newsapi_key:
                            status_text.text("📰 Fetching news articles...")
                            progress_bar.progress(60)
                            articles = fetch_company_news(
                                settings.newsapi_key, query=ticker, days=7, page_size=25
                            )
                            total_chunks += ingest_news_articles(
                                settings, articles, vector_subdir=ticker
                            )

                        # Fetch and ingest market data
                        status_text.text("📊 Fetching market snapshot...")
                        progress_bar.progress(80)
                        snapshot = fetch_market_snapshot(ticker)
                        if snapshot:
                            total_chunks += ingest_market_snapshot(
                                settings, snapshot, vector_subdir=ticker
                            )

                        progress_bar.progress(100)
                        status_text.empty()
                        st.success(f"✅ Indexed {total_chunks} chunks for {ticker}")
                        st.balloons()
                        st.rerun()

                except Exception as e:
                    st.error(f"❌ Error during ingestion: {str(e)}")
                    st.info("💡 Check your API keys and network connection")

    st.divider()

    # Analyst persona selector
    st.subheader("👤 Analyst Persona")
    persona_options = {
        "🏦 CFA Analyst": "cfa",
        "📺 Retail Investor": "retail",
        "🐻 Bear/Skeptic": "skeptic",
        "📊 Quant/Data": "quant",
        "🚀 Growth Investor": "growth",
        "💰 Value Investor": "value",
    }
    persona_display = st.selectbox(
        "Choose your analyst style",
        options=list(persona_options.keys()),
        index=0,
        help="Each persona has unique investment philosophy and communication style",
    )
    persona = persona_options[persona_display]

    # Show persona description
    persona_descriptions = {
        "cfa": "Institutional, quantitative, ratings-focused",
        "retail": "Conversational, jargon-free, educational",
        "skeptic": "Contrarian, risk-focused, investigative",
        "quant": "Data-driven, statistical, emotionless",
        "growth": "Visionary, long-term, disruption-focused",
        "value": "Conservative, margin-of-safety, cash-flow focused",
    }
    st.caption(f"_{persona_descriptions[persona]}_")

# Main content area
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("💬 Ask Your AI Analyst")

    # Question templates
    templates = {
        "Custom": "",
        "Investment Decision": f"Should I buy {ticker} stock?",
        "Risk Analysis": f"What are the main risks for {ticker}?",
        "Growth Prospects": f"What's the growth potential for {ticker}?",
        "Competitive Position": f"How does {ticker} compare to competitors?",
        "Financial Health": f"Analyze {ticker}'s financial health",
        "Latest News": f"What's the latest news about {ticker}?",
    }

    template = st.selectbox("Question Template", list(templates.keys()))
    question = st.text_area(
        "Your Question",
        value=templates[template],
        height=100,
        placeholder=f"e.g., Should I buy {ticker}? What are the main risks?",
        help="Ask anything about the company's financials, risks, or prospects",
    )

    # Action buttons
    col_ask, col_clear = st.columns([4, 1])
    with col_ask:
        ask_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)
    with col_clear:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.last_result = None
            st.rerun()

with col2:
    st.subheader("📊 Quick Stats")

    if st.session_state.last_result:
        result = st.session_state.last_result
        grounding = result.get("grounding_score", 0)

        # Grounding score with color
        if grounding > 0.8:
            st.metric("🎯 Confidence", f"{grounding:.1%}", delta="High", delta_color="normal")
        elif grounding > 0.6:
            st.metric("⚠️ Confidence", f"{grounding:.1%}", delta="Medium", delta_color="normal")
        else:
            st.metric("⚠️ Confidence", f"{grounding:.1%}", delta="Low", delta_color="inverse")

        st.metric("📚 Sources", len(result.get("context", [])))
        st.metric("🤖 Model", result.get("model_route", "N/A"))
    else:
        st.info("Ask a question to see stats")

# Process question
if ask_btn:
    if not question.strip():
        st.error("Please enter a question")
    elif not os.path.exists(f"vectors/{ticker}/metadata.jsonl"):
        st.error(f"No data indexed for {ticker}. Please ingest data first.")
    else:
        try:
            with st.spinner(f"🧠 {persona_display} is analyzing..."):
                result = answer_question(
                    settings, vector_subdir=ticker, question=question, persona=persona, top_k=6
                )
                st.session_state.last_result = result

                # Add to history
                st.session_state.history.append(
                    {
                        "ticker": ticker,
                        "question": question,
                        "answer": result["answer"][:200] + "...",
                        "grounding": result["grounding_score"],
                        "persona": persona_display,
                        "timestamp": datetime.now(),
                    }
                )

        except Exception as e:
            st.error(f"❌ Error generating answer: {str(e)}")
            st.info("💡 Try: 1) Check API keys, 2) Re-ingest data, 3) Simplify question")
            st.exception(e)

# Display results
if st.session_state.last_result:
    result = st.session_state.last_result

    st.divider()

    # Tabs for organized display
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📝 Answer", "📊 Metrics & Sentiment", "🔍 Source Citations", "📜 History"]
    )

    with tab1:
        st.markdown(f"### {persona_display} Analysis")

        # Grounding indicator badge
        grounding = result["grounding_score"]
        if grounding > 0.8:
            st.success(f"🎯 **High Confidence** | Grounding Score: {grounding:.1%}")
        elif grounding > 0.6:
            st.info(f"⚠️ **Moderate Confidence** | Grounding Score: {grounding:.1%}")
        else:
            st.warning(f"⚠️ **Low Confidence** | Grounding Score: {grounding:.1%}")
            st.caption(
                "This answer may lack sufficient supporting evidence from available documents."
            )

        st.markdown("---")

        # Display answer
        st.markdown(result["answer"])

        # Export button
        st.download_button(
            label="📄 Export as Text",
            data=(
                f"FinSightAI Analysis\n\nTicker: {ticker}\nPersona: {persona_display}\n"
                f"Question: {question}\n\n{result['answer']}"
            ),
            file_name=f"finsight_{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
        )

    with tab2:
        st.subheader("📊 Analysis Metrics")

        # Key metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Grounding Score", f"{grounding:.1%}")
        col2.metric("Sources Used", len(result["context"]))
        col3.metric("Model Route", result["model_route"])

        # Sentiment analysis
        metrics = result.get("quantitative_metrics", {})
        sentiment_data = metrics.get("sentiment", {})
        conf_score = sentiment_data.get("overall_confidence")

        if conf_score is not None:
            col4.metric("Sentiment", f"{conf_score:.0f}/100")

            st.markdown("---")
            st.subheader("😊 Sentiment Breakdown")

            # Sentiment chart
            sentiment_scores = sentiment_data.get("sentiment_breakdown", [])
            if sentiment_scores:
                fig = go.Figure()

                fig.add_trace(
                    go.Bar(
                        name="Positive",
                        x=[f"Source {i+1}" for i in range(len(sentiment_scores))],
                        y=[s.get("positive", 0) * 100 for s in sentiment_scores],
                        marker_color="#10b981",
                    )
                )
                fig.add_trace(
                    go.Bar(
                        name="Neutral",
                        x=[f"Source {i+1}" for i in range(len(sentiment_scores))],
                        y=[s.get("neutral", 0) * 100 for s in sentiment_scores],
                        marker_color="#6b7280",
                    )
                )
                fig.add_trace(
                    go.Bar(
                        name="Negative",
                        x=[f"Source {i+1}" for i in range(len(sentiment_scores))],
                        y=[s.get("negative", 0) * 100 for s in sentiment_scores],
                        marker_color="#ef4444",
                    )
                )

                fig.update_layout(
                    barmode="stack",
                    title="Sentiment Distribution Across Sources",
                    xaxis_title="Retrieved Sources",
                    yaxis_title="Sentiment Percentage",
                    height=400,
                )

                st.plotly_chart(fig, use_container_width=True)
        else:
            col4.metric("Sentiment", "N/A")

    with tab3:
        st.subheader("🔍 Retrieved Sources & Citations")
        st.caption(
            f"Showing {len(result['context'])} most relevant sources used to generate the answer"
        )

        for i, ctx in enumerate(result["context"], 1):
            md = ctx.get("metadata", {})
            with st.expander(
                f"**[{i}] {md.get('title', 'Source')} ({md.get('source_type', 'N/A')})**",
                expanded=i <= 2,
            ):
                # Source metadata
                col1, col2, col3 = st.columns(3)
                col1.metric(
                    "Relevance Score", f"{ctx.get('score', ctx.get('rerank_score', 0)):.3f}"
                )
                col2.markdown(f"**Type:** {md.get('source_type', 'N/A')}")
                col3.markdown(f"**Section:** {md.get('section', 'N/A')}")

                st.markdown("---")

                # Source text
                st.markdown("**Excerpt:**")
                st.write(ctx["text"])

                # Source URL
                if md.get("source_url"):
                    st.markdown(f"[🔗 View Original Source]({md['source_url']})")

    with tab4:
        st.subheader("📜 Question History")

        if st.session_state.history:
            for h in reversed(st.session_state.history[-10:]):
                with st.expander(
                    f"{h['timestamp'].strftime('%H:%M:%S')} - {h['ticker']} ({h['persona']})"
                ):
                    st.markdown(f"**Q:** {h['question']}")
                    st.markdown(f"**A:** {h['answer']}")
                    st.caption(f"Grounding: {h['grounding']:.1%}")
        else:
            st.info("No questions asked yet")

# Footer
st.divider()
st.caption(
    "FinSightAI v0.2 | Built with Streamlit, FAISS, and Google Gemini | Data from SEC EDGAR, NewsAPI, Yahoo Finance"
)
