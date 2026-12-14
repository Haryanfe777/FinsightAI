"""Manual end-to-end check of the RAG pipeline against real LLM APIs.

Needs a populated index (ingest AAPL first) and API keys in .env.
Run from the repository root: python -m scripts.manual_pipeline_check
"""

from dotenv import load_dotenv

from config.settings import Settings
from rag_engine.qa import answer_question

load_dotenv()

# Test configuration
settings = Settings()
ticker = "AAPL"
test_questions = [
    "Should I buy Apple stock?",
    "What are the main risks for Apple?",
    "What's the latest news about Apple?",
]

print("=" * 80)
print("Testing Enhanced FinSightAI RAG Pipeline")
print("=" * 80)

for i, question in enumerate(test_questions, 1):
    print(f"\n{'='*80}")
    print(f"Test {i}: {question}")
    print("=" * 80)

    try:
        result = answer_question(
            settings=settings, vector_subdir=ticker, question=question, persona="cfa", top_k=6
        )

        print(f"\n📊 Model Route: {result['model_route']}")
        print(f"📈 Grounding Score: {result['grounding_score']:.3f}")

        if result.get("quantitative_metrics", {}).get("sentiment"):
            sentiment = result["quantitative_metrics"]["sentiment"]
            if sentiment.get("overall_confidence"):
                print(f"😊 Sentiment Score: {sentiment['overall_confidence']:.2f}/100")

        print(f"\n💡 Answer:\n{result['answer']}")

        print(f"\n📚 Sources ({len(result['context'])} total):")
        for j, ctx in enumerate(result["context"][:3], 1):
            md = ctx.get("metadata", {})
            src_type = md.get("source_type", "unknown")
            section = md.get("section", "N/A")
            title = md.get("title", "N/A")
            print(f"  [{j}] {src_type.upper()}: {title} | {section}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()

print("\n" + "=" * 80)
print("Testing Complete!")
print("=" * 80)
