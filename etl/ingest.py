"""ETL ingestion: chunk documents (filings/news/snapshots), embed, and index into FAISS."""

import logging
from typing import Any, Dict, List

from config.settings import Settings, ensure_directories
from etl.chunking import chunk_sec_filing, chunk_text
from etl.preprocess_text import clean_html_to_text, normalize_text_sections
from rag_engine.embeddings import Embeddings
from rag_engine.vectorstore import FaissVectorStore

logger = logging.getLogger(__name__)


def ingest_sec_filings(
    settings: Settings,
    filings: List[Dict[str, Any]],
    vector_subdir: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> int:
    """ETL ingestion pipeline: chunk, embed, and store SEC filings."""
    ensure_directories(settings)
    embedder = Embeddings(settings)
    dim = embedder.model.get_sentence_embedding_dimension()
    vs = FaissVectorStore(directory=f"{settings.vector_store_dir}/{vector_subdir}", dim=dim)

    total_chunks = 0
    for filing in filings:
        # Clean HTML and normalize headers so section regexes match reliably
        text = normalize_text_sections(clean_html_to_text(filing["text"]))
        metadata = {
            "ticker": filing.get("ticker"),
            "filing_type": filing.get("filing_type"),
            "filed_at": filing.get("filed_at"),
            "accession_no": filing.get("accession_no"),
            "source_url": filing.get("source_url"),
            "title": filing.get("title", filing.get("filing_type", "Filing")),
            "source_type": "filing",
        }
        chunks = chunk_sec_filing(text, metadata, chunk_size=chunk_size, overlap=overlap)
        vectors = embedder.embed_texts([c["text"] for c in chunks])
        vs.add(vectors, [c["metadata"] | {"text": c["text"]} for c in chunks])
        total_chunks += len(chunks)
        logger.info(f"Embedded {len(chunks)} chunks for {metadata['ticker']}")
    vs.save()
    logger.info(f"Total embedded chunks: {total_chunks}")
    return total_chunks


def ingest_news_articles(
    settings: Settings,
    articles: List[Dict[str, Any]],
    vector_subdir: str,
    chunk_size: int = 800,
    overlap: int = 80,
) -> int:
    """Ingest company news articles: chunk title/description as text and index."""
    if not articles:
        return 0
    ensure_directories(settings)
    embedder = Embeddings(settings)
    dim = embedder.model.get_sentence_embedding_dimension()
    vs = FaissVectorStore(directory=f"{settings.vector_store_dir}/{vector_subdir}", dim=dim)

    total_chunks = 0
    for a in articles:
        title = (a.get("title") or "").strip()
        desc = (a.get("description") or "").strip()
        if not (title or desc):
            continue
        text = f"{title}\n\n{desc}"
        parts = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        metadatas = []
        for i, part in enumerate(parts):
            metadatas.append(
                {
                    "ticker": vector_subdir.upper(),
                    "section": "News",
                    "source_type": "news",
                    "title": title or "News",
                    "source_url": a.get("url"),
                    "published_at": a.get("published_at"),
                    "chunk_id": i,
                    "text": part,
                }
            )
        if metadatas:
            vectors = embedder.embed_texts([m["text"] for m in metadatas])
            vs.add(vectors, metadatas)
            total_chunks += len(metadatas)
    vs.save()
    logger.info(f"Ingested news chunks: {total_chunks}")
    return total_chunks


def _snapshot_to_text(snapshot: Dict[str, Any]) -> str:
    """Render yahoo snapshot dict into a brief textual document."""
    lines = []
    lines.append(f"Ticker: {snapshot.get('ticker')}")
    if snapshot.get("latest_close") is not None:
        lines.append(
            f"Latest close: {snapshot.get('latest_close')} {snapshot.get('currency') or ''}".strip()
        )
    for key in [
        "marketCap",
        "trailingPE",
        "forwardPE",
        "dividendYield",
        "fiftyTwoWeekHigh",
        "fiftyTwoWeekLow",
        "sector",
    ]:
        if snapshot.get(key) is not None:
            lines.append(f"{key}: {snapshot.get(key)}")
    return "\n".join(lines)


def ingest_market_snapshot(
    settings: Settings,
    snapshot: Dict[str, Any],
    vector_subdir: str,
) -> int:
    """Ingest a single market snapshot as one small document."""
    if not snapshot:
        return 0
    ensure_directories(settings)
    embedder = Embeddings(settings)
    dim = embedder.model.get_sentence_embedding_dimension()
    vs = FaissVectorStore(directory=f"{settings.vector_store_dir}/{vector_subdir}", dim=dim)

    text = _snapshot_to_text(snapshot)
    metadatas = [
        {
            "ticker": vector_subdir.upper(),
            "section": "Market Snapshot",
            "source_type": "market",
            "title": "Market Snapshot",
            "source_url": None,
            "chunk_id": 0,
            "text": text,
        }
    ]
    vectors = embedder.embed_texts([text])
    vs.add(vectors, metadatas)
    vs.save()
    logger.info("Ingested market snapshot chunk: 1")
    return 1
