"""Page-level retrieval evaluation of FinSightAI on FinanceBench (10-K and 10-Q questions).

What it measures
----------------
For each FinanceBench question about a 10-K or 10-Q, the filing is indexed on its own (as the
app indexes one ticker), the shipped ``Retriever`` returns ``top_k`` chunks, and a question is a
hit when at least one retrieved chunk overlaps a gold evidence page by ``--min-overlap``
characters. No LLM is called, so no API keys are needed.

Configurations
--------------
- ``shipped_rerank``: ``Retriever`` as shipped, cross-encoder reranking on (the default).
- ``shipped_no_rerank``: ``Retriever`` with ``RERANKER_ENABLED=false``.
- ``dense_top_k`` (diagnostic): plain FAISS top-k, no reranker, no section-diversity heuristic.
- ``rerank_top_k`` (diagnostic): cross-encoder over the same candidates, no diversity heuristic.

The ingestion path mirrors ``etl.ingest.ingest_sec_filings`` (``clean_html_to_text``,
``normalize_text_sections``, ``chunk_sec_filing`` with 1200/150, same metadata) but cleans page
by page so each chunk can be mapped back to PDF pages. Cleaning collapses whitespace, so joining
the cleaned pages with a space gives the same text as cleaning the whole document.

Data (not included in this repository; FinanceBench is CC BY-NC 4.0)
---------------------------------------------------------------------
- Questions: ``financebench_merged.jsonl`` from https://huggingface.co/datasets/PatronusAI/financebench
- Filings: the ``pdfs/`` folder of https://github.com/patronus-ai/financebench
- Text extraction uses ``pdftotext -layout`` (poppler-utils).

Usage
-----
    python -m eval.financebench_retrieval \
        --questions /path/financebench_merged.jsonl --pdf-dir /path/financebench/pdfs \
        --out eval/results
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import tempfile
import time
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from config.settings import Settings
from etl.chunking import chunk_sec_filing
from etl.preprocess_text import clean_html_to_text, normalize_text_sections
from rag_engine.embeddings import Embeddings
from rag_engine.retriever import Retriever
from rag_engine.vectorstore import FaissVectorStore

DOC_TYPES = ("10k", "10q")
CONFIGS = ("shipped_rerank", "shipped_no_rerank", "dense_top_k", "rerank_top_k")


def load_questions(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r["doc_type"] in DOC_TYPES]


def pdf_pages(pdf_path: str) -> List[str]:
    out = subprocess.run(
        ["pdftotext", "-layout", "-q", pdf_path, "-"], capture_output=True, check=True
    ).stdout.decode("utf-8", errors="ignore")
    return out.split("\f")


def build_document(pages: Sequence[str]) -> Tuple[str, List[Tuple[int, int]]]:
    """Clean each page like the ingestion pipeline and return text plus page char spans."""
    parts, spans, pos = [], [], 0
    for page in pages:
        cleaned = normalize_text_sections(clean_html_to_text(page)) if page.strip() else ""
        spans.append((pos, pos + len(cleaned)))
        parts.append(cleaned)
        pos += len(cleaned) + 1  # joined with a single space
    return " ".join(parts), spans


def index_document(
    settings: Settings, embedder: Embeddings, subdir: str, doc_name: str, text: str
) -> List[dict]:
    """Chunk, embed and index one filing; record each chunk's character offset."""
    metadata = {
        "ticker": doc_name.split("_")[0],
        "filing_type": doc_name.split("_")[-1],
        "title": doc_name,
        "source_type": "filing",
    }
    chunks = chunk_sec_filing(text, metadata, chunk_size=1200, overlap=150)
    hint = 0
    for c in chunks:
        start = text.find(c["text"], max(0, hint - 2000))
        if start < 0:
            start = text.find(c["text"])
        c["metadata"]["char_start"] = start
        c["metadata"]["char_end"] = start + len(c["text"])
        hint = start if start >= 0 else hint
    store = FaissVectorStore(
        directory=os.path.join(settings.vector_store_dir, subdir),
        dim=embedder.model.get_sentence_embedding_dimension(),
    )
    vectors = embedder.embed_texts([c["text"] for c in chunks])
    store.add(vectors, [c["metadata"] | {"text": c["text"]} for c in chunks])
    store.save()
    return chunks


def chunk_pages(md: dict, spans: List[Tuple[int, int]], min_overlap: int) -> Set[int]:
    s, e = md.get("char_start", -1), md.get("char_end", -1)
    if s < 0:
        return set()
    return {i for i, (ps, pe) in enumerate(spans) if min(e, pe) - max(s, ps) >= min_overlap}


def first_hit_rank(results: List[dict], gold: Set[int], spans, min_overlap: int) -> int:
    for rank, item in enumerate(results, 1):
        if chunk_pages(item["metadata"], spans, min_overlap) & gold:
            return rank
    return 0


def pages_covered(results: List[dict], gold: Set[int], spans, min_overlap: int) -> float:
    found: Set[int] = set()
    for item in results:
        found |= chunk_pages(item["metadata"], spans, min_overlap) & gold
    return len(found) / len(gold)


def run_configs(r_rerank: Retriever, r_plain: Retriever, question: str, top_k: int) -> Dict:
    out = {
        "shipped_rerank": r_rerank.retrieve(question, top_k=top_k),
        "shipped_no_rerank": r_plain.retrieve(question, top_k=top_k),
    }
    # Diagnostics: same candidate pool the shipped reranker sees, without the diversity heuristic.
    qvec = r_plain.embedder.embed_query(question)
    cands = [
        {"text": md.get("text", ""), "metadata": md, "score": s}
        for md, s in r_plain.vs.search(qvec, top_k=top_k * 3)
    ]
    out["dense_top_k"] = cands[:top_k]
    if r_rerank._cross_encoder is not None and cands:
        scores = r_rerank._cross_encoder.predict([[question, c["text"]] for c in cands])
        order = np.argsort(-np.asarray(scores))
        out["rerank_top_k"] = [cands[i] for i in order[:top_k]]
    else:
        out["rerank_top_k"] = []
    return out


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10000, seed: int = 0
) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def summarise(per_q: List[dict], top_k: int) -> Dict:
    summary = {}
    for cfg in CONFIGS:
        hits = [1.0 if q[cfg]["rank"] else 0.0 for q in per_q]
        rr = [1.0 / q[cfg]["rank"] if q[cfg]["rank"] else 0.0 for q in per_q]
        cov = [q[cfg]["coverage"] for q in per_q]
        lo, hi = bootstrap_ci(hits)
        by_type = {}
        for key in ("doc_type", "question_type"):
            for val in sorted({q[key] for q in per_q}):
                sub = [h for h, q in zip(hits, per_q) if q[key] == val]
                by_type[f"{key}={val}"] = {
                    "n": len(sub),
                    f"hit@{top_k}": round(sum(sub) / len(sub), 4),
                }
        summary[cfg] = {
            f"hit@{top_k}": round(sum(hits) / len(hits), 4),
            f"hit@{top_k}_95ci": [round(lo, 4), round(hi, 4)],
            f"mrr@{top_k}": round(sum(rr) / len(rr), 4),
            f"evidence_page_recall@{top_k}": round(sum(cov) / len(cov), 4),
            "breakdown": by_type,
        }
    a = [1.0 if q["shipped_rerank"]["rank"] else 0.0 for q in per_q]
    b = [1.0 if q["shipped_no_rerank"]["rank"] else 0.0 for q in per_q]
    diff = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(diff)
    summary["paired_difference_rerank_minus_no_rerank"] = {
        f"hit@{top_k}": round(sum(diff) / len(diff), 4),
        "95ci": [round(lo, 4), round(hi, 4)],
        "questions_only_rerank_hits": int(sum(1 for d in diff if d > 0)),
        "questions_only_no_rerank_hits": int(sum(1 for d in diff if d < 0)),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", required=True)
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--top-k", type=int, default=6, help="answer_question uses top_k=6")
    ap.add_argument("--min-overlap", type=int, default=100)
    args = ap.parse_args()

    questions = load_questions(args.questions)
    by_doc: Dict[str, List[dict]] = {}
    for q in questions:
        by_doc.setdefault(q["doc_name"], []).append(q)

    t0 = time.time()
    per_q: List[dict] = []
    n_chunks = 0
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings()
        settings.vector_store_dir = tmp
        settings.reranker_enabled = True
        plain_settings = Settings()
        plain_settings.vector_store_dir = tmp
        plain_settings.reranker_enabled = False
        embedder = Embeddings(settings)

        for d_i, (doc, qs) in enumerate(sorted(by_doc.items()), 1):
            pages = pdf_pages(os.path.join(args.pdf_dir, f"{doc}.pdf"))
            text, spans = build_document(pages)
            n_chunks += len(index_document(settings, embedder, doc, doc, text))
            r_rerank = Retriever(settings, vector_subdir=doc)
            r_plain = Retriever(plain_settings, vector_subdir=doc)
            for q in qs:
                gold = {e["evidence_page_num"] for e in q["evidence"]}
                results = run_configs(r_rerank, r_plain, q["question"], args.top_k)
                row = {
                    "financebench_id": q["financebench_id"],
                    "doc_name": doc,
                    "doc_type": q["doc_type"],
                    "question_type": q["question_type"],
                    "gold_pages": sorted(gold),
                }
                for cfg in CONFIGS:
                    res = results[cfg]
                    row[cfg] = {
                        "rank": first_hit_rank(res, gold, spans, args.min_overlap),
                        "coverage": pages_covered(res, gold, spans, args.min_overlap),
                    }
                per_q.append(row)
            print(
                f"[{d_i}/{len(by_doc)}] {doc}: {len(qs)} questions, {time.time() - t0:.0f}s",
                flush=True,
            )

    summary = {
        "dataset": "FinanceBench open-source subset (PatronusAI), 10-K and 10-Q questions",
        "n_questions": len(per_q),
        "n_documents": len(by_doc),
        "n_chunks_indexed": n_chunks,
        "top_k": args.top_k,
        "hit_rule": f"a retrieved chunk overlaps a gold evidence page by >= {args.min_overlap} chars",
        "embedding_model": Settings().embedding_model_name,
        "reranker_model": Settings().cross_encoder_model_name,
        "runtime_seconds": round(time.time() - t0, 1),
        "results": summarise(per_q, args.top_k),
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "financebench_retrieval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "financebench_retrieval_per_question.jsonl"), "w") as f:
        for row in per_q:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(summary["results"], indent=2))


if __name__ == "__main__":
    main()
