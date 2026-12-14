"""Answer-level evaluation of FinSightAI on FinanceBench (10-K and 10-Q questions). Needs API keys.

Runs the shipped ``answer_question`` pipeline (retrieval, routing, persona prompt, LLM) on each
question, with the filing indexed on its own exactly as in ``eval/financebench_retrieval.py``.

Scores
------
- ``numeric_match`` (metrics-generated questions only, no LLM involved): the answer contains a
  number within ``--tolerance`` (default 1%) of a number in the gold answer. Unit slips are
  allowed for (x1000 / /1000, for millions vs billions). Lenient and objective.
- ``judge`` (optional, ``--judge gemini``): an LLM grades each answer against the gold answer as
  CORRECT, INCORRECT or NO_ANSWER, following FinanceBench's criteria. Self-grading bias is
  possible when the judge and the answering model share a provider; say so when reporting it.
- ``cites_sources``: the answer contains at least one [n] citation.

Every answer is written out (``*_per_question.jsonl``) so a person can spot-check the grading.
The run resumes: questions already in the output file are skipped.

Usage (from the repository root, with keys in .env)
---------------------------------------------------
    python -m eval.financebench_answers \
        --questions /path/financebench_merged.jsonl --pdf-dir /path/financebench/pdfs \
        --out eval/results --judge gemini --sleep 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from typing import Dict, List, Optional

from config.settings import Settings
from eval.financebench_retrieval import build_document, index_document, load_questions, pdf_pages
from rag_engine.embeddings import Embeddings
from rag_engine.llm import LLMClient
from rag_engine.qa import PERSONA_PROMPTS, answer_question

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

JUDGE_PROMPT = """You are grading an answer to a question about a company's SEC filing.

Question: {question}
Gold answer: {gold}
Model answer: {answer}

Grade the model answer against the gold answer:
- CORRECT: it states the same figure or conclusion as the gold answer. Small rounding
  differences and equivalent units (e.g. $1.58 billion vs $1,577 million) are acceptable.
- INCORRECT: it gives a different figure or conclusion, or contradicts the gold answer.
- NO_ANSWER: it declines, says the information is unavailable, or does not answer.

Reply with exactly one word: CORRECT, INCORRECT or NO_ANSWER."""


def numbers(text: str) -> List[float]:
    out = []
    for m in NUM_RE.findall(text or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def numeric_match(answer: str, gold: str, tolerance: float) -> Optional[bool]:
    gold_nums = [g for g in numbers(gold) if g != 0]
    if not gold_nums:
        return None
    ans_nums = numbers(answer)
    for g in gold_nums:
        for a in ans_nums:
            for scale in (1.0, 1000.0, 0.001):
                if abs(a * scale - g) <= tolerance * abs(g):
                    return True
    return False


def judge(client: LLMClient, question: str, gold: str, answer: str) -> str:
    raw = client.generate(
        JUDGE_PROMPT.format(question=question, gold=gold, answer=answer),
        system_prompt="You are a strict, consistent grader.",
        temperature=0.0,
    )
    word = (raw or "").strip().upper()
    for label in ("NO_ANSWER", "INCORRECT", "CORRECT"):
        if label in word:
            return label
    return "UNPARSEABLE"


def load_done(path: str) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["financebench_id"]: r for r in (json.loads(line) for line in f if line.strip())}


def summarise(rows: List[dict]) -> dict:
    def rate(vals):
        vals = [v for v in vals if v is not None]
        return {"n": len(vals), "rate": round(sum(vals) / len(vals), 4) if vals else None}

    out = {
        "n_questions": len(rows),
        "numeric_match_metrics_questions": rate(
            [r["numeric_match"] for r in rows if r["question_type"] == "metrics-generated"]
        ),
        "cites_sources": rate([r["cites_sources"] for r in rows]),
        "errors": sum(1 for r in rows if r.get("error")),
        "model_routes": {},
    }
    for r in rows:
        out["model_routes"][r.get("model_route")] = (
            out["model_routes"].get(r.get("model_route"), 0) + 1
        )
    judged = [r["judge"] for r in rows if r.get("judge")]
    if judged:
        out["judge"] = {
            label: round(judged.count(label) / len(judged), 4)
            for label in ("CORRECT", "INCORRECT", "NO_ANSWER", "UNPARSEABLE")
        }
        out["judge"]["n"] = len(judged)
        for qt in sorted({r["question_type"] for r in rows}):
            sub = [r["judge"] for r in rows if r["question_type"] == qt and r.get("judge")]
            if sub:
                out["judge"][f"correct_{qt}"] = round(sub.count("CORRECT") / len(sub), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", required=True)
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--persona", default="cfa", choices=sorted(PERSONA_PROMPTS))
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--judge", choices=["gemini", "deepseek", "openai"], default=None)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument(
        "--sleep", type=float, default=0.0, help="seconds between questions (rate limits)"
    )
    ap.add_argument(
        "--limit", type=int, default=None, help="only the first N questions (smoke test)"
    )
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    per_q_path = os.path.join(args.out, "financebench_answers_per_question.jsonl")
    done = load_done(per_q_path)

    questions = load_questions(args.questions)[: args.limit]
    by_doc: Dict[str, List[dict]] = {}
    for q in questions:
        if q["financebench_id"] not in done:
            by_doc.setdefault(q["doc_name"], []).append(q)

    judge_client = LLMClient(args.judge) if args.judge else None
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp, open(per_q_path, "a", encoding="utf-8") as out_f:
        settings = Settings()
        settings.vector_store_dir = tmp
        embedder = Embeddings(settings)
        for d_i, (doc, qs) in enumerate(sorted(by_doc.items()), 1):
            text, _ = build_document(pdf_pages(os.path.join(args.pdf_dir, f"{doc}.pdf")))
            index_document(settings, embedder, doc, doc, text)
            for q in qs:
                row = {
                    "financebench_id": q["financebench_id"],
                    "doc_name": doc,
                    "question_type": q["question_type"],
                    "question": q["question"],
                    "gold_answer": q["answer"],
                }
                try:
                    res = answer_question(
                        settings,
                        vector_subdir=doc,
                        question=q["question"],
                        persona=args.persona,
                        top_k=args.top_k,
                    )
                    answer = res["answer"]
                    row.update(
                        answer=answer,
                        model_route=res["model_route"],
                        grounding_score=res["grounding_score"],
                        cites_sources=bool(re.search(r"\[\d+\]", answer)),
                        numeric_match=numeric_match(answer, q["answer"], args.tolerance),
                    )
                    if judge_client:
                        row["judge"] = judge(judge_client, q["question"], q["answer"], answer)
                except Exception as e:  # keep going; failures are counted in the summary
                    row.update(
                        error=f"{type(e).__name__}: {e}", cites_sources=None, numeric_match=None
                    )
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                done[row["financebench_id"]] = row
                if args.sleep:
                    time.sleep(args.sleep)
            print(
                f"[{d_i}/{len(by_doc)}] {doc}: {len(qs)} questions, {time.time() - t0:.0f}s",
                flush=True,
            )

    rows = [done[q["financebench_id"]] for q in questions if q["financebench_id"] in done]
    summary = {
        "dataset": "FinanceBench open-source subset (PatronusAI), 10-K and 10-Q questions",
        "persona": args.persona,
        "judge_model": f"{args.judge} ({judge_client.model})" if judge_client else None,
        "numeric_tolerance": args.tolerance,
        "results": summarise(rows),
    }
    with open(os.path.join(args.out, "financebench_answers_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
