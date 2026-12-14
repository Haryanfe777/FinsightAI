# Evaluation

## Retrieval on FinanceBench (no API keys needed)

`financebench_retrieval.py` measures whether FinSightAI's retriever finds the page of a filing that
answers a question. It uses the open-source subset of
[FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench): questions written by
financial analysts about public filings, each with the page that holds the evidence. The 127
questions on 10-K and 10-Q filings are used (72 filings); earnings-call and 8-K questions are left out.

**Method.** Each filing is extracted with `pdftotext -layout`, cleaned and chunked exactly as the
ingestion pipeline does (1200 characters, 150 overlap), embedded with all-MiniLM-L6-v2 and indexed
on its own in FAISS, as the app indexes one ticker. The shipped `Retriever` returns the top 6
chunks, the number `answer_question` uses. A question is a hit when a retrieved chunk overlaps a
gold evidence page by at least 100 characters. The gold page labels were checked against the
extracted text: for all 164 evidence pages, the labelled page is the closest match. No LLM is
called and nothing was tuned on these questions. 95% intervals are bootstrap (10,000 resamples).

**Results** (`results/financebench_retrieval_summary.json`, per question in `results/*.jsonl`):

| Configuration | Hit@6 | 95% CI | MRR@6 | Evidence-page recall@6 |
|---|---|---|---|---|
| Shipped retriever, reranker on (default) | **50.4%** (64/127) | 41.7 to 59.1% | 0.301 | 45.1% |
| Shipped retriever, reranker off | 49.6% (63/127) | 40.9 to 58.3% | 0.319 | 44.0% |
| Diagnostic: plain FAISS top 6 | 50.4% | 41.7 to 59.1% | 0.322 | 44.9% |
| Diagnostic: reranker, no section-diversity step | 52.0% | 43.3 to 60.6% | 0.315 | 47.6% |

By slice (shipped default): 10-K 48.2% (n=112), 10-Q 66.7% (n=15); metric questions 60.0% (n=50),
open-ended domain questions 38.0% (n=50), novel questions 55.6% (n=27).

**What this shows.**
- About half the time, the page that answers the question is among the six chunks the LLM sees.
  When it is not, the answer cannot be grounded in the filing, so retrieval is the main limit on
  answer quality.
- The cross-encoder reranker adds no measurable gain here (+0.8 points, 95% CI -7.9 to +9.4; it
  wins 17 questions and loses 16). Its value on this task is unproven.
- The section-diversity step neither clearly helps nor hurts.
- Open-ended domain questions are the weakest slice.

Likely next steps: larger or finance-tuned embeddings, hybrid BM25 + dense retrieval for line items
and figures, and page-aware chunking of financial statements. Any change should be judged on a
held-out split, since these 127 questions have now been looked at.

**Reproduce.** Download `financebench_merged.jsonl` from Hugging Face and the `pdfs/` folder from
[patronus-ai/financebench](https://github.com/patronus-ai/financebench) (CC BY-NC 4.0, not
redistributed here), install poppler-utils, then from the repository root:

```bash
python -m eval.financebench_retrieval --questions financebench_merged.jsonl --pdf-dir financebench/pdfs --out eval/results
```

About an hour on 2 CPU cores.

## Answers on FinanceBench (needs API keys)

`financebench_answers.py` runs the full `answer_question` pipeline (retrieval, routing, persona
prompt, LLM) on the same questions and scores each answer three ways: an objective numeric match
for metric questions (within 1%, allowing for millions vs billions), an optional LLM judge against
the gold answer, and whether the answer cites sources. Every answer is saved so the grading can be
spot-checked by hand. It resumes if interrupted.

```bash
python -m eval.financebench_answers --questions financebench_merged.jsonl --pdf-dir financebench/pdfs --out eval/results --judge gemini --sleep 4
```

No answer-level results have been published yet.
