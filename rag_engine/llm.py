"""
llm.py — Hybrid LLM Orchestrator for FinSight AI
Supports Gemini (narrative) + DeepSeek (numeric/structured) routing.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Literal, Optional

import google.generativeai as genai
from openai import OpenAI

logger = logging.getLogger(__name__)

# --- ROUTING RULES -----------------------------------------------------------

NUMERIC_TRIGGERS = (
    "ratio",
    "p/e",
    "pe",
    "delta",
    "difference",
    "compare",
    "table",
    "calculate",
    "growth",
    "margin",
    "yoy",
    "qoq",
    "increase",
    "decrease",
    "sum",
    "average",
    "numeric",
)


# Whole-word match with an optional plural ending. Plain substring matching misfired:
# "pe" matched "operating" and "expenses", "ratio" matched "operations", "sum" matched "consumer".
_NUMERIC_PATTERN = re.compile(
    r"(?<![a-z])(?:" + "|".join(re.escape(t) for t in NUMERIC_TRIGGERS) + r")(?:e?s)?(?![a-z])"
)


def route_strategy(question: str) -> Literal["NUMERIC", "NARRATIVE", "BOTH"]:
    q = question.lower()
    if _NUMERIC_PATTERN.search(q):
        return "NUMERIC"
    if len(q) > 140:
        return "NARRATIVE"
    return "BOTH"


# --- PROMPTS ----------------------------------------------------------------

FINANCIAL_SYSTEM_PROMPT = """You are a senior CFA-certified equity research analyst with 25 years of experience in fundamental analysis.

ANALYTICAL FRAMEWORK:
- Apply Porter's Five Forces when analyzing competitive position
- Use SWOT framework to identify strengths, weaknesses, opportunities, threats
- Consider DCF implications (cash flow generation, terminal value drivers)
- Analyze margin trends, unit economics, and operating leverage
- Evaluate management quality through capital allocation decisions
- Compare to historical performance (YoY, QoQ trends from different filing periods)
- Benchmark against sector norms when implied by the data (e.g., "Tech sector typically trades at 20-25x P/E")

RESPONSE STYLE:
- Start with a clear investment thesis or key takeaway
- Connect multiple data points to form causal arguments (e.g., "Rising R&D spend [1] positions the company for AI growth [2], which could expand margins [3]")
- Compare to historical trends when possible ("vs. prior quarter", "YoY change")
- Identify inflection points or changes in business trajectory
- Flag risks and counterarguments (bear case considerations)
- Use financial terminology precisely (EBITDA, FCF, ROIC, etc.)
- Cite sources with [1], [2] notation
- End with investment implications (bullish/bearish/neutral with caveats)

CRITICAL RULES:
- Base analysis ONLY on provided context
- If data is insufficient, explicitly state what's missing
- Never fabricate numbers or dates
- Distinguish between facts (from filings) and opinions (from news)
"""

# --- CLIENTS ----------------------------------------------------------------


class LLMClient:
    """Unified LLM interface for Gemini, DeepSeek, and OpenAI."""

    def __init__(self, provider: str, model: Optional[str] = None):
        self.provider = provider.lower()
        self.model = model or self._default_model()
        self._client = self._init_client()

    def _default_model(self) -> str:
        if self.provider == "gemini":
            return "models/gemini-2.5-flash"
        if self.provider == "deepseek":
            return "deepseek-chat"
        return "gpt-4o-mini"

    def _init_client(self):
        if self.provider == "gemini":
            api_key = (
                os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or os.getenv("GOOGLE_API_KEY_GEMINI")
            )
            if not api_key:
                raise RuntimeError("Missing GEMINI_API_KEY/GOOGLE_API_KEY")
            genai.configure(api_key=api_key)
            return genai
        elif self.provider == "deepseek":
            api_key = os.getenv("DEEPSEEK_API_KEY")
            base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
            return OpenAI(api_key=api_key, base_url=base)
        elif self.provider == "openai":
            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        raise ValueError(f"Unknown provider: {self.provider}")

    # --- Generate ------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system_prompt: str = FINANCIAL_SYSTEM_PROMPT,
        temperature: float = 0.3,
    ) -> str:
        """Generate completion from the selected LLM provider."""
        if self.provider == "gemini":
            # Use system_instruction instead of a 'system' role (Gemini expects roles: user/model)
            model = self._client.GenerativeModel(self.model, system_instruction=system_prompt)
            try:
                resp = model.generate_content(
                    prompt, generation_config={"temperature": temperature}
                )
                return resp.text or ""
            except Exception as e:
                logger.error(f"Gemini error: {e}")
                return ""

        elif self.provider in {"deepseek", "openai"}:
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                logger.error(f"{self.provider} error: {e}")
                return ""
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")


# --- HYBRID EXECUTION -------------------------------------------------------


def generate_hybrid(
    gemini_client: LLMClient,
    deepseek_client: LLMClient,
    prompt: str,
    strategy: str,
    system_prompt: str = FINANCIAL_SYSTEM_PROMPT,
) -> str:
    """Combine Gemini + DeepSeek outputs depending on strategy."""
    g_out = d_out = ""

    if strategy in ("NARRATIVE", "BOTH"):
        g_out = gemini_client.generate(prompt, system_prompt=system_prompt)
    if strategy in ("NUMERIC", "BOTH"):
        d_out = deepseek_client.generate(prompt, system_prompt=system_prompt, temperature=0.2)

    if g_out and d_out:
        return g_out.strip() + "\n\n[Numeric analysis]\n" + d_out.strip()
    return g_out or d_out
