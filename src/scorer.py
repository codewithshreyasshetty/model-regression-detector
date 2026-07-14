"""
Multi-dimensional scoring.

Category match alone is a weak signal — a classifier can get the bucket
right while producing a useless or hallucinated summary. So every case is
scored on:
  1. category_match      - binary, exact match against the golden label
  2. summary_score        - 1-5, LLM-as-judge rating of summary quality
  3. latency_ms            - wall-clock time for the classification call
  4. token usage           - input/output tokens, for cost tracking

Keeping these separate (rather than one blended "score") is what lets the
comparator later say *why* a run regressed instead of just *that* it did.
"""
from __future__ import annotations

import json

from src.config import JUDGE_MODEL
from src.email_classifier import ClassifierRunResult, get_client
from src.models import CaseResult, TestCase

JUDGE_SYSTEM_PROMPT = """\
You are grading a customer-support email summary against a reference (ideal) \
summary. Score the CANDIDATE summary from 1 to 5 on how well it captures the \
same core issue/request as the REFERENCE summary, regardless of exact wording:

5 = captures the same core issue and intent, no meaningful omissions
4 = captures the core issue, minor omission or slight vagueness
3 = partially captures the issue, missing a meaningfully important detail
2 = mostly misses the core issue or is generic/vague
1 = unrelated to the reference or nonsensical

Respond with ONLY a JSON object: {"score": <int 1-5>, "reason": "<one short phrase>"}.
"""


async def judge_summary(reference_summary: str, candidate_summary: str) -> float:
    """LLM-as-judge: returns a 1-5 float score. Falls back to a neutral score
    of 1.0 (not 3.0) on judge failure, so judge outages surface as visible
    quality drops rather than silently passing everything."""
    client = get_client()
    try:
        response = await client.chat.completions.create(
            model=JUDGE_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"REFERENCE: {reference_summary}\nCANDIDATE: {candidate_summary}",
                },
            ],
        )
        parsed = json.loads(response.choices[0].message.content)
        return float(parsed["score"])
    except Exception:
        return 1.0


async def score_case(case: TestCase, run_result: ClassifierRunResult) -> CaseResult:
    if run_result.error or run_result.result is None:
        return CaseResult(
            case_id=case.id,
            difficulty=case.difficulty,
            expected_category=case.expected_category,
            predicted_category=None,
            category_match=False,
            expected_summary=case.expected_summary,
            predicted_summary=None,
            summary_score=None,
            latency_ms=run_result.latency_ms,
            input_tokens=run_result.input_tokens,
            output_tokens=run_result.output_tokens,
            error=run_result.error or "No result returned",
        )

    category_match = run_result.result.category == case.expected_category
    summary_score = await judge_summary(case.expected_summary, run_result.result.summary)

    return CaseResult(
        case_id=case.id,
        difficulty=case.difficulty,
        expected_category=case.expected_category,
        predicted_category=run_result.result.category,
        category_match=category_match,
        expected_summary=case.expected_summary,
        predicted_summary=run_result.result.summary,
        summary_score=summary_score,
        latency_ms=run_result.latency_ms,
        input_tokens=run_result.input_tokens,
        output_tokens=run_result.output_tokens,
    )


async def score_all(
    pairs: list[tuple[TestCase, ClassifierRunResult]],
) -> list[CaseResult]:
    import asyncio

    return await asyncio.gather(*(score_case(case, result) for case, result in pairs))
