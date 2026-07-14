"""
The LLM-powered feature under test.

A customer support email classifier: takes raw email text, returns a
structured (category, summary) pair. The prompt is fully external/configurable
(see /prompts) so the eval pipeline can swap prompt versions without touching
this code — this file is the "runtime", the YAML files are the "code under CI".
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import yaml
from openai import AsyncOpenAI
from pydantic import ValidationError

from src.config import OPENAI_API_KEY
from src.models import ClassificationResult, FewShotExample, PromptConfig

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    return _client


def load_prompt_config(version: str, prompts_dir: Path) -> PromptConfig:
    """Load a versioned prompt from /prompts/{version}.yaml."""
    path = prompts_dir / f"{version}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No prompt file found for version '{version}' at {path}")
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return PromptConfig(**raw)


def _build_messages(config: PromptConfig, email_text: str) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": config.system_prompt}]
    for ex in config.few_shot_examples:
        messages.append({"role": "user", "content": ex.email})
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps({"category": ex.category.value, "summary": ex.summary}),
            }
        )
    messages.append({"role": "user", "content": email_text})
    return messages


class ClassifierRunResult:
    """Wraps the classification plus the metadata the eval engine needs."""

    def __init__(
        self,
        result: ClassificationResult | None,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        error: str | None = None,
    ):
        self.result = result
        self.latency_ms = latency_ms
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.error = error


async def classify_email(config: PromptConfig, email_text: str) -> ClassifierRunResult:
    """Run one email through the classifier feature. Never raises — errors are
    captured on the result so a single bad case can't kill an entire eval run."""
    messages = _build_messages(config, email_text)
    start = time.perf_counter()
    try:
        client = get_client()
        response = await client.chat.completions.create(
            model=config.model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
        latency_ms = (time.perf_counter() - start) * 1000
        content = response.choices[0].message.content
        parsed = json.loads(content)
        classification = ClassificationResult(**parsed)
        usage = response.usage
        return ClassifierRunResult(
            result=classification,
            latency_ms=latency_ms,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )
    except (ValidationError, json.JSONDecodeError) as e:
        latency_ms = (time.perf_counter() - start) * 1000
        return ClassifierRunResult(
            result=None, latency_ms=latency_ms, input_tokens=0, output_tokens=0,
            error=f"Malformed model output: {e}",
        )
    except Exception as e:  # noqa: BLE001 - deliberately broad, this is a CI harness
        latency_ms = (time.perf_counter() - start) * 1000
        return ClassifierRunResult(
            result=None, latency_ms=latency_ms, input_tokens=0, output_tokens=0,
            error=f"{type(e).__name__}: {e}",
        )
