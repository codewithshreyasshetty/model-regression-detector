"""
Test runner: executes the golden dataset against a given PromptConfig with
bounded concurrency, and produces raw ClassifierRunResults per case. Scoring
is deliberately kept in scorer.py — this module's only job is "run stuff and
collect outputs", so it's easy to test in isolation.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from src.config import DATASET_DIR, MAX_CONCURRENT_REQUESTS
from src.email_classifier import ClassifierRunResult, classify_email
from src.models import GoldenDataset, PromptConfig, TestCase


def load_dataset(version: str, dataset_dir: Path = DATASET_DIR) -> GoldenDataset:
    path = dataset_dir / f"dataset_{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"No dataset file found for version '{version}' at {path}")
    with open(path, "r") as f:
        raw = json.load(f)
    return GoldenDataset(**raw)


async def _run_one(
    sem: asyncio.Semaphore, config: PromptConfig, case: TestCase
) -> tuple[TestCase, ClassifierRunResult]:
    async with sem:
        result = await classify_email(config, case.input_email)
        return case, result


async def run_dataset(
    config: PromptConfig,
    dataset: GoldenDataset,
    max_concurrent: int = MAX_CONCURRENT_REQUESTS,
) -> list[tuple[TestCase, ClassifierRunResult]]:
    """Run every case in the dataset through the classifier, bounded by a
    semaphore so a 100-case dataset doesn't fire 100 concurrent requests."""
    sem = asyncio.Semaphore(max_concurrent)
    tasks = [_run_one(sem, config, case) for case in dataset.cases]
    return await asyncio.gather(*tasks)
