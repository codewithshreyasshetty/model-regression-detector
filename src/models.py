"""
Shared data models for the eval pipeline.

Everything that flows between the classifier, the eval engine, the
comparator, and the reporting layer is typed with Pydantic so that a schema
change is caught immediately instead of surfacing as a silent KeyError three
modules away.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Category(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    ADVERSARIAL = "adversarial"  # deliberately ambiguous / edge-case


# --------------------------------------------------------------------------
# Prompt configuration (the "code" that gets versioned and CI-tested)
# --------------------------------------------------------------------------
class FewShotExample(BaseModel):
    email: str
    category: Category
    summary: str


class PromptConfig(BaseModel):
    version: str
    created_at: str
    model: str = "gpt-4o-mini"
    system_prompt: str
    few_shot_examples: list[FewShotExample] = Field(default_factory=list)
    notes: Optional[str] = None


# --------------------------------------------------------------------------
# Golden dataset
# --------------------------------------------------------------------------
class TestCase(BaseModel):
    id: str
    input_email: str
    expected_category: Category
    expected_summary: str
    difficulty: Difficulty
    notes: str = ""


class GoldenDataset(BaseModel):
    dataset_version: str
    created_at: str
    cases: list[TestCase]


# --------------------------------------------------------------------------
# Classifier output (what the LLM feature under test returns)
# --------------------------------------------------------------------------
class ClassificationResult(BaseModel):
    category: Category
    summary: str


# --------------------------------------------------------------------------
# Per-case eval result
# --------------------------------------------------------------------------
class CaseResult(BaseModel):
    case_id: str
    difficulty: Difficulty
    expected_category: Category
    predicted_category: Optional[Category]
    category_match: bool
    expected_summary: str
    predicted_summary: Optional[str]
    summary_score: Optional[float]  # 1-5, from LLM-as-judge
    latency_ms: Optional[float]
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        """A case passes if the category matches and the judge score clears 3/5."""
        if self.error:
            return False
        if not self.category_match:
            return False
        if self.summary_score is None:
            return False
        return self.summary_score >= 3.0


# --------------------------------------------------------------------------
# Full run summary (one row per CI run, persisted to SQLite)
# --------------------------------------------------------------------------
class RunSummary(BaseModel):
    run_id: str
    prompt_version: str
    dataset_version: str
    model: str
    timestamp: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_summary_score: float
    avg_latency_ms: float
    total_tokens: int
    per_category_accuracy: dict[str, float]
    per_difficulty_accuracy: dict[str, float]


class RegressionFlip(BaseModel):
    case_id: str
    input_email: str
    baseline_passed: bool
    current_passed: bool
    baseline_predicted_category: Optional[Category]
    current_predicted_category: Optional[Category]
    baseline_summary: Optional[str]
    current_summary: Optional[str]


class ComparisonResult(BaseModel):
    baseline_run_id: Optional[str]
    current_run_id: str
    pass_rate_delta: float
    per_category_delta: dict[str, float]
    regressions: list[RegressionFlip]  # pass -> fail
    improvements: list[RegressionFlip]  # fail -> pass
    status: str  # "pass" | "warning" | "critical"
    drift_warning: bool = False
    drift_message: Optional[str] = None
