# Model Regression Detection System

CI/CD for prompt behavior. Every time someone touches a prompt in `/prompts`,
this pipeline runs it against a hand-labeled golden dataset, scores it on
category accuracy and summary quality, diffs it against the last run, and
posts the result to Slack and the PR — before the change ships to users.

The feature under test is a customer-support email classifier (category +
one-line summary), but the pipeline itself is feature-agnostic: swap
`email_classifier.py` and the dataset schema for whatever LLM feature you're
shipping and the eval/diff/alert machinery underneath is unchanged.

## Why this exists

Most teams ship prompt changes on vibes: someone tweaks a system prompt,
skims a few outputs, merges. Nobody notices the 8% accuracy drop on
ambiguous cases until a customer complains. This pipeline is the thing that
would have caught it — a regression suite for behavior that doesn't have
compile errors.

## Architecture at a glance

```
prompts/*.yaml            versioned prompt configs (the "code" under test)
golden_dataset/*.json     versioned, hand-labeled test cases
src/email_classifier.py   the LLM feature under test
src/eval_runner.py        async batch runner (bounded concurrency)
src/scorer.py             category match + LLM-as-judge summary scoring
src/storage.py            SQLite persistence for run history
src/comparator.py         diffs current run vs. previous run, applies thresholds
src/drift.py              rolling-average check for slow degradation
src/report_generator.py   self-contained HTML diff report
src/slack_notifier.py     Slack webhook alert
src/run_eval.py           CLI entry point, orchestrates all of the above
streamlit_app.py          run-history dashboard
.github/workflows/eval.yml  CI trigger, PR comment, merge block
```

Everything downstream of `email_classifier.py` is typed with Pydantic
(`src/models.py`), so a schema drift between modules fails loudly at
construction time instead of surfacing three layers away as a KeyError.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY at minimum
```

Run an eval locally:

```bash
python -m src.run_eval --prompt v1 --dataset v1
```

This will:
1. Run all cases in `golden_dataset/dataset_v1.json` through `prompts/v1.yaml`
2. Score each case (category match + LLM-judged summary quality, 1-5)
3. Save the run to `eval_history.db` (SQLite)
4. Diff against the previous run for `v1` (if one exists)
5. Write an HTML report to `reports/`
6. Post to Slack if `SLACK_WEBHOOK_URL` is set
7. Exit non-zero if the diff is `critical`

To see a regression get caught, run the intentionally-weakened `v2` prompt
against the same dataset and compare:

```bash
python -m src.run_eval --prompt v1 --dataset v1   # establish baseline
python -m src.run_eval --prompt v2 --dataset v1   # weaker prompt, should flag
```

Browse run history:

```bash
streamlit run streamlit_app.py
```

## Adding new test cases to the golden dataset

1. Open `golden_dataset/dataset_v1.json` (or bump to a new dataset version
   file, e.g. `dataset_v2.json`, if you're changing the bar significantly —
   old runs stay comparable against the old dataset version).
2. Add a case with a stable `id`, the raw `input_email`, the
   human-verified `expected_category` and `expected_summary`, a
   `difficulty` tag (`easy` / `medium` / `hard` / `adversarial`), and a
   `notes` field explaining *why* the case exists.
3. **Do not generate new cases with an LLM.** The entire value of this
   dataset is that it's ground truth a human stands behind. The intended
   workflow is: when a real regression or a real production failure shows
   up, turn it into a new golden case so it can never silently regress
   again — the dataset should grow out of real failures, not synthetic
   variety for its own sake.

## Adjusting thresholds

All in `.env` / environment variables (see `.env.example`):

| Variable | Meaning | Default |
|---|---|---|
| `WARNING_THRESHOLD_PCT` | Pass-rate drop (pts) that triggers a warning | 3.0 |
| `CRITICAL_THRESHOLD_PCT` | Pass-rate drop (pts) that triggers a merge-blocking failure | 8.0 |
| `DRIFT_WINDOW_RUNS` | Number of recent runs used for the rolling-average drift check | 7 |
| `DRIFT_THRESHOLD_PCT` | Drop (pts) from the window's best run that triggers a drift warning | 5.0 |

## Design decisions worth knowing about

**Why track drift separately from per-run regressions.** A per-run diff
catches a prompt change that visibly breaks things today. It cannot catch a
prompt (or an underlying model) that gets 0.5 points worse every week —
each individual run looks fine relative to its immediate predecessor, but
six weeks in you've lost a third of your accuracy. `src/drift.py` tracks a
rolling average over the last `DRIFT_WINDOW_RUNS` runs and fires
independently of the per-run check, specifically so slow bleed doesn't hide
behind "no single commit is to blame."

**Why category match and summary quality are scored separately.** A
classifier that gets the bucket right but writes a hallucinated or useless
summary is still broken. Blending both into one number hides which one
regressed. Keeping them separate is what lets the diff report say *category
accuracy on `technical` dropped 12 points* instead of just *the score went
down*.

**Why there's a small-sample guard in the comparator.** With a ~30-case
dataset, one or two case flips can look like an 8%+ swing that isn't really
signal. `compare_runs` softens a `critical` verdict to `warning` when fewer
than 15 shared cases exist between runs and only one case flipped — this
threshold should be revisited once the dataset grows past ~100 cases, where
that guard stops being necessary.

**Why the golden dataset is hand-labeled, not LLM-generated.** The whole
premise of the system is "did this get worse relative to ground truth."
If an LLM generates both the questions and the expected answers, you're
checking the model's consistency with itself, not correctness. It's slower
to write 30 cases by hand than to generate 300, but the 30 are actually
worth something.

## Running in CI

`.github/workflows/eval.yml` triggers on any PR touching `prompts/`,
`golden_dataset/`, or `src/`. It runs the eval, uploads the HTML report as a
workflow artifact, posts a summary comment on the PR, and fails the job
(blocking merge on a required check) if the run comes back `critical`.
Required secrets: `OPENAI_API_KEY`, and optionally `SLACK_WEBHOOK_URL`.

## Running with Docker

```bash
docker build -t eval-pipeline .
docker run --rm \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  -e SLACK_WEBHOOK_URL=$SLACK_WEBHOOK_URL \
  -v $(pwd)/reports:/app/reports \
  -v $(pwd)/eval_history.db:/app/eval_history.db \
  eval-pipeline --prompt v1 --dataset v1
```

## Tests

`tests/test_comparator.py` covers the comparator and drift logic with pure
fixtures — no API key or network access required:

```bash
pytest tests/ -v
```
