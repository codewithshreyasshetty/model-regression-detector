FROM python:3.11-slim

WORKDIR /app

# Keep pip cache out of the image and fail fast on install errors
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY prompts/ prompts/
COPY golden_dataset/ golden_dataset/
COPY streamlit_app.py .

# Config is entirely env-driven — see .env.example for the full list.
# Required at minimum: OPENAI_API_KEY. Recommended: SLACK_WEBHOOK_URL.
ENV EVAL_MODEL=gpt-4o-mini \
    JUDGE_MODEL=gpt-4o-mini \
    ACTIVE_PROMPT_VERSION=v1 \
    ACTIVE_DATASET_VERSION=v1

ENTRYPOINT ["python", "-m", "src.run_eval"]
CMD ["--prompt", "v1", "--dataset", "v1"]
