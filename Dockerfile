# Train first (`make train`); the image packages artifacts/model.joblib.
# Use the same library versions for training and the image (joblib is version sensitive).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml constraints.txt README.md ./
COPY src ./src
RUN pip install --no-cache-dir -c constraints.txt .
COPY artifacts/model.joblib ./artifacts/model.joblib
ENV MODEL_PATH=/app/artifacts/model.joblib
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "readmission.api:app", "--host", "0.0.0.0", "--port", "8000"]
