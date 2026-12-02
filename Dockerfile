FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data

ENV DOCQA_DOCS_DIR=/app/data/sample_docs
EXPOSE 8000
CMD ["uvicorn", "docqa.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
