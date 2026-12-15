FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=2
ENV HF_HOME=/app/model_cache

RUN pip install --no-cache-dir --timeout 300 --retries 10 \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir --timeout 300 --retries 10 \
    fastapi \
    uvicorn \
    pydantic \
    ollama \
    pypdf \
    python-docx \
    sentence-transformers \
    scikit-learn \
    chromadb \
    rank-bm25 \
    langchain-text-splitters

COPY app/ ./app/
COPY chatbot.py .
COPY RAG_training.pdf .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]