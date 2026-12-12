FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag/ rag/
COPY ranking/ ranking/
COPY property_agent/ property_agent/
COPY api.py evaluate.py test_portfolio.py test_ai001.py ./
USER 10001
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
