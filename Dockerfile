FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV RAG_DENSE=1 PORT=7860 FASTEMBED_CACHE_PATH=/opt/fastembed
COPY app.py knowledge_base.json ./
RUN python -c "from app import health; assert health()['retrieval'] == 'hybrid'"
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
