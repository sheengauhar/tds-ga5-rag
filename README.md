# GA5 RAG Colosseum

A FastAPI question-answering service for the GA5 Retrieval-Augmented Generation (RAG) Colosseum. It answers questions about distributed systems using a bundled knowledge base of 50 passages.

## Run locally

From the repository root, with Python 3.10 or 3.11:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 7860
```

The first start downloads the CPU embedding model, `sentence-transformers/all-MiniLM-L6-v2`. Set `FASTEMBED_CACHE_PATH` to reuse a model cache or `RAG_DENSE=0` to run with lexical retrieval.

## API

`GET /health` reports the active retrieval mode, embedding model, and passage count. `POST /query` accepts a `question` of up to 10,000 characters and an optional `top_k` from 1 to 50 (default 3).

```powershell
$base = 'http://127.0.0.1:7860'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/query" -Method Post -ContentType 'application/json' -Body '{"question":"What is the ping interval for SWIM?","top_k":3}'
```

The sample query reports a 200 ms interval and cites passage 3. Responses include `answer`, zero-based passage IDs in `sources`, corresponding `scores`, and a heuristic `confidence`. When evidence is insufficient, the service returns a null answer, empty source and score arrays, and a confidence of 0.12.

## Retrieval and grounding

Hybrid retrieval combines MiniLM cosine similarity at the sentence and passage levels with weighted keyword overlap. Topic aliases and relation-specific checks help bind numeric values to the requested metric. Supported answers lead with extracted evidence and include the cited passages. When the evidence and `top_k` allow, the service adds independent corroborating passages. Coverage depends on the bundled corpus, and unusual paraphrases or complex questions can lead to abstention.

## Evaluate

Run the five local suites together from the repository root. They cover answer evidence, source IDs, abstention, prompt injection, the response schema, CORS, and concurrent requests.

```powershell
python -m pip install -r requirements-eval.txt
python evaluate.py --cases evaluation_cases.json --cases evaluation_extra.json --cases evaluation_difficult.json --cases evaluation_recall.json --cases evaluation_pairs.json
```

## Run with Docker

```powershell
docker build -t tds-ga5-rag .
docker run --rm -p 7860:7860 tds-ga5-rag
```

The image downloads and verifies the embedding model at build time and uses it offline at runtime. For Render, use the root Dockerfile and configure `/health` as the health check path. The container honors the `PORT` environment variable and defaults to 7860.
