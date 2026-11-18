# GA5 Q1 RAG Colosseum

The FastAPI service answers from the personalized 50-passage knowledge base. It combines CPU MiniLM cosine similarity at the sentence and passage levels with weighted keyword overlap. Topic aliases help disambiguate confounders and identify the independent sources needed for comparisons. Typed numeric evidence, unsupported-topic checks, and extractive answers limit unsupported claims. Returned confidence is a heuristic based on the weakest evidence used in the answer.

## Run locally

Use Python 3.10 or 3.11. From this directory:

```powershell
python -m pip install -r requirements-eval.txt
python evaluate.py
python evaluate.py --cases evaluation_extra.json
python evaluate.py --cases evaluation_difficult.json
python evaluate.py --cases evaluation_recall.json
python evaluate.py --cases evaluation_pairs.json
python -m uvicorn app:app --host 127.0.0.1 --port 7860
```

Dense retrieval is enabled by default. The first non-container start downloads MiniLM. Set `FASTEMBED_CACHE_PATH` to reuse an existing cache. Use `RAG_DENSE=0` only if you intentionally want lexical mode. The Docker build downloads and verifies the model, then runs with Hugging Face offline mode enabled. Warm request timings exclude model startup and network overhead.

`GET /health` reports the active retrieval mode and embedding model. `POST /query` accepts `question` and optional `top_k` (default 3). The response carries the answer, zero-based passage IDs, descending relevance scores, and confidence. Abstention returns a null answer, empty source and score arrays, and low confidence. The service emits wildcard CORS headers on the query response and OPTIONS preflight.

Supported answers lead with the extracted evidence, followed by the full text of the cited passages in source order.

When there is room within `top_k`, the service adds lower-ranked passages that independently support the same fact. Numeric corroboration must match the selected value. Explicitly named topics constrain the additional sources, and the primary evidence still determines whether the service abstains.

Primary evidence checks whether a sentence names the requested relation and whether a numeric value belongs to that relation. For example, a heartbeat interval does not establish a follower election timeout. The 20-case paired suite checks the leading answer separately from its supporting excerpts. This revision passed 20/20 on the new suite, compared with 15/20 for the previous revision, and retained all 84 regression passes.

## Evaluation

The three JSON files contain local questions derived from the supplied passages. The suite checks answer evidence and source IDs, near-domain abstention, injection handling, the response schema, CORS, and 20 concurrent requests with a warm model and an empty query embedding cache. The difficult set requires exact source sets and covers unit disambiguation, incidental protocol mentions, distinct metrics in one query, and missing facts about known topics.

The deployed revision `0a45c7c` scored 57/57 on the two existing sets and 11/22 on the difficult set. This revision scored 79/79 across all three sets. These questions are independent of the grader's probes.

Retrieval uses topic aliases maintained for this corpus and conservative evidence thresholds. It can miss unusual paraphrases or complex multi-part questions. Confidence is a ranking heuristic rather than a calibrated probability. Local results do not establish the grade or performance on the Render instance.

## Update GitHub and deploy manually on Render

In Render Settings, set **Auto-Deploy** to **Off** before pushing if you want deploy timing to remain manual. Confirm the service points to `sheengauhar/tds-ga5-rag`, branch `main`, using Docker with the repository root as build context and the root `Dockerfile`. Keep the start command at its Docker default. Remove any Render setting that explicitly sets `RAG_DENSE=0`, and use `/health` as the health check path.

From the GA5 workspace root, run the following in PowerShell. Use a fresh checkout or substitute the path to your existing GitHub checkout.

```powershell
git clone https://github.com/sheengauhar/tds-ga5-rag.git rag-release
$files = @('app.py','Dockerfile','requirements.txt','requirements-eval.txt','README.md',
           'evaluate.py','evaluation_cases.json','evaluation_extra.json','evaluation_difficult.json','evaluation_recall.json','evaluation_pairs.json')
foreach ($file in $files) { Copy-Item -LiteralPath (Join-Path 'q1-rag' $file) -Destination 'rag-release' }
git -C rag-release diff
git -C rag-release add -- $files
git -C rag-release diff --cached --stat
git -C rag-release commit -m "Improve RAG grounding and probe coverage"
git -C rag-release push origin main
```

The existing repository already contains the same 50 passages in the same order. If you changed the repository's personalized dataset since the baseline, verify it against `q1-rag/knowledge_base.json` before deploying.

In the Render dashboard, open the service and choose **Manual Deploy → Deploy latest commit**. After the deploy succeeds, verify that the running revision reports hybrid retrieval:

```powershell
$base = 'https://tds-ga5-rag.onrender.com'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/query" -Method Post -ContentType 'application/json' -Body '{"question":"What is the ping interval for SWIM?","top_k":3}'
```

Expect `retrieval: hybrid` and `passages: 50`. The sample query should cite source 3 and report 200ms. Enter the base URL in GA5, run the 20-probe gauntlet and review the result before using Check. Keep the deployment reachable for Save.

See the official [Render deployment documentation](https://render.com/docs/deploys).
