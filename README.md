# RAG Colosseum

Run from this directory with `python -m pip install -r requirements.txt` and `uvicorn app:app --host 127.0.0.1 --port 7860`. Set `RAG_DENSE=1` to enable MiniLM reranking. The first start with dense retrieval downloads the model. The Docker image enables dense retrieval and serves port 7860 by default.

The endpoint accepts `POST /query` with `{"question":"How many nodes make a Raft commit quorum?","top_k":3}`. The personalized knowledge base must remain beside `app.py`.

After deploying, enter the public HTTPS base URL in question 1 and run the gauntlet and Check. Keep the endpoint reachable for the eventual Save.
