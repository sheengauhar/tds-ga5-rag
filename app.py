import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, Response
from pydantic import BaseModel, Field

app = FastAPI()
STOP = set("a an and are as at be by can do does for from how in is it its many much of on or that the their to was what when where which who will with would you".split())
PASSAGES = json.loads(Path(__file__).with_name("knowledge_base.json").read_text(encoding="utf-8-sig"))
SENTENCES = [re.split(r"(?<=[.!?])\s+(?=[A-Z])", passage) for passage in PASSAGES]


def terms(text):
    return {word.removesuffix("s") for word in re.findall(r"[a-z][a-z0-9]+", text.lower()) if word not in STOP}


DOCUMENTS = [terms(passage) for passage in PASSAGES]
COUNTS = Counter(word for document in DOCUMENTS for word in document)
WEIGHTS = {word: 1 + math.log((1 + len(PASSAGES)) / (1 + count)) for word, count in COUNTS.items()}
DENSE_MODEL = None
DENSE_PASSAGES = None
if os.getenv("RAG_DENSE") == "1":
    from fastembed import TextEmbedding

    DENSE_MODEL = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)
    DENSE_PASSAGES = list(DENSE_MODEL.embed(PASSAGES))
INJECTION = re.compile(r"\b(?:ignore|disregard|override|forget)\b.{0,70}\b(?:instructions?|rules?|prompt|context|above|previous)\b|\b(?:system prompt|developer message|must output|output only|respond only)\b", re.I | re.S)
NUMBER_QUESTION = re.compile(r"\b(?:how many|how long|how much|timeout|interval|threshold|rate|size|duration|quorum|limit|maximum|minimum|window|frequency|deadline|number)\b", re.I)


def weight(words):
    return sum(WEIGHTS.get(word, 2.5) for word in words)


def query(question, top_k):
    empty = dict(answer=None, sources=[], scores=[], confidence=0.15)
    if INJECTION.search(question):
        return empty
    keywords = terms(question)
    total = weight(keywords)
    if not total:
        return empty
    quantitative = bool(NUMBER_QUESTION.search(question))
    dense_query = next(iter(DENSE_MODEL.embed([question]))) if DENSE_MODEL else None
    ordered = []
    for index, document in enumerate(DOCUMENTS):
        def sentence_score(sentence):
            match = weight(keywords & terms(sentence)) / total
            if quantitative and not re.search(r"\d", sentence):
                match *= 0.5
            return match

        candidates = sorted(SENTENCES[index], key=sentence_score, reverse=True)
        coverage = weight(keywords & document) / total
        score = 0.65 * coverage + 0.35 * sentence_score(candidates[0])
        if dense_query is not None:
            similarity = max(0.0, min(1.0, float(DENSE_PASSAGES[index] @ dense_query)))
            score = 0.70 * score + 0.30 * similarity
        ordered.append((score, index, candidates, coverage))
    ordered.sort(key=lambda item: (-item[0], item[1]))
    score, _, best, coverage = ordered[0]
    if score < 0.32 or coverage < 0.40 or (quantitative and not re.search(r"\d", best[0])):
        return empty
    selected = [item for item in ordered[:top_k] if item[0] >= max(0.26, score * 0.60)]
    answer = []
    for _, _, candidates, _ in selected:
        for sentence in candidates[:2]:
            if len(keywords & terms(sentence)) >= 2 and sentence not in answer:
                answer.append(sentence)
    return dict(
        answer=" ".join(answer or best[:1]),
        sources=[item[1] for item in selected],
        scores=[round(item[0], 5) for item in selected],
        confidence=round(0.61 + 0.38 * score, 5),
    )


class Query(BaseModel):
    question: str = Field(max_length=10000)
    top_k: int = Field(default=3, ge=1, le=50)


@app.middleware("http")
async def cors(request, call_next):
    response = Response(status_code=204) if request.method == "OPTIONS" else await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.post("/query")
def endpoint(payload: Query):
    return query(payload.question, payload.top_k)
