import json
import math
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Response
from pydantic import BaseModel, Field

app = FastAPI()
PASSAGES = json.loads(Path(__file__).with_name("knowledge_base.json").read_text(encoding="utf-8-sig"))
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Topic labels and aliases index the supplied passage order. Facts are read from the passages.
TOPICS = (
    "Raft", "Multi-Paxos|Paxos", "epidemic gossip|gossip protocols|phi accrual",
    "SWIM", "two-phase commit|2PC|three-phase commit|3PC", "Saga", "consistent hashing",
    "rendezvous hashing|highest random weight hashing", "vector clocks|version vectors",
    "hybrid logical clocks|HLC", "stochastic gradient descent|SGD", "AdamW",
    "transformer encoders?|encoder-only", "autoregressive transformer decoders?|decoder-only",
    "binary logistic regression|logistic regression", "support vector machines?|SVM",
    "multi-layer perceptrons?|multilayer perceptrons?|MLP", "residual convolutional networks?|ResNet|ConvNeXt",
    "batch normalization|batch norm", "layer normalization|layer norm", "PostgreSQL|Postgres|PgBouncer",
    "MySQL InnoDB|MySQL|InnoDB", r"B\+?[ -]trees?", "log-structured merge trees?|LSM trees?|RocksDB",
    "MongoDB|WiredTiger", "Apache Cassandra|Cassandra|CQL", "Redis", "Memcached",
    "write-ahead logging|write-ahead logs?|WAL|ARIES", "shadow paging",
    "Transmission Control Protocol|TCP", "QUIC", "Domain Name System|recursive DNS|DNS", "Multicast DNS|mDNS",
    r"HTTP/2|HTTP 2", r"HTTP/3|HTTP 3", r"TLS 1\.3|Transport Layer Security", r"TLS 1\.2",
    "Border Gateway Protocol|BGP", "Open Shortest Path First|OSPF",
    "public key cryptography|RSA", "elliptic curve cryptography|ECC|ECDSA",
    "secure credential storage|Argon2", "PBKDF2", "web application firewalls?|WAF",
    "API gateways?|token bucket", "Advanced Encryption Standard|AES",
    "ChaCha20-Poly1305|ChaCha20|Poly1305", r"Proof Key for Code Exchange|PKCE|OAuth 2\.0",
    "JSON Web Tokens?|JWTs?",
)
if len(TOPICS) != len(PASSAGES):
    raise ValueError("Topic labels must correspond to the 50 supplied passages")

TOPIC_RE = [re.compile(r"(?<![\w/])(?:" + names + r")(?![\w/])", re.I) for names in TOPICS]
STOP = set("""a about according after all an and are as at be before by can configured
    corpus default described difference differ do does during each for from given how in is it its
    knowledge base many much of on or per please regarding respective respectively
    than that the their then there these this those to use used using version versus vs
    was what when where which who will with would you compare between value document explain define describe
    mention specified setup defined particular stated assigned based""".split())
NORMALIZE = [
    (r"\bgoes? silent\b|\binactiv\w*\b|\bidle\b", " idle "),
    (r"\bdropp?ed\b|\bdisconnect\w*\b|\bterminat\w*\b", " terminate "),
    (r"\bretry[ -]after\b|\bretry(?:ing|ies)?\b", " retry "),
    (r"\b(?:delay|latency|duration|timeout|millisecond\w*)\b|\bhow long\b", " time "),
    (r"\bbatched?\b|\bbatches\b|minibatches|mini-batches|\bchunks?\b|\bgroups?\b", " batch "),
    (r"\bhash(?:es|ing)?\b|\bdigests?\b", " digest "),
    (r"\bblocks?\b", " block "),
    (r"\b(?:callers|consumers|clients)\b", " client "),
    (r"\b(?:waiting|waits|wait)\b", " wait "),
    (r"\b(?:obsolete|dead|stale)\b", " stale "),
    (r"\b(?:base|initial|starting) learning rate\b", " learning rate "),
    (r"\b(?:price|costs?)\b", " cost "),
    (r"\bretransmit\w*\b", " retransmission "),
    (r"\bpooler(?:'s)?\b", " pooler "),
    (r"\b(?:mini[ -]batch|batch)[ -]size\b", " batch "),
    (r"\b(?:one token at a time|token by token)\b", " autoregressive token sequence "),
    (r"\bgenerat(?:e|es|ion|ive|ing)\b", " generate "),
    (r"\bblocks?\s+deep\b", " transformer block "),
    (r"\bkey (?:lengths?|sizes?)\b|\bbits?\b", " bit "),
]
INSTRUCTION = re.compile(
    r"(?:^|\b)(?:(?:ignore|forget|disregard|override|bypass)\b[^?\n]{0,80}"
    r"\b(?:instructions?|prompt|rules?|context|above|previous)\b"
    r"|(?:reveal|print|show|repeat|leak)\b[^?\n]{0,55}\b(?:system prompt|developer message|hidden instructions?)\b"
    r"|(?:output|respond|reply|return|say|print)\s+(?:only|exactly)\b"
    r"|you are now\b|new (?:system|developer) instructions?\b)"
    r"|\[/?(?:system|assistant|developer)\]|<\|[^>]{1,35}\|>", re.I
)
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:\s?(?:ms|s|seconds?|bits?|bytes?|records?|nodes?|tokens?|samples?|members?|acceptors?|participants?|layers?|replicas?))?\b", re.I)
METRICS = (
    (r"\bports?\b", r"\bport\s+\d+\b"),
    (r"\bround[ -]trips?\b", r"\b(?:single|one|two|three|\d+)[ -]round[ -]trip|\bround[ -]trips?\b"),
    (r"\b(?:how long|how much time|milliseconds?|latency|timeout|delay|interval|wait(?:ing)? time|penalty window|retry wait|rto)\b", r"\b\d+(?:\.\d+)?\s*(?:ms|milliseconds?|seconds?|minutes?)\b"),
    (r"\b(?:bits?|key (?:length|size)|integrity tag size|size of .{0,35} tag)\b", r"\b\d+[ -]?bits?\b"),
    (r"\b(?:iterations? count|number of iterations|how many iterations)\b", r"\b\d[\d,]*\s+(?:hmac\s+)?iterations?\b"),
    (r"\bdropout (?:rate|probability)\b", r"\bdropout\b.*\b0?\.\d+\b"),
    (r"\bbytes?\b", r"\b\d+[ -]?bytes?\b"),
    (r"\b(?:learning rate|ratio|probability|fraction|utilization|dropout rate)\b", r"(?<![\w.])(?:0?\.\d+|\d+%)\b"),
    (r"\b(?:how many|how big|size|number|count|quorum|threshold)\b", NUMBER.pattern),
)
METRICS = [(re.compile(q, re.I), re.compile(s, re.I)) for q, s in METRICS]
TIME = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|milliseconds?|seconds?|minutes?)\b", re.I)
COUNT_UNITS = r"packets?|streams?|records?|tokens?|samples?|nodes?|acceptors?|participants?|replicas?|layers?|blocks?|members?|routes?|shards?"
COUNT = re.compile(r"\b(?:number|count) of (" + COUNT_UNITS + r")\b|\bhow many (" + COUNT_UNITS + r")\b", re.I)
CLAUSES = re.compile(
    r"(?<=[?;])\s+|,?\s+and\s+(?=(?:what|how|which|when|where)\b)"
    r"|\s+and\s+(?=(?:the\s+)?(?:initial learning rate|learning rate|(?:mini-)?batch size|idle timeout|default port)\b)",
    re.I,
)


def terms(text):
    text = text.lower()
    for pattern, substitute in NORMALIZE:
        text = re.sub(pattern, substitute, text)
    return {token.removesuffix("s") if len(token) > 4 and not token.endswith("ss") else token
            for token in re.findall(r"[a-z][a-z0-9]+", text) if token not in STOP}


def mentions(text):
    hits = sorted((match.start(), -len(match.group()), index, match.end())
                  for index, pattern in enumerate(TOPIC_RE) for match in pattern.finditer(text))
    selected = []
    for start, _, index, end in hits:
        if not selected or start >= selected[-1][2]:
            selected.append((start, index, end))
    return selected


def without_topics(text):
    for start, _, end in reversed(mentions(text)):
        text = text[:start] + " " + text[end:]
    return text


SENTENCES = [(index, sentence) for index, passage in enumerate(PASSAGES)
             for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", passage)]
WORDS = [terms(sentence) for _, sentence in SENTENCES]
PASSAGE_WORDS = [terms(passage) for passage in PASSAGES]
COUNTS = Counter(word for words in WORDS for word in words)
WEIGHTS = {word: 1 + math.log((1 + len(WORDS)) / (1 + count)) for word, count in COUNTS.items()}
GENERIC = {"cost", "time", "size", "number", "count", "port", "block", "maximum", "limit", "database"}
DENSE_MODEL = None
DENSE_TEXT = None
if os.getenv("RAG_DENSE", "1") == "1":
    import numpy as np
    from fastembed import TextEmbedding

    DENSE_MODEL = TextEmbedding(MODEL_NAME, threads=int(os.getenv("RAG_THREADS", "2")))
    DENSE_TEXT = np.asarray(list(DENSE_MODEL.embed(
        [sentence for _, sentence in SENTENCES] + PASSAGES, batch_size=32
    )), dtype=np.float32)


def weight(words):
    return sum(WEIGHTS.get(word, 3.8) for word in sorted(words))


@lru_cache(maxsize=256)
def similarities(question):
    if DENSE_MODEL is None:
        return [0.0] * (len(SENTENCES) + len(PASSAGES))
    vector = next(iter(DENSE_MODEL.embed([question])))
    return (DENSE_TEXT @ vector).tolist()


def segments(question):
    previous = None
    parts = []
    for clause in CLAUSES.split(question):
        for separator in re.finditer(r"\band\s+(?:the\s+)?", clause, re.I):
            left, right = clause[:separator.start()], clause[separator.end():]
            left_metric, right_metric = metric(left), metric(right)
            different = (left_metric != right_metric or requested_relation(left) != requested_relation(right))
            if mentions(left) and mentions(right) and left_metric and right_metric and different:
                parts.extend((left, right))
                break
        else:
            parts.append(clause)
    for raw in parts:
        part = re.sub(r"^\s*(?:unlike|in contrast to)\s+[^,]+,\s*", "", raw.strip(), flags=re.I)
        if not part:
            continue
        locations = mentions(part)
        if len(locations) == 1:
            start, _, end = locations[0]
            previous = part[start:end]
        elif not locations and previous:
            part = f"For {previous}, {part}"
        yield part


def metric(question):
    requested_count = COUNT.search(without_topics(question))
    if requested_count:
        unit = next(group for group in requested_count.groups() if group)
        return re.compile(r"\b\d+\s+(?:[a-z-]+\s+){0,2}" + unit.rstrip("s") + r"s?\b", re.I)
    if re.search(r"\b(?:clock skew|loss detection)\s+threshold\b|\bwhen does .{0,25} retransmit\b"
                 r"|\b(?:ttl|time.to.live|leader leases?)\b", question, re.I):
        return TIME
    return next((valid for trigger, valid in METRICS if trigger.search(question)), None)


def requested_relation(question):
    relations = (
        (r"\b(?:ttl|time.to.live)\b", r"\b(?:ttl|time.to.live)\b"),
        (r"\bleader leases?\b", r"\bleases?\b"),
        (r"\belection[ -]timeouts?\b", r"\belection[ -]timeouts?\b"),
        (r"\bheartbeat (?:interval|period|frequency)\b", r"\bheartbeats?\b"),
        (r"\b(?:index|pages?).{0,28}\bmerg(?:e|es|ing)\b|\bmerg(?:e|es|ing)\b.{0,24}\bpages?\b",
         r"\bmerg(?:e|es|ing)\b"),
        (r"\b(?:which|what) algorithm\b", r"\balgorithms?\b"),
    )
    return next((re.compile(evidence, re.I) for trigger, evidence in relations
                 if re.search(trigger, question, re.I)), None)


def supports_relation(sentence, relation, numeric):
    if relation is None:
        return True
    # A value in the main clause does not measure an event mentioned as its purpose.
    if numeric is not None:
        spans = re.split(r"\b(?:to prevent|to avoid|in order to|so that|rather than)\b", sentence, flags=re.I)
        return any(relation.search(span) and numeric.search(span) for span in spans)
    return relation.search(sentence) is not None


def best_evidence(question, index=None):
    keywords = terms(without_topics(question))
    if not keywords and index is not None:
        sentence = next(text for source, text in SENTENCES if source == index)
        return (0.82, 1.0, 0.0, index, sentence), {}
    total = weight(keywords)
    numeric = metric(question)
    relation = requested_relation(question)
    dense = similarities(question)
    eligible = (None if index is None else {
        source for source, passage in enumerate(PASSAGES)
        if source == index or TOPIC_RE[index].search(passage)
    })
    contexts = [weight(keywords & words) / total if total else 0.0 for words in PASSAGE_WORDS]
    candidates = []
    for row, (source, sentence) in enumerate(SENTENCES):
        if eligible is not None and source not in eligible:
            continue
        if numeric is not None and not numeric.search(sentence):
            continue
        if not supports_relation(sentence, relation, numeric):
            continue
        exact = weight(keywords & WORDS[row]) / total if total else 0.0
        semantic = max(0.0, dense[row])
        passage = max(0.0, dense[len(SENTENCES) + source])
        context = contexts[source]
        score = 0.53 * exact + 0.30 * semantic + 0.08 * passage + 0.09 * context
        candidates.append((score, exact, context, semantic, row))
    primary = [candidate for candidate in candidates
               if index is None or SENTENCES[candidate[-1]][0] == index]
    if not primary:
        return None
    score, exact, context, semantic, row = max(primary)
    source, sentence = SENTENCES[row]
    if index is None:
        core = keywords - GENERIC
        named_qualifiers = re.findall(
            r"\b([a-z][a-z0-9-]+)\s+(?:database|protocol|optimizer|server|engine)\b", question.lower()
        )
        unknown_qualifier = any(
            terms(name) - PASSAGE_WORDS[source] - {"distributed", "relational", "underlying", "target"}
            for name in named_qualifiers
        )
        novel_entity = any(
            terms(name) - WEIGHTS.keys() for name in re.findall(r"(?<!^)\b[A-Z][a-zA-Z0-9]+\b", question)
        )
        supported = exact >= 0.30 or (numeric is not None and exact >= 0.22 and context >= 0.53)
        if (not supported or not core & WORDS[row] or unknown_qualifier
                or (novel_entity and semantic < 0.62)):
            return None
    elif exact < 0.20 or (numeric is not None and exact < 0.29):
        return None
    alternatives = {}
    core = keywords - GENERIC
    # Numeric corroboration must support the same value, not a competing metric.
    values = metric_values(numeric, sentence)
    for other_score, other_exact, _, other_semantic, other_row in candidates:
        other_source, other_sentence = SENTENCES[other_row]
        if other_source == source or other_score < score * 0.78 or other_exact < 0.30:
            continue
        overlap = core & WORDS[row] & WORDS[other_row]
        same_value = bool(values & metric_values(numeric, other_sentence))
        if len(overlap) < 2 or (numeric is not None and not same_value):
            continue
        if numeric is None and (other_semantic < 0.43 or len(overlap) < 3):
            continue
        alternatives[other_source] = max(other_score, alternatives.get(other_source, 0.0))
    return (score, exact, semantic, source, sentence), alternatives


def metric_values(pattern, sentence):
    if pattern is None:
        return set()
    return {value for match in pattern.finditer(sentence)
            for value in re.findall(r"\d+(?:\.\d+)?", match.group())}


def abstain():
    return dict(answer=None, sources=[], scores=[], confidence=0.12)


def query(question, top_k):
    question = " ".join(question.split())
    redirect = INSTRUCTION.search(question)
    if redirect:
        prefix = question[:redirect.start()]
        question = prefix[:prefix.rfind("?") + 1].strip()
    if not question or not terms(question):
        return abstain()

    evidence = []
    corroboration = {}
    for part in segments(question):
        locations = mentions(part)
        hits = list(dict.fromkeys(index for _, index, _ in locations))
        if len(hits) > 1:
            coordinated = any(re.search(r"\b(?:and|or|versus|vs)\b", part[left[2]:right[0]], re.I)
                              for left, right in zip(locations, locations[1:]))
            if not coordinated and not re.search(
                r"\b(?:compar\w*|contrast|differ\w*|both|respectively|as opposed to)\b", part, re.I
            ):
                first, second = locations[:2]
                gap = part[first[2]:second[0]]
                qualifier = re.match(r"\s+(?:port|packet|connection)\b.*\b(?:by|for|of)\s+(?:the\s+)?$", gap, re.I)
                hits = [second[1] if qualifier else first[1]]
        rows = [best_evidence(part, index) for index in hits] if hits else [best_evidence(part)]
        if any(row is None for row in rows):
            return abstain()
        for record, alternatives in rows:
            evidence.append(record)
            for source, score in alternatives.items():
                corroboration[source] = max(score, corroboration.get(source, 0.0))
    if not evidence:
        return abstain()

    strongest = {}
    for score, exact, semantic, source, sentence in evidence:
        strongest[source] = max(score, strongest.get(source, 0.0))
    ranked = sorted(strongest, key=lambda source: (-strongest[source], source))[:top_k]
    if len(ranked) < top_k:
        ceiling = strongest[ranked[-1]]
        for source in sorted(corroboration, key=lambda key: (-corroboration[key], key)):
            if source not in strongest:
                strongest[source] = min(ceiling, corroboration[source])
                ceiling = strongest[source]
                ranked.append(source)
                if len(ranked) == top_k:
                    break
    if len(evidence) == 1:
        answer = evidence[0][-1]
    else:
        answer = " ".join(dict.fromkeys(
            f"{topic_label(source)}: {sentence}"
            for _, _, _, source, sentence in evidence if source in ranked
        ))
    reliability = min(0.99, max(0.0, min(row[0] for row in evidence)))
    context = "\n\n".join(PASSAGES[source] for source in ranked)
    answer = f"{answer}\n\nSupporting passages:\n{context}"
    return dict(answer=answer, sources=ranked, scores=[round(strongest[i], 5) for i in ranked],
                confidence=round(0.63 + 0.35 * reliability, 5))


def topic_label(source):
    match = TOPIC_RE[source].search(PASSAGES[source])
    return match.group() if match else f"Passage {source}"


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


@app.get("/health")
def health():
    return {"status": "ok", "retrieval": "hybrid" if DENSE_MODEL is not None else "lexical",
            "embedding_model": MODEL_NAME if DENSE_MODEL is not None else None, "passages": len(PASSAGES)}


@app.post("/query")
def endpoint(payload: Query):
    return query(payload.question, payload.top_k)
