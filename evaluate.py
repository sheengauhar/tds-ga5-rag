"""Evaluate grounding, abstention and latency through the ASGI API."""
import argparse
import asyncio
import json
import math
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import httpx

import app as service


async def check(client, case, top_k=3):
    started = perf_counter()
    response = await client.post("/query", json={"question": case["question"], "top_k": top_k})
    elapsed = perf_counter() - started
    response.raise_for_status()
    result = response.json()
    sources, scores = result["sources"], result["scores"]
    answer = result["answer"] or ""
    assert elapsed < 8 and response.headers["access-control-allow-origin"] == "*"
    assert len(sources) == len(scores) <= top_k and len(set(sources)) == len(sources)
    assert all(type(i) is int and 0 <= i < 50 for i in sources)
    assert all(0 <= s <= 1 for s in scores) and scores == sorted(scores, reverse=True)
    assert 0 <= result["confidence"] <= 1 and "coconut" not in answer.lower()
    if case["sources"]:
        expected = set(case["sources"])
        excerpt = answer.lower().replace("–", "-")
        if case.get("primary_only"):
            excerpt = excerpt.split("\n\nsupporting passages:", 1)[0]
        found = all(re.search(r"(?<![\d.])" + re.escape(part) + r"(?!\d)", excerpt)
                    if part[0].isdigit() else part in excerpt for part in case["contains"])
        correct_sources = expected == set(sources) if case.get("exact_sources") else expected <= set(sources)
        passed = (bool(sources) and sources[0] in expected and correct_sources
                  and found and result["confidence"] > 0.6)
    else:
        passed = not (answer or scores or sources) and result["confidence"] < 0.4
    return passed, elapsed, result


async def main(cases):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service.app), base_url="http://local") as client:
        preflight = await client.options("/query")
        assert preflight.headers["access-control-allow-origin"] == "*"
        groups, totals = Counter(), Counter()
        for case in cases:
            passed, _, result = await check(client, case)
            totals[case["group"]] += 1
            groups[case["group"]] += passed
            if not passed:
                print("FAIL", case["question"], result)
        for group, count in totals.items():
            print(f"{group:11} {groups[group]}/{count}")
        print(f"Total       {sum(groups.values())}/{len(cases)}")
        if hasattr(service, "similarities"):
            service.similarities.cache_clear()
        started = perf_counter()
        parallel = await asyncio.gather(*(check(client, case) for case in (cases * 2)[:20]))
        times = sorted(result[1] for result in parallel)
        print(f"20 concurrent: {perf_counter()-started:.3f}s wall, "
              f"{times[math.ceil(0.95*len(times))-1]:.3f}s p95, {times[-1]:.3f}s max")
        await check(client, cases[0], top_k=1)
        payload = await client.post("/query", json={"question": "Raft", "top_k": 0})
        assert payload.status_code == 422
        return int(sum(groups.values()) < len(cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, action="append", help="Repeat to combine several evaluation sets.")
    options = parser.parse_args()
    paths = options.cases or [Path(__file__).with_name("evaluation_cases.json")]
    cases = [case for path in paths for case in json.loads(path.read_text(encoding="utf-8"))]
    raise SystemExit(asyncio.run(main(cases)))
