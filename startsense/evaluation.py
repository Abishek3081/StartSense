"""Source-level retrieval evaluation on authored demonstration questions."""
import json
from pathlib import Path
from time import perf_counter

def evaluate(searcher, cases, modes, k=5):
    if not cases or k < 1:
        raise ValueError("Evaluation requires queries and k >= 1")
    reports = {}
    for mode in modes:
        rows = []
        for case in cases:
            expected = set(case["relevant_sources"])
            if not expected:
                raise ValueError("Each case must label at least one relevant source")
            start = perf_counter()
            hits = searcher.search(case["question"], mode, k)
            elapsed = (perf_counter() - start) * 1000
            sources = [chunk.source for chunk, _ in hits]
            matched = expected.intersection(sources)
            ranks = [i for i, source in enumerate(sources, 1) if source in expected]
            rows.append({"id": case["id"], "question": case["question"],
                         "expected_sources": sorted(expected), "retrieved_sources": sources,
                         "recall": len(matched)/len(expected), "hit": bool(ranks),
                         "reciprocal_rank": 1/min(ranks) if ranks else 0, "latency_ms": elapsed})
        n = len(rows)
        reports[mode] = {"recall_at_k": sum(r["recall"] for r in rows)/n,
                         "hit_rate_at_k": sum(r["hit"] for r in rows)/n,
                         "mrr_at_k": sum(r["reciprocal_rank"] for r in rows)/n,
                         "mean_query_latency_ms": sum(r["latency_ms"] for r in rows)/n,
                         "results": rows}
    return {"k": k, "query_count": len(cases),
            "scope": "Author-created sample questions; source-level relevance, not answer correctness or production onboarding performance",
            "modes": reports}

def read_cases(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
