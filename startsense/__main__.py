"""Command-line interface for Phase 1."""
import argparse
import json
from pathlib import Path
from .index import build, load
from .evaluation import evaluate, read_cases

def main():
    parser = argparse.ArgumentParser(prog="startsense")
    parser.add_argument("--index", default=".index")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("corpus")
    p.add_argument("--semantic", action="store_true")
    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="bm25")
    p.add_argument("--k", type=int, default=5)
    p = sub.add_parser("evaluate")
    p.add_argument("--cases", default="evaluation/questions.json")
    p.add_argument("--modes", nargs="+", choices=["bm25", "dense", "hybrid"], default=["bm25"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--output", default="reports/retrieval.json")
    a = parser.parse_args()
    if a.command == "build":
        m = build(a.corpus, a.index, a.semantic)
        print(f"Indexed {len(m['chunks'])} chunks from {len(set(c['source'] for c in m['chunks']))} sources.")
        print("Semantic model:", m["model"] or "not enabled")
        for name, reason in m["skipped"]:
            print("SKIPPED:", name, reason)
    elif a.command == "search":
        s = load(a.index, a.mode != "bm25")
        for rank, (chunk, score) in enumerate(s.search(a.query, a.mode, a.k), 1):
            location = f"page {chunk.page}" if chunk.page else f"chars {chunk.start}-{chunk.end}"
            print(f"\n[{rank}] {chunk.source} ({location}) | {score:.5f} | {chunk.id}")
            print(chunk.text)
    else:
        s = load(a.index, any(m != "bm25" for m in a.modes))
        report = evaluate(s, read_cases(a.cases), a.modes, a.k)
        out = Path(a.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for mode, result in report["modes"].items():
            print(f"{mode}: Recall@{a.k}={result['recall_at_k']:.3f} | Hit@{a.k}={result['hit_rate_at_k']:.3f} | MRR@{a.k}={result['mrr_at_k']:.3f} | mean query={result['mean_query_latency_ms']:.1f} ms")
        print("Report:", out)

if __name__ == "__main__":
    main()
