"""CLI for the grounded tutor and briefing. Phase 1's CLI is unchanged."""
import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter
from .index import load
from .grounding import answer, ollama_generate, DEFAULT_MODEL, GenerationError, SYSTEM
from .resume_eval import fingerprint, run_resumable
from .briefing import generate_brief, to_markdown

def main():
    parser = argparse.ArgumentParser(prog="startsense.kt")
    parser.add_argument("--index", default=".index")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=["bm25","dense","hybrid"], default="hybrid")
    parser.add_argument("--k", type=int, choices=range(1, 9), default=5)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ask"); p.add_argument("question")
    p = sub.add_parser("brief"); p.add_argument("--quick", action="store_true")
    p.add_argument("--output", default="reports/briefing.md")
    p = sub.add_parser("evaluate")
    p.add_argument("--cases", default="evaluation/grounding_questions.json")
    p.add_argument("--output", default="reports/grounding_review.json")
    args = parser.parse_args()
    searcher = load(args.index, args.mode != "bm25")
    generator = partial(ollama_generate, model=args.model)
    try:
        if args.command == "ask":
            result = answer(searcher, args.question, generator, args.mode, args.k)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        elif args.command == "brief":
            result = generate_brief(searcher, generator, args.mode, args.k, args.quick,
                                    on_section=lambda name: print("Preparing:", name, flush=True))
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(to_markdown(result), encoding="utf-8")
            out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print("Saved:", out, "and", out.with_suffix(".json"))
        else:
            cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
            settings = {"model":args.model,"mode":args.mode,"k":args.k}
            signature = fingerprint(cases, settings, args.index, SYSTEM)
            out = Path(args.output)
            result = run_resumable(cases, settings, signature, out,
                lambda question: answer(searcher, question, generator, args.mode, args.k),
                GenerationError, on_progress=lambda message: print(message, flush=True))
            print(f"Saved {len(result['results'])}/{len(cases)} completed cases to {out}")
            if len(result["results"]) != len(cases):
                parser.exit(1, "Evaluation paused. Fix the reported request error and rerun the same command.\n")
    except (GenerationError, ValueError) as exc:
        parser.exit(1, f"StartSense: {exc}\n")

if __name__ == "__main__":
    main()
