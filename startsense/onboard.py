"""Source-linked role plans, reviewed assessments and human handoff queues."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from .index import load

ROLES = {
    "ml-engineer": [
        ("Project orientation", "project overview purpose scope bottle anomaly detection"),
        ("Model architecture", "encoder ResNet patch memory features preprocessing cosine distance"),
        ("Calibration and evaluation", "threshold validation benchmark false positive recall AUROC"),
        ("Local inference", "setup model bundle CPU inference command"),
        ("Research limits", "generalization limitations monitoring production validation"),
    ],
    "backend-engineer": [
        ("Project orientation", "project overview purpose scope interfaces"),
        ("API contract", "FastAPI endpoints predict health history response errors"),
        ("Persistence", "SQLite inspection metadata storage transactions"),
        ("Deployment", "Docker local run requirements artifacts port"),
        ("Testing and safety", "unit tests authentication access control limitations"),
    ],
    "qa-engineer": [
        ("Project orientation", "project overview purpose scope"),
        ("Acceptance checks", "API contract invalid images missing model payload"),
        ("Software testing", "unit tests deterministic fixture smoke tests"),
        ("Benchmark interpretation", "evaluation precision recall confusion false positives"),
        ("Risk and release gates", "limitations production validation safety authentication"),
    ],
}

def plan(searcher, role, mode="bm25", k=2):
    modules = []
    for title, query in ROLES[role]:
        hits = searcher.search(query, mode=mode, limit=k)
        modules.append({"title": title, "query": query,
                        "activity": "Read the passages, explain the topic in your own words, and record unanswered questions.",
                        "evidence": [{"source": c.source, "page": c.page, "start": c.start,
                                      "end": c.end, "chunk_id": c.id, "text": c.text}
                                     for c, _ in hits],
                        "status": "review_candidates" if hits else "needs_senior_review"})
    return {"role": role, "mode": mode, "modules": modules,
            "note": "Role templates are authored; passages are retrieved candidates, not validated summaries. Confirm relevance before relying on them."}

def markdown(data):
    lines = [f"# StartSense onboarding — {data['role']}", "", data["note"]]
    for i, m in enumerate(data["modules"], 1):
        lines += ["", f"## {i}. {m['title']}", m["activity"]]
        if not m["evidence"]:
            lines += ["", "No retrieved passages. Ask the project owner for documentation."]
        for e in m["evidence"]:
            loc = f", page {e['page']}" if e["page"] else ""
            lines += ["", f"**Source: {e['source']}{loc} (characters {e['start']}–{e['end']})**",
                      "", e["text"]]
    return "\n".join(lines) + "\n"

def verified_questions(searcher, bank, role):
    items = []
    for item in bank:
        if role not in item["roles"]:
            continue
        match = next((c for c in searcher.chunks
                      if c.source == item["source"] and item["quote"] in c.text), None)
        if match is None:
            raise ValueError(f"Assessment source changed or unavailable: {item['id']}. Review the question bank.")
        if item["answer"] not in "ABC" or len(item["answer"]) != 1 or len(item["options"]) != 3:
            raise ValueError(f"Invalid reviewed assessment item: {item['id']}")
        items.append({**item, "chunk_id": match.id})
    if not items:
        raise ValueError("No reviewed assessment items for role")
    return items

def grade(items, responses):
    results = []
    for q in items:
        chosen = responses.get(q["id"], "").strip().upper()
        results.append({"id": q["id"], "topic": q["topic"], "question": q["question"],
                        "selected": chosen or None, "correct": chosen == q["answer"],
                        "expected": q["options"][ord(q["answer"])-65],
                        "source": q["source"], "quote": q["quote"], "chunk_id": q["chunk_id"]})
    return {"correct": sum(r["correct"] for r in results), "total": len(results),
            "results": results, "note": "Reviewed multiple-choice knowledge check; not a measure of job readiness."}

def handoff(assessment, questions):
    items = [{"type": "learning_gap", "topic": r["topic"], "question": r["question"],
              "suggested_action": "Review cited documentation, retry assessment; ask a senior if still unclear.",
              "source": r["source"], "status": "open"}
             for r in assessment["results"] if not r["correct"]]
    items += [{"type": "learner_question", "question": q.strip(),
               "suggested_action": "Search documentation / ask tutor first; senior review if unresolved.",
               "status": "open"} for q in questions if q.strip()]
    return {"created_at": datetime.now(timezone.utc).isoformat(), "items": items,
            "note": "Review queue only. No messages are sent automatically."}

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(prog="startsense.onboard")
    parser.add_argument("--index", default=".index")
    parser.add_argument("--role", choices=ROLES, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--mode", choices=["bm25","hybrid","dense"], default="bm25")
    p.add_argument("--output", default="reports/onboarding_plan.md")
    p = sub.add_parser("quiz")
    p.add_argument("--bank", default="onboarding/inspectiq_assessment.json")
    p.add_argument("--output", default="reports/onboarding_assessment.json")
    p.add_argument("--handoff", default="reports/onboarding_handoff.json")
    args = parser.parse_args()
    try:
        searcher = load(args.index, args.command == "plan" and args.mode != "bm25")
        if args.command == "plan":
            result = plan(searcher, args.role, args.mode)
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(markdown(result), encoding="utf-8")
            save(out.with_suffix(".json"), result)
            print("Saved:", out)
        else:
            bank = json.loads(Path(args.bank).read_text(encoding="utf-8"))
            items = verified_questions(searcher, bank, args.role)
            responses = {}
            for q in items:
                print("\n" + q["question"])
                for key, option in zip("ABC", q["options"]):
                    print(f"  {key}. {option}")
                while True:
                    value = input("Answer (A/B/C or S to skip): ").strip().upper()
                    if value in {"A", "B", "C", "S"}:
                        responses[q["id"]] = "" if value == "S" else value
                        break
                    print("Enter A, B, C or S.")
            result = grade(items, responses)
            result["role"] = args.role
            print(f"\nScore: {result['correct']}/{result['total']}")
            for r in result["results"]:
                print(("Correct" if r["correct"] else "Review") + ": " + r["topic"])
                print("  " + r["expected"] + " — " + r["source"])
            questions = []
            print("\nRecord unresolved questions for the handoff queue. Blank line finishes.")
            while True:
                q = input("Question: ").strip()
                if not q:
                    break
                questions.append(q)
            save(args.output, result)
            save(args.handoff, handoff(result, questions))
            print("Saved:", args.output, "and", args.handoff)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"StartSense: {exc}\n")

if __name__ == "__main__":
    main()
