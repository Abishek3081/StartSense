"""Resumable evaluation, with atomic per-question checkpoints."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

def fingerprint(cases, settings, index_dir, prompt):
    h = hashlib.sha256(json.dumps({"cases":cases,"settings":settings,"prompt":prompt},sort_keys=True).encode())
    for name in ("index.json","vectors.npy"):
        p = Path(index_dir)/name
        if p.exists():
            h.update(name.encode()); h.update(p.read_bytes())
    return h.hexdigest()

def atomic_save(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    temp.replace(path)

def run_resumable(cases, settings, signature, output, answer_one, generation_error, on_progress=print):
    output = Path(output)
    if output.exists():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report.get("fingerprint") != signature:
            raise ValueError("Existing evaluation uses different inputs or configuration. Choose a new --output path to retain it.")
    else:
        report = {**settings,"fingerprint":signature,"note":"Manual review required; matched quotes do not prove factual grounding.",
                  "results":[],"errors":{}}
    done = {r["id"] for r in report["results"]}
    for case in cases:
        cid = case["id"]
        if cid in done:
            on_progress("Already saved: "+cid)
            continue
        on_progress("Evaluating: "+cid)
        start=perf_counter()
        try:
            result=answer_one(case["question"])
        except generation_error as exc:
            report["errors"][cid]={"message":str(exc),"elapsed_ms":(perf_counter()-start)*1000}
            on_progress("Request failed: "+cid+" — "+str(exc))
            atomic_save(output, report)
            # Avoid repeated timeouts; next invocation resumes at this case.
            return report
        report["results"].append({**case,**result,"elapsed_ms":(perf_counter()-start)*1000,
                                  "human_answer_correct":None,"human_citations_support_claims":None})
        report["errors"].pop(cid,None)
        atomic_save(output,report)
    return report
