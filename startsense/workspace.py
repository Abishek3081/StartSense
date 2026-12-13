"""Local, single-user persistent state. No authentication or network delivery."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

def index_signature(index_dir):
    h = hashlib.sha256()
    for name in ("index.json", "vectors.npy"):
        p = Path(index_dir) / name
        if p.exists():
            h.update(name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()

def read_state(path):
    path = Path(path)
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("version") != 1:
            raise ValueError("Unsupported workspace state version.")
        return state
    return {"version": 1, "completed": [], "assessment": None, "queue": []}

def write_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                delete=False, suffix=".tmp") as f:
            temp = Path(f.name)
            json.dump(state, f, ensure_ascii=False, indent=2)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

def set_completed(state, title, completed):
    names = set(state["completed"])
    if completed:
        names.add(title)
    else:
        names.discard(title)
    state["completed"] = sorted(names)

def add_question(state, question):
    q = " ".join(question.split())
    if len(q) < 10 or len(q) > 500:
        raise ValueError("Enter an unresolved question of 10–500 characters.")
    identifier = "question:" + hashlib.sha256(q.casefold().encode()).hexdigest()
    if any(item["id"] == identifier for item in state["queue"]):
        return False
    state["queue"].append({"id": identifier, "type": "learner_question",
                           "question": q, "status": "open",
                           "suggested_action": "Review documentation with the learner; answer or assign follow-up."})
    return True

def record_assessment(state, assessment):
    state["assessment"] = assessment
    by_id = {q["id"]: q for q in state["queue"]}
    for r in assessment["results"]:
        identifier = "gap:" + r["id"]
        if r["correct"]:
            if identifier in by_id:
                by_id[identifier]["status"] = "resolved"
            continue
        item = {"id": identifier, "type": "learning_gap",
                "topic": r["topic"], "question": r["question"], "source": r["source"],
                "quote": r["quote"], "status": "open",
                "suggested_action": "Review source and retry the question. Request senior help if still unclear."}
        if identifier in by_id:
            by_id[identifier].update(item)
        else:
            state["queue"].append(item)

def set_status(state, identifier, status):
    if status not in ("open", "resolved"):
        raise ValueError("Invalid review status.")
    for q in state["queue"]:
        if q["id"] == identifier:
            q["status"] = status
            return
    raise ValueError("Queue item not found.")
