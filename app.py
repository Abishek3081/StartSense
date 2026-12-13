"""StartSense — local onboarding workspace."""
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import streamlit as st
from startsense.index import load
from startsense.onboard import ROLES, plan, verified_questions, grade
from startsense.grounding import answer, GenerationError
from startsense.workspace import (index_signature, read_state, write_state,
                                  set_completed, add_question, record_assessment, set_status)

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / ".index"
LABELS = {"ml-engineer": "ML engineer", "backend-engineer": "Backend engineer",
          "qa-engineer": "QA engineer"}
st.set_page_config(page_title="StartSense | Engineering onboarding", page_icon="S", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {min-width: 245px;}
[data-testid="stMetric"] {padding: 14px 18px; border: 1px solid rgba(128,128,128,.24); border-radius: 12px;}
[data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere;}
[data-testid="stText"] div {white-space: pre-wrap; overflow-wrap: anywhere;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px;}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def searcher_for(signature, semantic):
    return load(INDEX, semantic)

def evidence_card(source, text, location=""):
    st.caption(source + (" · " + location if location else ""))
    st.text(text)

def queue_question(state, state_path, question):
    try:
        if add_question(state, question):
            write_state(state_path, state)
            st.success("Added to the local review queue.")
        else:
            st.info("That question is already in the queue.")
    except (ValueError, OSError) as exc:
        st.error(str(exc))

if not (INDEX / "index.json").exists():
    st.error("No project index found. Run: python -m startsense build demo_corpus --semantic")
    st.stop()

signature = index_signature(INDEX)
try:
    lexical = searcher_for(signature, False)
except (OSError, ValueError, KeyError) as exc:
    st.error("Unable to load index: " + str(exc))
    st.stop()
sources = sorted({c.source for c in lexical.chunks})

with st.sidebar:
    st.title("StartSense")
    st.caption("Engineering onboarding")
    st.divider()
    role = st.selectbox("Your role", list(ROLES), format_func=lambda x: LABELS[x])
    section = st.radio("Workspace", ["Overview", "Learning path", "Project knowledge",
                                     "AI tutor", "Knowledge check", "Review queue"],
                       label_visibility="collapsed")
    st.divider()
    st.caption("InspectIQ demo corpus · Local workspace")
    st.caption(f"{len(sources)} sources / {len(lexical.chunks)} chunks")

state_path = ROOT / "reports" / "workspace" / signature[:16] / (role + ".json")
try:
    state = read_state(state_path)
except (OSError, ValueError, KeyError) as exc:
    st.error("Unable to read saved workspace: " + str(exc))
    st.stop()
key = signature[:16] + role
modules = plan(lexical, role)["modules"]
opened = sum(q["status"] == "open" for q in state["queue"])
assessment = state["assessment"]
completed = sum(m["title"] in state["completed"] for m in modules)

if section == "Overview":
    st.title("Your onboarding workspace")
    st.caption(f"InspectIQ / {LABELS[role]}")
    a, b, c = st.columns(3)
    a.metric("Learning modules", f"{completed}/{len(modules)}")
    b.metric("Knowledge check", f"{assessment['correct']}/{assessment['total']}" if assessment else "Not taken")
    c.metric("Open review items", opened)
    st.progress(completed / len(modules), text=f"{completed} of {len(modules)} modules marked complete")
    st.subheader("Learning path")
    for m in modules:
        with st.container(border=True):
            x, y = st.columns([5, 1])
            x.markdown("**" + m["title"] + "**")
            x.caption(f"{len(m['evidence'])} retrieved passages")
            y.write("Complete" if m["title"] in state["completed"] else "To review")
    st.info("Open Learning path to read project evidence, then take Knowledge check. This is a self-reported progress tracker, not a job-readiness score.")

elif section == "Learning path":
    st.title("Learning path")
    st.caption(f"{LABELS[role]} · Role-specific learning tasks")
    st.caption("Passages are retrieval candidates, not validated summaries. Check their relevance.")
    for i, m in enumerate(modules):
        with st.expander(m["title"] + (" — complete" if m["title"] in state["completed"] else ""), expanded=i==0):
            st.write(m["activity"])
            if not m["evidence"]:
                st.warning("No supporting passages were retrieved. Request documentation.")
            for e in m["evidence"]:
                location = f"Page {e['page']}" if e["page"] else f"Characters {e['start']}–{e['end']}"
                evidence_card(e["source"], e["text"], location)
                st.divider()
            done = st.checkbox("Mark reviewed", value=m["title"] in state["completed"],
                               key=key + "module" + str(i))
            if done != (m["title"] in state["completed"]):
                set_completed(state, m["title"], done)
                write_state(state_path, state)
                st.rerun()

elif section == "Project knowledge":
    st.title("Project knowledge")
    st.caption("Search the indexed project documentation without using an LLM.")
    with st.form("search" + key):
        query = st.text_input("Search documentation", placeholder="e.g. model threshold calibration")
        mode = st.selectbox("Retrieval", ["BM25", "Hybrid", "Dense"])
        submitted = st.form_submit_button("Search", type="primary")
    if submitted:
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            try:
                engine = searcher_for(signature, mode != "BM25")
                hits = engine.search(query, mode.lower(), 5)
                if not hits:
                    st.info("No matches found.")
                for chunk, score in hits:
                    with st.container(border=True):
                        evidence_card(chunk.source, chunk.text,
                                      f"Page {chunk.page}" if chunk.page else f"Characters {chunk.start}–{chunk.end}")
            except (ValueError, OSError, RuntimeError, ImportError) as exc:
                st.error("Search failed: " + str(exc))
    st.subheader("Document index")
    selected = st.selectbox("Browse source", sources)
    for chunk in lexical.chunks:
        if chunk.source == selected:
            with st.container(border=True):
                evidence_card(chunk.source, chunk.text, f"Chunk {chunk.id}")

elif section == "AI tutor":
    st.title("AI project tutor")
    st.caption("Local Ollama generation · Answers include supporting text when available.")
    st.caption("CPU inference may take around a minute. No answer is generated until you submit.")
    with st.form("tutor" + key):
        question = st.text_area("What would you like to understand?", placeholder="How is the operating threshold selected?", max_chars=500)
        method = st.selectbox("Retrieval mode", ["Hybrid", "BM25"])
        ask_now = st.form_submit_button("Ask StartSense", type="primary")
    result_key = key + "tutor_result"
    if ask_now:
        st.session_state.pop(result_key, None)
        if not question.strip():
            st.warning("Enter a question.")
        else:
            try:
                engine = searcher_for(signature, method=="Hybrid")
                with st.spinner("Retrieving evidence and generating a response…"):
                    start = perf_counter()
                    result = answer(engine, question.strip(), mode=method.lower(), k=3)
                    st.session_state[result_key] = {"question": question.strip(), "result": result,
                                                    "seconds": perf_counter()-start}
            except (GenerationError, ValueError, OSError, RuntimeError, ImportError) as exc:
                st.error("Tutor request failed: " + str(exc))
                st.info("Check Ollama and retry. You can still use Project knowledge and Learning path.")
    if result_key in st.session_state:
        record = st.session_state[result_key]
        result = record["result"]
        st.subheader("Response")
        st.text(record["question"])
        if result["status"] == "answered":
            for claim in result["claims"]:
                with st.container(border=True):
                    st.text(claim["claim"])
                    evidence_card(claim["source"], claim["quote"], f"Chunk {claim['chunk_id']}")
            st.caption("Quoted text is checked against the source; factual interpretation still needs review.")
        else:
            st.warning("Insufficient evidence")
        if result["missing"]:
            st.text(result["missing"])
        st.caption(f"End-to-end response: {record['seconds']:.1f} seconds")
        if st.button("Add question to review queue"):
            queue_question(state, state_path, record["question"])

elif section == "Knowledge check":
    st.title("Knowledge check")
    st.caption("Reviewed practice questions for the InspectIQ demonstration. Not an employment assessment.")
    try:
        bank = json.loads((ROOT / "onboarding" / "inspectiq_assessment.json").read_text(encoding="utf-8"))
        questions = verified_questions(lexical, bank, role)
    except (OSError, ValueError, KeyError) as exc:
        st.error("Assessment unavailable: " + str(exc))
        st.stop()
    responses = {}
    with st.form("quiz" + key):
        for q in questions:
            st.markdown("**" + q["question"] + "**")
            choices = ["Skip"] + [letter + ". " + option for letter, option in zip("ABC", q["options"])]
            selected = st.radio("Answer", choices, key=key+q["id"], label_visibility="collapsed")
            responses[q["id"]] = "" if selected == "Skip" else selected[0]
            st.divider()
        submitted = st.form_submit_button("Submit knowledge check", type="primary")
    if submitted:
        report = grade(questions, responses)
        report["role"] = role
        record_assessment(state, report)
        write_state(state_path, state)
        assessment = report
    if assessment:
        st.subheader("Latest assessment")
        st.metric("Correct answers", f"{assessment['correct']}/{assessment['total']}")
        for r in assessment["results"]:
            with st.container(border=True):
                st.markdown("**" + r["topic"] + "**")
                if r["correct"]:
                    st.success("Correct")
                elif r["selected"] is None:
                    st.warning("Skipped — review recommended")
                else:
                    st.warning("Incorrect — review recommended")
                st.text("Expected: " + r["expected"])
                evidence_card(r["source"], r["quote"], f"Chunk {r['chunk_id']}")
        st.caption("Skipped or incorrect items enter the review queue; a later correct answer resolves the corresponding learning gap.")

elif section == "Review queue":
    st.title("Review queue")
    st.caption("Local learner and senior review workflow. Nothing is sent automatically.")
    with st.form("manual_question" + key, clear_on_submit=True):
        question = st.text_area("Add unresolved question", max_chars=500,
                                placeholder="What should we clarify with the project owner?")
        submitted = st.form_submit_button("Add question", type="primary")
    if submitted:
        queue_question(state, state_path, question)
    status_filter = st.radio("Filter", ["Open", "Resolved", "All"], horizontal=True)
    visible = [q for q in state["queue"] if status_filter=="All" or q["status"]==status_filter.lower()]
    if not visible:
        st.info("No items in this view.")
    for q in visible:
        with st.container(border=True):
            st.caption(("Learning gap" if q["type"]=="learning_gap" else "Learner question") + " · " + q["status"])
            st.text(q["question"])
            st.write(q["suggested_action"])
            if q.get("source"):
                evidence_card(q["source"], q["quote"])
            next_status = "resolved" if q["status"]=="open" else "open"
            if st.button("Mark resolved" if next_status=="resolved" else "Reopen", key=key+q["id"]):
                set_status(state, q["id"], next_status)
                write_state(state_path,state)
                st.rerun()
    st.download_button("Export review queue", json.dumps({"role":role, "items":state["queue"]}, indent=2, ensure_ascii=False),
                       file_name=f"{role}-review-queue.json",mime="application/json")
