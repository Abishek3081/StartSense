"""Create multiple targeted briefing sections rather than one generic summary."""
from .grounding import answer

SECTIONS = [
    ("Project purpose and scope", "What problem does the project solve, what is its purpose and what is its scope?"),
    ("Architecture and data flow", "How do the project components work together? Describe the architecture and data flow."),
    ("Development setup", "What dependencies, artifacts and commands are needed to run the project locally?"),
    ("Interfaces and integration", "What are the main API interfaces, inputs, outputs and storage or persistence mechanisms?"),
    ("Testing and evaluation", "How is the system evaluated and tested? What were the recorded results?"),
    ("Limitations and handoff", "What limitations, failure cases and unvalidated assumptions should a new engineer understand?")
]

def generate_brief(searcher, generator, mode="hybrid", k=5, quick=False, on_section=None):
    sections = []
    selected = SECTIONS[:3] if quick else SECTIONS
    for title, question in selected:
        if on_section:
            on_section(title)
        result = answer(searcher, question, generator, mode, k)
        sections.append({"title": title, "question": question, **result})
    return {"sections": sections, "review_note": "Source quotes verified by text match only. A human must review claim relevance and factual accuracy."}

def to_markdown(brief):
    lines = ["# StartSense project briefing", "", brief["review_note"], ""]
    for section in brief["sections"]:
        lines += ["## " + section["title"], ""]
        for claim in section["claims"]:
            loc = f", p. {claim['page']}" if claim["page"] else ""
            lines += [f"- {claim['claim']} ({claim['source']}{loc})",
                      f"  - Evidence: {claim['quote']}"]
        if section["missing"]:
            lines += ["", "**Needs clarification:** " + section["missing"]]
        lines.append("")
    return "\n".join(lines)
