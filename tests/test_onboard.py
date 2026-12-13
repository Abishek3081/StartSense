import json
import unittest
from pathlib import Path
from startsense.ingestion import ingest, Chunk
from startsense.retrieval import Searcher
from startsense.onboard import plan, markdown, verified_questions, grade, handoff, ROLES

class OnboardingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.searcher = Searcher(ingest("demo_corpus")[0])
        cls.bank = json.loads(Path("onboarding/inspectiq_assessment.json").read_text(encoding="utf-8"))
    def test_all_roles_have_evidence(self):
        for role in ROLES:
            p = plan(self.searcher,role)
            self.assertTrue(all(m["evidence"] for m in p["modules"]))
            for m in p["modules"]:
                for e in m["evidence"]:
                    self.assertTrue(any(c.id == e["chunk_id"] and c.text == e["text"] for c in self.searcher.chunks))
            self.assertIn(role,markdown(p))
    def test_reviewed_bank(self):
        for role in ROLES:
            items = verified_questions(self.searcher,self.bank,role)
            result = grade(items,{q["id"]:q["answer"] for q in items})
            self.assertEqual(result["correct"],result["total"])
    def test_changed_quote_blocks_quiz(self):
        broken = [{**self.bank[0],"quote":"Not in the corpus."}]
        with self.assertRaises(ValueError):
            verified_questions(self.searcher,broken,"ml-engineer")
    def test_gaps_and_questions(self):
        items = verified_questions(self.searcher,self.bank,"ml-engineer")
        result = grade(items,{})
        queue = handoff(result,["Who owns model monitoring?", ""])
        self.assertEqual(len(queue["items"]),len(items)+1)
        self.assertEqual(queue["items"][-1]["type"],"learner_question")
    def test_no_evidence_is_not_invented(self):
        s = Searcher([Chunk("x","x.md",None,0,3,"zzz")])
        p = plan(s,"ml-engineer")
        self.assertTrue(all(m["status"]=="needs_senior_review" for m in p["modules"]))
