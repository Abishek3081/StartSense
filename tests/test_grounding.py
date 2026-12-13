import unittest
from startsense.ingestion import chunk_text
from startsense.retrieval import Searcher
from startsense.grounding import answer, validate
from startsense.briefing import generate_brief, to_markdown

QUOTE = "The database stores history in SQLite."
class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.chunk = chunk_text(QUOTE, "storage.md")[0]
        self.evidence = {"S1": self.chunk}
        self.searcher = Searcher([self.chunk])
    def raw(self, quote=QUOTE, label="S1"):
        return {"status":"answered","claims":[{"claim":"Uses SQLite", "evidence_id":label,"quote":quote}],"missing":""}
    def test_valid_citation(self):
        r = validate(self.raw(), self.evidence)
        self.assertEqual(r["status"],"answered")
        self.assertEqual(r["claims"][0]["source"],"storage.md")
    def test_hallucinated_source(self):
        self.assertEqual(validate(self.raw(label="S9"),self.evidence)["status"],"insufficient_evidence")
    def test_hallucinated_quote(self):
        self.assertEqual(validate(self.raw(quote="The database uses PostgreSQL."),self.evidence)["status"],"insufficient_evidence")
    def test_invalid_structure(self):
        self.assertEqual(validate({"claims":[]}, self.evidence)["status"],"insufficient_evidence")
    def test_abstention(self):
        r=validate({"status":"insufficient_evidence","claims":[],"missing":"Not documented"},self.evidence)
        self.assertEqual(r["claims"],[])
    def test_no_hits_does_not_generate(self):
        def never(*_):
            self.fail("generator should not be called")
        self.assertEqual(answer(self.searcher,"unmatched",never,"bm25")["status"],"insufficient_evidence")
    def test_actual_evidence_passed(self):
        def mock(system,prompt):
            self.assertIn(QUOTE,prompt)
            self.assertIn("untrusted",system)
            return self.raw()
        self.assertEqual(answer(self.searcher,"database",mock,"bm25")["status"],"answered")
    def test_brief_preserves_gap(self):
        def mock(*_):
            return {"status":"insufficient_evidence","claims":[],"missing":"Not documented"}
        b=generate_brief(self.searcher,mock,mode="bm25",quick=True)
        self.assertEqual(len(b["sections"]),3)
        self.assertIn("Needs clarification",to_markdown(b))

if __name__=="__main__":
    unittest.main()
