import json
from pathlib import Path
import tempfile
import unittest
from startsense.resume_eval import run_resumable

class ResumeTests(unittest.TestCase):
    def test_checkpoint_and_resume(self):
        cases=[{"id":"a","question":"A"},{"id":"b","question":"B"}]
        called=[]
        def fail(q):
            called.append(q)
            if q=="B": raise RuntimeError("timeout")
            return {"status":"answered","claims":[],"missing":""}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"report.json"
            a=run_resumable(cases,{},"x",p,fail,RuntimeError,lambda _:None)
            self.assertEqual(len(json.loads(p.read_text())["results"]),1)
            self.assertIn("b",a["errors"])
            def success(q):
                called.append(q)
                return {"status":"insufficient_evidence","claims":[],"missing":"none"}
            b=run_resumable(cases,{},"x",p,success,RuntimeError,lambda _:None)
            self.assertEqual(called,["A","B","B"])
            self.assertEqual(len(b["results"]),2)
            self.assertEqual(b["errors"],{})
            with self.assertRaises(ValueError):
                run_resumable(cases,{},"different",p,success,RuntimeError,lambda _:None)
