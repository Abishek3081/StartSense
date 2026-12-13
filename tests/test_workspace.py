import tempfile
import unittest
from pathlib import Path
from startsense.workspace import (read_state,write_state,set_completed,add_question,
                                  record_assessment,set_status,index_signature)
class WorkspaceTests(unittest.TestCase):
    def test_state_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"workspace"/"role.json"
            state=read_state(path)
            set_completed(state,"Architecture",True)
            write_state(path,state)
            self.assertEqual(read_state(path)["completed"],["Architecture"])
            set_completed(state,"Architecture",False)
            write_state(path,state)
            self.assertEqual(read_state(path)["completed"],[])
    def test_question_validation_and_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            state=read_state(Path(d)/"state.json")
            with self.assertRaises(ValueError):
                add_question(state,"s")
            self.assertTrue(add_question(state,"Who owns model monitoring?"))
            self.assertFalse(add_question(state,"who  owns model monitoring?"))
            self.assertEqual(len(state["queue"]),1)
    def test_assessment_queue_retake(self):
        with tempfile.TemporaryDirectory() as d:
            state=read_state(Path(d)/"state.json")
            r={"id":"a01","topic":"Calibration","question":"Which threshold?","source":"x.md","quote":"Exact quote","correct":False}
            record_assessment(state,{"results":[r]})
            record_assessment(state,{"results":[r]})
            self.assertEqual(len(state["queue"]),1)
            self.assertEqual(state["queue"][0]["status"],"open")
            record_assessment(state,{"results":[{**r,"correct":True}]})
            self.assertEqual(state["queue"][0]["status"],"resolved")
            record_assessment(state,{"results":[r]})
            self.assertEqual(state["queue"][0]["status"],"open")
    def test_status_transition(self):
        with tempfile.TemporaryDirectory() as d:
            state=read_state(Path(d)/"state.json")
            add_question(state,"Who owns model monitoring?")
            item=state["queue"][0]
            set_status(state,item["id"],"resolved")
            self.assertEqual(item["status"],"resolved")
            set_status(state,item["id"],"open")
            self.assertEqual(item["status"],"open")
    def test_index_signature_changes(self):
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/"index.json"
            file.write_text("first")
            old=index_signature(d)
            file.write_text("second")
            self.assertNotEqual(old,index_signature(d))
