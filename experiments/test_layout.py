"""Offline checks only. Simulated search and EXAONE outputs are never saved as results."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import run as b

class SearchStub:
    def __init__(self,*a):pass
    def search(self,text,top_k=5,candidate_ids=None):
        ids=["audio.volume","audio.rear_sleep","bluetooth.forget","climate.ac","bluetooth.register"]
        return {"candidates":[{"id":x,"score":.95-.05*i} for i,x in enumerate(ids[:top_k])]}

def model_stub(port,model,text,snap,ids):
    return {"decision":"clarify","message":"offline test"},{"usage":{"prompt_tokens":3}}

class Layout(unittest.TestCase):
    def test_independent_outputs(self):
        # Patch output paths only. Source code, the vehicle and the grading logic are real.
        hashes=b.source_hashes()
        with tempfile.TemporaryDirectory() as tmp, patch.object(b,"ROOT",Path(tmp)), \
                patch.object(b,"source_hashes",return_value=hashes), \
                patch.object(b,"TwoThreadE5",SearchStub), \
                patch.object(b,"generate",model_stub), \
                patch.object(b,"http",return_value={"data":[{"id":"EXAONE-test"}]}), \
                contextlib.redirect_stdout(io.StringIO()):
            run_id="smoke_2x_test"
            b.run(b.options(["M3","M5","--repeats","2","--tag","test"]))
            self.assertFalse(b.folder("M1",run_id).exists())
            for _ in range(2):
                b.run(b.options(["all","--repeats","2","--tag","test"]))
            for mode in b.FOLDERS:
                target=b.folder(mode,run_id)
                self.assertEqual(set(f.name for f in target.iterdir()),
                                 {"summary.csv","by_task.csv","config.json","cases.json"})
                rows=json.loads((target/"cases.json").read_text(encoding="utf8"))
                self.assertEqual(len(rows),8)
                self.assertEqual({r["method"] for r in rows},{mode})
                self.assertEqual(len({(r["id"],r["repeat"]) for r in rows}),8)
                if mode=="M3":self.assertTrue(all(len(r["model_ids"])==7 for r in rows))
                if mode=="M4":self.assertTrue(all(len(r["model_ids"])==5 for r in rows))
                if mode=="M5":self.assertEqual({r["route"] for r in rows},{"rule","slm"})
            with (b.ROOT/"comparison"/run_id/"summary.csv").open(encoding="utf-8-sig") as f:
                totals=list(csv.DictReader(f))
            self.assertEqual([r["method"] for r in totals],list(b.FOLDERS))
            self.assertTrue(all(r["complete"]=="True" for r in totals))
            with self.assertRaises(SystemExit):
                b.run(b.options(["M5","--repeats","2","--tag","test","--k","3"]))

    def test_all_v3(self):
        args=b.options(["all","--suite","v3","--repeats","1"])
        cases,_=b.data(args)
        self.assertEqual(len(cases),100)
        tfidf=b.TFIDF(b.bench.CATALOG,"stdlib")
        for case in cases:
            for mode in b.FOLDERS:
                fn=tfidf.search if mode=="M1" else SearchStub().search
                r=b.evaluate(case,mode,1,fn,lambda *a:model_stub(None,None,*a),args)
                self.assertEqual((r["method"],r["id"]),(mode,case["id"]))

    def test_failed_guard(self):
        args=b.options(["M5","--k","1"])
        record=b.evaluate(b.SMOKE[1],"M5",1,SearchStub().search,
                          lambda t,s,a:({"decision":"plan","plan":{"expected_revision":s["revision"],
                          "actions":[{"id":"bluetooth.forget","args":{"device_ids":["BT03"]}}]}},{}),args)
        self.assertEqual(record["status"],"blocked")
        self.assertFalse(record["executed"])

if __name__=="__main__":
    unittest.main(verbosity=2)
