"""Run offline with python experiments/test_storage.py. All test outputs are temporary."""
from pathlib import Path
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch
from common import storage as s

class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file=Path(tmp.name)/'cases.json'
        self.cases=[dict(id=str(i),task="음량",text=f"음량 {i}") for i in range(3)]
        self.rows=[dict(c,method="M1",repeat=1,correct=True,ms=1,status="success",route="rule",trace={}) for c in self.cases]
    def read(self):
        return s.load_rows(self.file,"M1",self.cases,1)

    def test_old_tmp_and_resume(self):
        s.save_json(self.file,self.rows[:1])
        s.save_json(self.file.with_suffix(".tmp"),self.rows[:2])
        self.assertEqual(self.read(),self.rows[:2])
        s.append_row(self.file,2,self.rows[-1])
        self.assertEqual(self.read(),self.rows)
        s.commit_rows(self.file,self.rows)
        self.assertEqual(self.read(),self.rows)
        self.assertFalse(self.file.with_suffix(".journal").exists())

    def test_transient_winerror(self):
        original=Path.replace
        tries=[]
        def fail_twice(src,dst):
            tries.append(src)
            if len(tries)<3:
                raise PermissionError(13,"file temporarily locked",str(dst),5)
            return original(src,dst)
        with patch.object(Path,"replace",fail_twice):
            s.save_json(self.file,self.rows)
        self.assertEqual(len(tries),3)
        self.assertEqual(self.read(),self.rows)

    @unittest.skipUnless(os.name=="nt","Windows sharing semantics")
    def test_real_windows_lock(self):
        s.save_json(self.file,[])
        with self.file.open("rb") as held:
            timer=threading.Timer(.18,held.close)
            timer.start()
            try:s.save_json(self.file,self.rows)
            finally:timer.join()
        self.assertEqual(self.read(),self.rows)

    def test_long_lock_and_replay(self):
        s.save_json(self.file,self.rows[:1])
        s.append_row(self.file,1,self.rows[1])
        with patch.object(Path,"replace",side_effect=PermissionError("busy")),patch.object(s.time,"sleep"):
            with self.assertRaises(SystemExit):
                s.commit_rows(self.file,self.rows[:2])
        self.assertEqual(json.loads(self.file.read_bytes()),self.rows[:1])
        self.assertEqual(self.read(),self.rows[:2])
        s.save_json(self.file,self.rows[:2])  # Snapshot complete, journal not yet unlinked.
        self.assertEqual(self.read(),self.rows[:2])
        with self.file.with_suffix(".journal").open("ab") as f:
            f.write(b'{"position":2,"r')
        self.assertEqual(self.read(),self.rows[:2])
        s.append_row(self.file,2,self.rows[2])
        self.assertEqual(self.read(),self.rows)

    def test_conflicting_tmp_rejected(self):
        s.save_json(self.file,self.rows[:1])
        s.save_json(self.file.with_suffix(".tmp"),[dict(self.rows[0],correct=False)])
        with self.assertRaises(SystemExit):self.read()
        self.assertEqual(json.loads(self.file.read_bytes()),self.rows[:1])

    def test_second_writer_rejected(self):
        with s.run_lock(self.file.parent,'test'):
            with self.assertRaises(SystemExit):
                with s.run_lock(self.file.parent,'test'):pass

    def test_only_known_storage_upgrade(self):
        manifest=json.loads(Path(s.__file__).with_name('storage_upgrade.json').read_bytes())
        self.assertEqual(s.normalized_protocol({"sources":manifest["before"]})["sources"],manifest["after"])
        changed=dict(manifest["before"])
        changed["experiments/run.py"]="unexpected"
        self.assertNotEqual(s.normalized_protocol({"sources":changed})["sources"],manifest["after"])

if __name__=="__main__":unittest.main(verbosity=2)
